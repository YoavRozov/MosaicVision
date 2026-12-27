#include "stages/estimate/LutRobotPoseEstimator.hpp"
#include "support/LutWriter.hpp"
#include "support/TagScene.hpp"

#include <gtest/gtest.h>

#include <unistd.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace mosaic;

namespace {
    constexpr double kDegree = std::numbers::pi / 180;

    const config::FieldLayout& field() {
        static const auto layout = config::FieldLayout::load(MOSAIC_SOURCE_DIR "/field_maps/2026-rebuilt.json");
        return layout;
    }

    config::CameraSetup tilted_camera() {
        return {.intrinsics = {.fx = 900, .fy = 905, .cx = 640, .cy = 360, .distortion = {0.05, -0.1, 0.001, -0.002, 0.02}},
                .mount = {.x = 0.25, .y = -0.1, .z = 0.5, .roll = 2, .pitch = -15, .yaw = 20}};
    }

    Transform robot_at(double x, double y, double heading, double roll = 0, double pitch = 0) {
        return {rotation_from_degrees(roll, pitch, heading), {x, y, 0}};
    }

    Detections<TagDetection> look(const Transform& robot, const std::vector<int>& ids) {
        auto tags = test::look_at_field(robot, tilted_camera(), field());
        std::erase_if(tags.items, [&](const TagDetection& t) { return std::ranges::find(ids, t.id) == ids.end(); });
        EXPECT_EQ(tags.items.size(), ids.size());
        return tags;
    }

    double heading_of(const RobotPose& p) { return 2 * std::atan2(p.qz, p.qw); }

    void expect_pose(const Detections<RobotPose>& out, int tag_count, double x, double y, double heading, double metres) {
        ASSERT_EQ(out.items.size(), 1u);
        const RobotPose& p = out.items[0];
        EXPECT_EQ(p.tag_count, tag_count);
        EXPECT_NEAR(p.x, x, metres);
        EXPECT_NEAR(p.y, y, metres);
        EXPECT_NEAR(std::remainder(heading_of(p) - heading * kDegree, 2 * std::numbers::pi), 0, 0.1 * kDegree);
        EXPECT_LT(p.reprojection_error_px, 0.2);
    }
}  // namespace

// The tables cover robots within about half a metre of (8.3, 4), heading -20 to 0 degrees, for tags 3, 4 and 13. The
// partners 19, 20 and 29 are seen from the opposite place.
class LutRobotPoseEstimatorTest : public testing::Test {
protected:
    static void SetUpTestSuite() {
        std::filesystem::create_directories(folder());
        for (const int tag : {3, 4, 13})
            test::write_lut(folder() + "/tag_" + std::to_string(tag) + ".lut", tag, tag + 16, {156, 177, 70, 91, 340, 360},
                            tilted_camera(), field());
    }

    // ctest may run every test in its own process, at the same time.
    static std::string folder() { return testing::TempDir() + "lut_test_" + std::to_string(::getpid()); }
    static void TearDownTestSuite() { std::filesystem::remove_all(folder()); }

    static estimate::LutRobotPoseEstimatorConfig config() {
        estimate::LutRobotPoseEstimatorConfig c;
        c.tables = folder();
        return c;
    }

    static Detections<RobotPose> estimate(const Detections<TagDetection>& in, std::optional<double> heading_degrees,
                                          const estimate::LutRobotPoseEstimatorConfig& c) {
        Detections<RobotPose> out;
        out.items.resize(3);  // leftovers in a reused slot
        estimate::LutRobotPoseEstimator(tilted_camera(), field(), c, [&](auto) -> std::optional<double> {
            if (!heading_degrees) return std::nullopt;
            return *heading_degrees * kDegree;
        }).estimate(in, out);
        return out;
    }
    static Detections<RobotPose> estimate(const Detections<TagDetection>& in, std::optional<double> heading_degrees) {
        return estimate(in, heading_degrees, config());
    }

    static std::string error_with(const config::CameraSetup& camera, const config::FieldLayout& layout,
                                  const estimate::LutRobotPoseEstimatorConfig& c) {
        try {
            estimate::LutRobotPoseEstimator(camera, layout, c, {});
        } catch (const std::runtime_error& e) {
            return e.what();
        }
        return "no error";
    }
};

TEST_F(LutRobotPoseEstimatorTest, FindsTheRobotBetweenTheGridPoints) {
    for (const auto& [x, y, heading] : {std::array{8.3, 4.0, -10.0}, std::array{8.323, 4.021, -10.5},
                                        std::array{8.071, 3.777, -7.3}, std::array{8.549, 4.118, -14.6}}) {
        SCOPED_TRACE(testing::Message() << x << ", " << y << ", " << heading);
        const Transform robot = robot_at(x, y, heading);
        expect_pose(estimate(look(robot, {3}), heading), 1, x, y, heading, 0.01);
        expect_pose(estimate(look(robot, {3, 4, 13}), heading), 3, x, y, heading, 0.01);
        expect_pose(estimate(look(robot, {3, 4, 13}), heading + 0.8), 3, x, y, heading, 0.02);  // the gyro is a bit off
    }
}

TEST_F(LutRobotPoseEstimatorTest, UsesTheTablesForTheOppositeTagsToo) {
    const double x = field().length - 8.323, y = field().width - 4.021, heading = 169.5;
    expect_pose(estimate(look(robot_at(x, y, heading), {19, 20, 29}), heading), 3, x, y, heading, 0.01);
    expect_pose(estimate(look(robot_at(x, y, heading), {19}), heading - 360), 1, x, y, heading, 0.01);
}

TEST_F(LutRobotPoseEstimatorTest, StdDevsMatchTheRealScatter) {
    auto c = config();
    c.heading_std_deg = 0.7;
    c.tilt_std_deg = 0.4;
    double gyro = 0;
    const estimate::LutRobotPoseEstimator subject(tilted_camera(), field(), c, [&](auto) { return std::optional(gyro); });
    for (const auto& ids : {std::vector{3}, std::vector{3, 4, 13}}) {
        SCOPED_TRACE(ids.size());
        std::mt19937 random(1);  // fixed seed: the same numbers on every run
        std::normal_distribution<double> normal(0, 1);
        constexpr int kSamples = 1000;
        cv::Vec3d squares;  // of errors in units of their own std dev: how many tags are usable varies
        for (int n = 0; n < kSamples; ++n) {
            auto tags = look(robot_at(8.31, 4.02, -10, 0.4 * normal(random), 0.4 * normal(random)), ids);
            for (auto& tag : tags.items)
                for (double& corner : tag.corners) corner += normal(random);
            gyro = (-10 + 0.7 * normal(random)) * kDegree;
            Detections<RobotPose> out;
            subject.estimate(tags, out);
            ASSERT_EQ(out.items.size(), 1u);
            const RobotPose& p = out.items[0];
            const cv::Vec3d error(p.x - 8.31, p.y - 4.02, heading_of(p) + 10 * kDegree);
            const cv::Vec3d sigma(p.std_x, p.std_y, p.std_rz);
            for (int i = 0; i < 3; ++i) squares[i] += std::pow(error[i] / sigma[i], 2);
        }
        for (int i = 0; i < 3; ++i) {
            EXPECT_NEAR(std::sqrt(squares[i] / kSamples), 1, 0.2) << "axis " << i;
        }
    }
}

TEST_F(LutRobotPoseEstimatorTest, IgnoresWrongTags) {
    const auto good = look(robot_at(8.31, 4.02, -10), {3, 4, 13});
    for (std::size_t wrong = 0; wrong < 3; ++wrong) {
        SCOPED_TRACE(good.items[wrong].id);
        auto tags = good;
        for (int i = 0; i < 4; ++i) tags.items[wrong].corners[2 * i] += 60;
        expect_pose(estimate(tags, -10), 2, 8.31, 4.02, -10, 0.01);
    }
    // Squashed: no place on the field looks like that.
    auto one = look(robot_at(8.31, 4.02, -10), {3});
    for (int i = 0; i < 4; ++i) one.items[0].corners[2 * i] = 640 + (one.items[0].corners[2 * i] - 640) * 0.5;
    EXPECT_TRUE(estimate(one, -10).items.empty());
}

TEST_F(LutRobotPoseEstimatorTest, PublishesNoPoseItIsntSureOf) {
    auto tags = look(robot_at(8.31, 4.02, -10), {3, 4});
    tags.frame_id = 5;
    const auto no_heading = estimate(tags, std::nullopt);
    EXPECT_TRUE(no_heading.items.empty());
    EXPECT_EQ(no_heading.frame_id, 5u);
    EXPECT_TRUE(estimate({}, -10).items.empty());
    EXPECT_TRUE(estimate(tags, 80).items.empty());                                    // nothing stored for that heading
    EXPECT_TRUE(estimate(look(robot_at(8.31, 4.02, -10), {14}), -10).items.empty());  // there is no table for this tag
    EXPECT_TRUE(estimate(look(robot_at(9.6, 4.02, -10), {13}), -10).items.empty());   // outside of the table
}

TEST_F(LutRobotPoseEstimatorTest, RefusesTablesThatWereMadeForSomethingElse) {
    const auto camera = tilted_camera();
    EXPECT_EQ(error_with(camera, field(), config()), "no error");

    auto other = camera;
    other.intrinsics.fx += 5;
    EXPECT_NE(error_with(other, field(), config()).find("another calibration"), std::string::npos);
    other = camera;
    other.mount.pitch += 0.5;
    EXPECT_NE(error_with(other, field(), config()).find("another camera mount"), std::string::npos);
    other = camera;
    other.mount.z += 0.02;
    EXPECT_NE(error_with(other, field(), config()).find("another camera mount"), std::string::npos);

    auto other_tags = config();
    other_tags.tag_size_m = 0.15;
    EXPECT_NE(error_with(camera, field(), other_tags).find("another tag size or field map"), std::string::npos);
    auto map = field();
    map.width += 0.03;
    EXPECT_NE(error_with(camera, map, config()).find("another field size"), std::string::npos);
    map = field();
    map.field_from_tag.at(3).translation[1] += 0.03;
    EXPECT_NE(error_with(camera, map, config()).find("another tag size or field map"), std::string::npos);
    map = field();
    map.field_from_tag.at(19).translation[1] += 0.03;
    EXPECT_NE(error_with(camera, map, config()).find("isn't opposite"), std::string::npos);

    auto nowhere = config();
    nowhere.tables = "/does/not/exist";
    EXPECT_EQ(error_with(camera, field(), nowhere), "lookup tables: there is no folder /does/not/exist");
}
