#include "stages/estimate/NapaGyroRobotPoseEstimator.hpp"
#include "stages/estimate/OpenCvGyroRobotPoseEstimator.hpp"
#include "stages/estimate/OpenCvRobotPoseEstimator.hpp"
#include "support/TagScene.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <numbers>
#include <optional>
#include <random>
#include <utility>

using namespace std::chrono_literals;
using namespace mosaic;

namespace {
    constexpr double kDegree = std::numbers::pi / 180;

    const config::FieldLayout& field() {
        static const auto layout = config::FieldLayout::load(MOSAIC_SOURCE_DIR "/field_maps/2026-rebuilt.json");
        return layout;
    }

    Transform robot_at(double x, double y, double heading_degrees, double roll = 0, double pitch = 0) {
        return {rotation_from_degrees(roll, pitch, heading_degrees), {x, y, 0}};
    }

    config::CameraSetup tilted_camera() {
        return {.intrinsics = {.fx = 900, .fy = 905, .cx = 640, .cy = 360, .distortion = {0.05, -0.1, 0.001, -0.002, 0.02}},
                .mount = {.x = 0.25, .y = -0.1, .z = 0.5, .roll = 2, .pitch = -15, .yaw = 20}};
    }

    double heading_of(const RobotPose& p) { return 2 * std::atan2(p.qz, p.qw); }

    void add_noise(Detections<TagDetection>& tags, std::mt19937& random, double pixels) {
        std::normal_distribution<double> noise(0, pixels);
        for (auto& tag : tags.items)
            for (double& c : tag.corners) c += noise(random);
    }
}  // namespace

template <typename Estimator>
class GyroRobotPoseEstimatorTest : public testing::Test {
protected:
    static Detections<RobotPose> estimate(const Detections<TagDetection>& in, const config::CameraSetup& camera,
                                          std::optional<double> heading_degrees,
                                          const estimate::GyroRobotPoseEstimatorConfig& config = {}) {
        Detections<RobotPose> out;
        out.items.resize(3);  // leftovers in a reused slot
        Estimator(camera, field(), config, [&](auto) -> std::optional<double> {
            if (!heading_degrees) return std::nullopt;
            return *heading_degrees * kDegree;
        }).estimate(in, out);
        return out;
    }
};

using GyroEstimatorTypes =
    testing::Types<estimate::OpenCvGyroRobotPoseEstimator, estimate::NapaGyroRobotPoseEstimator>;
TYPED_TEST_SUITE(GyroRobotPoseEstimatorTest, GyroEstimatorTypes);

// Including single tags, and the distant tags on one wall that the estimators without a gyro struggle with.
TYPED_TEST(GyroRobotPoseEstimatorTest, FindsTheRobotAllOverTheField) {
    int single = 0, several = 0;
    for (const auto& camera : {config::CameraSetup{.intrinsics = test::camera(), .mount = {.x = 0.3, .z = 0.4}},
                               tilted_camera()}) {
        for (double x = 0.8; x < 16; x += 1.1) {
            for (double y = 0.7; y < 8; y += 1.3) {
                for (int heading = -180; heading < 180; heading += 30) {
                    const auto tags = test::look_at_field(robot_at(x, y, heading), camera, field());
                    if (tags.items.empty()) continue;
                    SCOPED_TRACE(testing::Message() << x << ", " << y << ", " << heading);
                    ++(tags.items.size() == 1 ? single : several);
                    const auto out = this->estimate(tags, camera, heading);
                    ASSERT_EQ(out.items.size(), 1u);
                    const RobotPose& p = out.items[0];
                    EXPECT_EQ(p.tag_count, static_cast<int>(tags.items.size()));
                    EXPECT_NEAR(p.x, x, 1e-3);
                    EXPECT_NEAR(p.y, y, 1e-3);
                    EXPECT_NEAR(p.z, 0, 1e-3);
                    EXPECT_NEAR(std::remainder(heading_of(p) - heading * kDegree, 2 * std::numbers::pi), 0, 1e-6);
                    EXPECT_LT(p.reprojection_error_px, 0.01);
                    EXPECT_EQ(p.ambiguity, 0);
                }
            }
        }
    }
    EXPECT_GT(single, 100);
    EXPECT_GT(several, 200);
}

// The reason these estimators exist: with realistic noise, two distant tags on one wall seen head-on.
TYPED_TEST(GyroRobotPoseEstimatorTest, IsFarMoreAccurateWhereTheOthersStruggle) {
    const auto camera = tilted_camera();
    const auto exact = test::look_at_field(robot_at(5.2, 4.6, 150), camera, field());
    ASSERT_EQ(exact.items.size(), 2u);
    const estimate::OpenCvRobotPoseEstimator without_gyro(camera, field(), {});
    std::mt19937 random(1);
    double with_gyro_squared = 0, without_gyro_squared = 0;
    constexpr int kSamples = 200;
    for (int n = 0; n < kSamples; ++n) {
        auto tags = exact;
        add_noise(tags, random, 0.3);
        const auto with = this->estimate(tags, camera, 150);
        Detections<RobotPose> without;
        without_gyro.estimate(tags, without);
        ASSERT_EQ(with.items.size(), 1u);
        ASSERT_EQ(without.items.size(), 1u);
        with_gyro_squared += std::pow(with.items[0].x - 5.2, 2) + std::pow(with.items[0].y - 4.6, 2);
        without_gyro_squared += std::pow(without.items[0].x - 5.2, 2) + std::pow(without.items[0].y - 4.6, 2);
    }
    const double with = std::sqrt(with_gyro_squared / kSamples), without = std::sqrt(without_gyro_squared / kSamples);
    this->RecordProperty("with_gyro_m", std::to_string(with));
    this->RecordProperty("without_gyro_m", std::to_string(without));
    EXPECT_LT(with, 0.05);
    EXPECT_GT(without, 5 * with);
}

// Corner noise, a heading that is a bit off and a robot that leans a bit, all at once.
TYPED_TEST(GyroRobotPoseEstimatorTest, StdDevsMatchTheRealScatter) {
    const auto camera = tilted_camera();
    estimate::GyroRobotPoseEstimatorConfig config;
    config.heading_std_deg = 0.7;
    config.tilt_std_deg = 0.4;
    for (const auto& [x, y, heading] : {std::array<double, 3>{8.3, 4, -10}, std::array<double, 3>{5.2, 4.6, 150}}) {
        SCOPED_TRACE(x);
        std::mt19937 random(1);  // fixed seed: the same numbers on every run
        std::normal_distribution<double> normal(0, 1);
        constexpr int kSamples = 1000;
        cv::Vec6d squares, reported;
        for (int n = 0; n < kSamples; ++n) {
            // Small angles, so leaning around the field's axes and around the robot's scatter the same.
            Transform robot = robot_at(x, y, heading, 0.4 * normal(random), 0.4 * normal(random));
            robot.translation[2] = config.height_std_m * normal(random);
            auto tags = test::look_at_field(robot, camera, field());
            add_noise(tags, random, 1);
            const double measured = heading + 0.7 * normal(random);
            const auto out = this->estimate(tags, camera, measured, config);
            ASSERT_EQ(out.items.size(), 1u);
            const RobotPose& p = out.items[0];
            const double turn = std::remainder(heading_of(p) - heading * kDegree, 2 * std::numbers::pi);
            const cv::Vec6d error(p.x - x, p.y - y, p.z - robot.translation[2], turn), sigma(p.std_x, p.std_y, p.std_z, p.std_rz);
            squares += error.mul(error);
            reported += sigma;
        }
        for (int i = 0; i < 4; ++i) {
            const double real = std::sqrt(squares[i] / kSamples);
            EXPECT_NEAR(reported[i] / kSamples / real, 1, 0.2) << "axis " << i << ", real scatter " << real;
        }
    }
}

// Tags at different distances show the rotation better than the gyro does. Insisting on the gyro's heading would make
// correct tags contradict each other.
TYPED_TEST(GyroRobotPoseEstimatorTest, SeveralTagsCorrectASmallHeadingError) {
    const auto camera = tilted_camera();
    const auto tags = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    const auto out = this->estimate(tags, camera, -8.5);
    ASSERT_EQ(out.items.size(), 1u);
    EXPECT_EQ(out.items[0].tag_count, 6);
    EXPECT_NEAR(out.items[0].x, 8.3, 0.01);
    EXPECT_NEAR(out.items[0].y, 4, 0.01);
    EXPECT_NEAR(heading_of(out.items[0]), -10 * kDegree, 0.1 * kDegree);
}

TYPED_TEST(GyroRobotPoseEstimatorTest, ZeroUncertaintyMeansExactlyTheGyrosHeading) {
    const auto camera = tilted_camera();
    estimate::GyroRobotPoseEstimatorConfig config;
    config.heading_std_deg = config.tilt_std_deg = config.height_std_m = 0;
    const auto tags = test::look_at_field(robot_at(5.2, 4.6, 150), camera, field());
    const auto out = this->estimate(tags, camera, 150.2, config);
    ASSERT_EQ(out.items.size(), 1u);
    EXPECT_NEAR(heading_of(out.items[0]), 150.2 * kDegree, 1e-9);
    EXPECT_NEAR(out.items[0].z, 0, 1e-9);
    EXPECT_NEAR(out.items[0].qx, 0, 1e-9);
    EXPECT_NEAR(out.items[0].qy, 0, 1e-9);
    EXPECT_NEAR(out.items[0].std_rz, 0, 1e-9);
    EXPECT_NEAR(std::hypot(out.items[0].x - 5.2, out.items[0].y - 4.6), 5.2 * 0.2 * kDegree, 0.01);
}

TYPED_TEST(GyroRobotPoseEstimatorTest, IgnoresATagThatIsNotWhereTheMapSaysItIs) {
    const auto camera = tilted_camera();
    const auto good = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    ASSERT_EQ(good.items.size(), 6u);
    for (std::size_t wrong = 0; wrong < good.items.size(); ++wrong) {
        SCOPED_TRACE(good.items[wrong].id);
        auto tags = good;
        for (int i = 0; i < 4; ++i) tags.items[wrong].corners[2 * i] += 60;
        const auto out = this->estimate(tags, camera, -10);
        ASSERT_EQ(out.items.size(), 1u);
        EXPECT_EQ(out.items[0].tag_count, 5);
        EXPECT_NEAR(out.items[0].x, 8.3, 0.01);
        EXPECT_NEAR(out.items[0].y, 4, 0.01);
    }
}

TYPED_TEST(GyroRobotPoseEstimatorTest, PublishesNoPoseWithoutTagsOrHeading) {
    const auto camera = tilted_camera();
    auto tags = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    tags.frame_id = 5;
    const auto no_heading = this->estimate(tags, camera, std::nullopt);
    EXPECT_TRUE(no_heading.items.empty());
    EXPECT_EQ(no_heading.frame_id, 5u);
    EXPECT_TRUE(this->estimate({}, camera, 0).items.empty());
    // A heading that contradicts the tags: turned around, or by a quarter.
    EXPECT_TRUE(this->estimate(tags, camera, 170).items.empty());
    EXPECT_TRUE(this->estimate(tags, camera, 80).items.empty());
}

TYPED_TEST(GyroRobotPoseEstimatorTest, AsksForTheHeadingAtTheTimeOfThePicture) {
    const auto camera = tilted_camera();
    auto tags = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    tags.timestamp += 1234ms;
    std::chrono::steady_clock::time_point asked;
    Detections<RobotPose> out;
    TypeParam(camera, field(), {}, [&](auto time) {
        asked = time;
        return std::optional(-10 * kDegree);
    }).estimate(tags, out);
    EXPECT_EQ(asked, tags.timestamp);
    EXPECT_EQ(out.items.size(), 1u);
}

TYPED_TEST(GyroRobotPoseEstimatorTest, UsesTheFloor) {
    const auto camera = tilted_camera();
    estimate::GyroRobotPoseEstimatorConfig tags_only;
    tags_only.height_std_m = 100;
    Transform raised = robot_at(8.31, 4.02, -10);
    raised.translation[2] = 0.1;  // driving over something
    const auto tags = test::look_at_field(raised, camera, field());
    ASSERT_FALSE(tags.items.empty());

    const auto free = this->estimate(tags, camera, -10, tags_only);
    ASSERT_EQ(free.items.size(), 1u);
    EXPECT_NEAR(free.items[0].z, 0.1, 1e-3);
    EXPECT_NEAR(free.items[0].x, 8.31, 1e-3);

    // Expecting the floor must not cost the pose, and must make the height more certain.
    const auto floor = this->estimate(tags, camera, -10);
    ASSERT_EQ(floor.items.size(), 1u);
    EXPECT_NEAR(floor.items[0].x, 8.31, 0.05);
    EXPECT_NEAR(floor.items[0].y, 4.02, 0.05);
    EXPECT_LT(floor.items[0].std_z, free.items[0].std_z);
    EXPECT_LE(floor.items[0].std_z, 0.05);
}

// Three distant tags close together: OpenCV's solver gets stuck a metre away from the robot here.
TYPED_TEST(GyroRobotPoseEstimatorTest, PublishesNoUnfinishedSolution) {
    const config::CameraSetup camera{
        .intrinsics = {.fx = 1027.045534, .fy = 1019.595674, .cx = 647.337245, .cy = 314.937270}, .mount = {.x = 0.25, .z = 0.85}};
    estimate::GyroRobotPoseEstimatorConfig config;
    config.heading_std_deg = 0.5;
    config.corner_noise_px = 0.3;
    Detections<TagDetection> tags;
    tags.items = {{.id = 17, .corners = {998.80, 309.98, 967.89, 309.31, 968.36, 281.56, 999.09, 281.42}},
                  {.id = 29, .corners = {1060.59, 340.79, 1042.64, 340.66, 1042.83, 323.96, 1060.52, 324.12}},
                  {.id = 30, .corners = {1108.89, 341.93, 1089.71, 341.78, 1090.01, 324.81, 1109.60, 324.65}}};
    const auto out = this->estimate(tags, camera, -152.8308, config);
    ASSERT_EQ(out.items.size(), 1u);
    EXPECT_NEAR(out.items[0].x, 11.0527, 0.15);
    EXPECT_NEAR(out.items[0].y, 1.5853, 0.15);
}
