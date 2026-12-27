#include "stages/detect/ArucoTagDetector.hpp"
#include "stages/estimate/NapaRobotPoseEstimator.hpp"
#include "stages/estimate/OpenCvRobotPoseEstimator.hpp"
#include "support/TagScene.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

using namespace mosaic;

namespace {
    const config::FieldLayout& field() {
        static const auto layout = config::FieldLayout::load(MOSAIC_SOURCE_DIR "/field_maps/2026-rebuilt.json");
        return layout;
    }

    // The robot standing on the floor.
    Transform robot_at(double x, double y, double heading_degrees) {
        return {rotation_from_degrees(0, 0, heading_degrees), {x, y, 0}};
    }

    RobotPose expected_pose(double x, double y, double heading_degrees) {
        const double half = heading_degrees * std::numbers::pi / 360;
        return {.x = x, .y = y, .qw = std::cos(half), .qz = std::sin(half)};
    }

    void expect_near(const RobotPose& actual, const RobotPose& expected, double metres, double radians) {
        EXPECT_NEAR(actual.x, expected.x, metres);
        EXPECT_NEAR(actual.y, expected.y, metres);
        EXPECT_NEAR(actual.z, expected.z, metres);
        EXPECT_LT(test::angle_between(actual, expected), radians);
    }

    Detections<TagDetection> only(Detections<TagDetection> tags, const std::vector<int>& ids) {
        std::erase_if(tags.items, [&](const TagDetection& t) { return std::ranges::find(ids, t.id) == ids.end(); });
        return tags;
    }

    config::CameraSetup tilted_camera() {
        return {.intrinsics = {.fx = 900, .fy = 905, .cx = 640, .cy = 360, .distortion = {0.05, -0.1, 0.001, -0.002, 0.02}},
                .mount = {.x = 0.25, .y = -0.1, .z = 0.5, .roll = 2, .pitch = -15, .yaw = 20}};
    }
}  // namespace

// Every estimator must behave the same from the outside.
template <typename Estimator>
class RobotPoseEstimatorTest : public testing::Test {
protected:
    static Detections<RobotPose> estimate(const Detections<TagDetection>& in, const config::CameraSetup& camera) {
        Detections<RobotPose> out;
        out.items.resize(3);  // leftovers in a reused slot
        Estimator(camera, field(), estimate::RobotPoseEstimatorConfig{}).estimate(in, out);
        return out;
    }
};

using EstimatorTypes = testing::Types<estimate::OpenCvRobotPoseEstimator, estimate::NapaRobotPoseEstimator>;
TYPED_TEST_SUITE(RobotPoseEstimatorTest, EstimatorTypes);

// Tag 7 is at x = 11.953, y = 0.645, z = 0.889 and faces +x, so the robot stands at a larger x and looks back.
// All expected positions are worked out by hand.
TYPED_TEST(RobotPoseEstimatorTest, SingleTagGivesTheRobotsPlaceOnTheField) {
    struct Case {
        test::Placement tag;  // as the camera sees it
        config::CameraMount mount;
        RobotPose expected;
    };
    const std::array<Case, 5> cases{{
        // Camera in the robot's centre, 2 m in front of the tag.
        {{.forward = 2}, {.z = 0.889}, expected_pose(13.953, 0.645, 180)},
        // Looking towards -x, right is +y. A tag 0.5 m to the right means the robot is 0.5 m further towards -y.
        {{.right = 0.5, .forward = 2}, {.z = 0.889}, expected_pose(13.953, 0.145, 180)},
        // The camera is 0.3 m in front of the robot's centre, so the robot is 0.3 m further back.
        {{.forward = 2}, {.x = 0.3, .z = 0.889}, expected_pose(14.253, 0.645, 180)},
        // The camera is on the robot's left side and looks left, so the robot itself faces +y.
        {{.forward = 2}, {.y = 0.2, .z = 0.889, .yaw = 90}, expected_pose(14.153, 0.645, 90)},
        // The camera is lower than the tag, which therefore appears higher (-down).
        {{.down = -0.389, .forward = 2}, {.z = 0.5}, expected_pose(13.953, 0.645, 180)},
    }};
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const Case& c = cases[i];
        const auto tag = test::exact_detection(7, test::true_pose(c.tag), test::camera());
        const auto out = this->estimate({.items = {tag}}, {.intrinsics = test::camera(), .mount = c.mount});
        ASSERT_EQ(out.items.size(), 1u);
        EXPECT_EQ(out.items[0].tag_count, 1);
        expect_near(out.items[0], c.expected, 2e-3, 2e-3);
        EXPECT_LT(out.items[0].reprojection_error_px, 0.02);
    }
}

TYPED_TEST(RobotPoseEstimatorTest, FindsTheRobotAllOverTheField) {
    int several = 0;
    for (const auto& camera : {config::CameraSetup{.intrinsics = test::camera(), .mount = {.x = 0.3, .z = 0.4}},
                               tilted_camera()}) {
        for (double x = 0.8; x < 16; x += 1.1) {
            for (double y = 0.7; y < 8; y += 1.3) {
                for (int heading = -180; heading < 180; heading += 30) {
                    const auto tags = test::look_at_field(robot_at(x, y, heading), camera, field());
                    if (tags.items.size() < 2) continue;
                    SCOPED_TRACE(testing::Message() << x << ", " << y << ", " << heading);
                    ++several;
                    const auto out = this->estimate(tags, camera);
                    ASSERT_EQ(out.items.size(), 1u);
                    EXPECT_EQ(out.items[0].tag_count, static_cast<int>(tags.items.size()));
                    // Two distant tags on one wall, seen head-on, barely fix the pose: there SQPNP, which NAPA uses
                    // as it is, turns a rounding error into decimetres. That's fine if the std devs say so (they do
                    // in metres then, not millimetres).
                    const RobotPose& p = out.items[0];
                    const double std_position = std::hypot(p.std_x, p.std_y, p.std_z);
                    const double allowed_std_devs = std_position > 0.5 ? 1 : 0.2;
                    expect_near(p, expected_pose(x, y, heading), 5e-3 + allowed_std_devs * std_position,
                                2e-3 + allowed_std_devs * std::hypot(p.std_rx, p.std_ry, p.std_rz));
                }
            }
        }
    }
    EXPECT_GT(several, 200);
}

TYPED_TEST(RobotPoseEstimatorTest, AmbiguityTellsWhenTheMirroredPoseFitsToo) {
    const auto camera = tilted_camera();
    const auto noisy_ambiguity = [&](const Transform& robot, const std::vector<int>& ids) {
        auto tags = only(test::look_at_field(robot, camera, field()), ids);
        EXPECT_EQ(tags.items.size(), ids.size());
        for (auto& tag : tags.items)
            for (int i = 0; i < 8; ++i) tag.corners[i] += i % 3 == 0 ? 0.4 : -0.2;
        const auto out = this->estimate(tags, camera);
        return out.items.empty() ? -1 : out.items[0].ambiguity;
    };
    EXPECT_GT(noisy_ambiguity(robot_at(10.7, 4.6, -30), {15, 16}), 0.5);   // two far tags on one wall, head-on
    EXPECT_EQ(noisy_ambiguity(robot_at(8.3, 4, -10), {3, 4, 15, 16}), 0);  // tags at different distances
}

TYPED_TEST(RobotPoseEstimatorTest, IgnoresATagThatIsNotWhereTheMapSaysItIs) {
    const auto camera = tilted_camera();
    const auto good = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    ASSERT_EQ(good.items.size(), 6u);
    for (std::size_t wrong = 0; wrong < good.items.size(); ++wrong) {
        SCOPED_TRACE(good.items[wrong].id);
        auto tags = good;
        for (int i = 0; i < 4; ++i) tags.items[wrong].corners[2 * i] += 60;
        const auto out = this->estimate(tags, camera);
        ASSERT_EQ(out.items.size(), 1u);
        EXPECT_EQ(out.items[0].tag_count, 5);
        expect_near(out.items[0], expected_pose(8.3, 4, -10), 0.01, 5e-3);
    }
    // Two tags that contradict each other: there is no telling which one is right.
    auto two = only(good, {3, 14});
    ASSERT_EQ(two.items.size(), 2u);
    std::swap(two.items[0].id, two.items[1].id);
    EXPECT_TRUE(this->estimate(two, camera).items.empty());
}

TYPED_TEST(RobotPoseEstimatorTest, SkipsUnusableTags) {
    const auto camera = tilted_camera();
    const auto good = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    auto tags = good;
    tags.items.push_back(good.items[0]);
    tags.items.back().id = 99;                            // not on the field
    tags.items[1].corners[4] = std::nan("");
    tags.items.push_back(good.items[2]);                  // the same id twice
    const auto out = this->estimate(tags, camera);
    ASSERT_EQ(out.items.size(), 1u);
    EXPECT_EQ(out.items[0].tag_count, 4);
    expect_near(out.items[0], expected_pose(8.3, 4, -10), 5e-3, 2e-3);

    TagDetection bow_tie = test::exact_detection(7, test::true_pose({.yaw = 0.5}), test::camera());
    std::swap(bow_tie.corners[0], bow_tie.corners[2]);
    std::swap(bow_tie.corners[1], bow_tie.corners[3]);
    EXPECT_TRUE(this->estimate({.items = {bow_tie}}, {.intrinsics = test::camera(), .mount = {}}).items.empty());
}

TYPED_TEST(RobotPoseEstimatorTest, PublishesAnEmptyResultForNoTags) {
    const auto out = this->estimate({.items = {}, .timestamp = {}, .frame_id = 5}, tilted_camera());
    EXPECT_TRUE(out.items.empty());
    EXPECT_EQ(out.frame_id, 5u);
}

TYPED_TEST(RobotPoseEstimatorTest, WorksFromPictures) {
    detect::ArucoTagDetector detector;
    const config::CameraSetup camera{.intrinsics = test::camera(), .mount = {.z = 0.889}};
    // Turned by `yaw` as seen from above, the tag stays at the same place in the picture while the robot moves
    // around it.
    for (const double yaw : {0.5, -0.7, 1.0}) {
        SCOPED_TRACE(yaw);
        Detections<TagDetection> tags;
        detector.detect(test::render({{.forward = 1.5, .yaw = yaw}}), tags);
        const auto out = this->estimate(tags, camera);
        ASSERT_EQ(out.items.size(), 1u);
        const RobotPose expected = expected_pose(11.953 + 1.5 * std::cos(yaw), 0.645 - 1.5 * std::sin(yaw),
                                                 180 - yaw * 180 / std::numbers::pi);
        expect_near(out.items[0], expected, 0.08, 0.05);
        EXPECT_EQ(out.frame_id, 42u);
        EXPECT_EQ(out.timestamp, tags.timestamp);
    }
}

// The robot code trusts the std devs, so they must match how much the poses really scatter.
TYPED_TEST(RobotPoseEstimatorTest, StdDevsMatchTheRealScatter) {
    const auto camera = tilted_camera();
    const auto exact = test::look_at_field(robot_at(8.3, 4, -10), camera, field());
    std::mt19937 random(1);  // fixed seed: the same numbers on every run
    std::normal_distribution<double> noise(0, 1);
    constexpr int kSamples = 600;
    cv::Vec4d squares, reported;
    for (int n = 0; n < kSamples; ++n) {
        auto tags = exact;
        for (auto& tag : tags.items)
            for (double& c : tag.corners) c += noise(random);
        const auto out = this->estimate(tags, camera);
        ASSERT_EQ(out.items.size(), 1u);
        const RobotPose& p = out.items[0];
        const double heading = 2 * std::atan2(p.qz, p.qw) + 10 * std::numbers::pi / 180;
        const cv::Vec4d error(p.x - 8.3, p.y - 4, p.z, heading), sigma(p.std_x, p.std_y, p.std_z, p.std_rz);
        squares += error.mul(error);
        reported += sigma;
    }
    for (int i = 0; i < 4; ++i) {
        const double real = std::sqrt(squares[i] / kSamples);
        EXPECT_NEAR(reported[i] / kSamples / real, 1, 0.2) << "axis " << i << ", real scatter " << real;
    }
}

// Results of NAPA 1.1.0's own CameraPoseSolver (Python) on WPILib's 2026 map, for corners with 0.4 px of noise.
TEST(NapaRobotPoseEstimatorTest, MatchesTheOriginalImplementation) {
    struct Reference {
        std::vector<TagDetection> tags;
        int tag_count;
        std::array<double, 3> translation;
        std::array<double, 4> quaternion;
        double error_px, ambiguity;
        std::array<double, 6> std_devs;
    };
    const std::vector<Reference> references{
        // true: 2.4, 0.9, 160 degrees
        {{{29, {506.857, 622.692, 436.261, 624.758, 437.696, 551.742, 507.64, 549.217}}},
         1, {2.40778887, 0.957626421, 0.111226815}, {0.161983408, -0.0219125938, -0.00708282988, 0.986524732}, 0.177060855, 0.251681855,
         {0.111009273, 0.686943574, 0.23727793, 0.0142302604, 0.0987136159, 0.289213129}},
        // true: 4.0, 2.5, 165 degrees
        {{{29, {270.951, 624.726, 233.255, 626.814, 236.199, 585.927, 273.441, 584.619}},
         {30, {371.869, 621.52, 332.68, 623.382, 334.704, 581.235, 373.591, 579.931}}},
         2, {3.97005217, 2.54725926, 0.068680941}, {0.123592289, -0.00873528045, -0.00094565636, 0.992294184}, 0.380719408, 0,
         {0.126507395, 0.122887167, 0.169440654, 0.00643325261, 0.0418343985, 0.0382183352}},
        // true: 6.0, 2.5, 160 degrees
        {{{18, {1199.233, 157.676, 1136.072, 209.523, 1116.605, 111.05, 1176.217, 48.513}},
         {27, {1077.914, 257.121, 1038.1, 289.391, 1025.338, 208.416, 1063.018, 167.791}},
         {29, {335.063, 620.65, 308.41, 621.092, 309.446, 593.371, 335.777, 592.705}},
         {30, {405.568, 617.457, 378.997, 619.155, 379.918, 591.102, 406.759, 589.346}},
         {31, {834.411, 602.252, 806.75, 603.029, 805.129, 575.499, 831.55, 574.309}},
         {32, {904.208, 599.384, 877.574, 600.562, 874.755, 572.715, 901.525, 572.306}}},
         6, {6.00022234, 2.50064191, -0.000558517776}, {0.173575031, 5.19136293e-05, -0.000134526392, 0.984820637}, 0.452725085, 0,
         {0.00372173835, 0.00420043076, 0.00357335979, 0.000989241713, 0.000699134544, 0.000748102839}},
        // true: 8.3, 4.0, -10 degrees
        {{{3, {654.921, 425.106, 604.807, 429.072, 602.508, 378.497, 653.237, 374.195}},
         {4, {767.145, 417.668, 714.179, 420.988, 712.334, 369, 763.718, 365.06}},
         {13, {425.082, 615.952, 408.542, 615.312, 408.185, 597.311, 426.211, 596.462}},
         {14, {470.305, 613.682, 453.069, 614.165, 453.228, 595.253, 471.079, 594.318}},
         {15, {767.53, 602.319, 747.927, 603.961, 746.772, 582.75, 766.759, 582.824}},
         {16, {820.152, 601.174, 799.239, 601.213, 798.365, 582.489, 817.27, 580.49}}},
         6, {8.30075088, 3.99940491, 0.00083564043}, {0.996204338, 0.000100163587, 6.78971998e-05, -0.0870454037}, 0.604576958, 0,
         {0.00957416025, 0.00296485458, 0.00425416279, 0.00137094387, 0.0007302254, 0.000498536239}},
    };
    const estimate::NapaRobotPoseEstimator subject(tilted_camera(), field(), {});

    for (std::size_t i = 0; i < references.size(); ++i) {
        SCOPED_TRACE(i);
        const Reference& r = references[i];
        Detections<RobotPose> out;
        subject.estimate({.items = r.tags}, out);
        ASSERT_EQ(out.items.size(), 1u);
        const RobotPose& p = out.items[0];
        EXPECT_EQ(p.tag_count, r.tag_count);
        const RobotPose expected{.x = r.translation[0], .y = r.translation[1], .z = r.translation[2],
                                 .qw = r.quaternion[0], .qx = r.quaternion[1], .qy = r.quaternion[2],
                                 .qz = r.quaternion[3]};
        expect_near(p, expected, 1e-5, 1e-5);
        EXPECT_NEAR(p.reprojection_error_px, r.error_px, 1e-5);
        if (r.tag_count == 1) {  // NAPA has none for several tags
            EXPECT_NEAR(p.ambiguity, r.ambiguity, 1e-5);
        }
        // Not exactly equal for several tags on one wall: NAPA finds the mirrored pose with OpenCV's IPPE.
        const std::array<double, 6> std_devs{p.std_x, p.std_y, p.std_z, p.std_rx, p.std_ry, p.std_rz};
        for (int k = 0; k < 6; ++k) EXPECT_NEAR(std_devs[k] / r.std_devs[k], 1, 0.01) << k;
    }
}
