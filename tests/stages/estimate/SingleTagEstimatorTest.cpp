#include "stages/detect/ArucoTagDetector.hpp"
#include "stages/estimate/NapaSingleTagEstimator.hpp"
#include "stages/estimate/OpenCvSingleTagEstimator.hpp"
#include "support/TagScene.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>

using namespace mosaic;

namespace {
    // Written out by hand rather than with to_tag_pose(), to check the axis conventions independently.
    TagPose expected_pose(const test::Placement& p) {
        const double heading = std::numbers::pi + p.yaw;  // the tag's +X points back at the camera
        TagPose e{.tag_id = 7, .x = p.forward, .y = -p.right, .z = -p.down};
        e.qw = std::cos(heading / 2) * std::cos(p.pitch / 2);
        e.qx = -std::sin(heading / 2) * std::sin(p.pitch / 2);
        e.qy = std::cos(heading / 2) * std::sin(p.pitch / 2);
        e.qz = std::sin(heading / 2) * std::cos(p.pitch / 2);
        return e;
    }

    void expect_near(const TagPose& actual, const TagPose& expected, double metres, double radians) {
        EXPECT_NEAR(actual.x, expected.x, metres);
        EXPECT_NEAR(actual.y, expected.y, metres);
        EXPECT_NEAR(actual.z, expected.z, metres);
        EXPECT_LT(test::angle_between(actual, expected), radians);
    }

    const std::array<test::Placement, 5> kPlacements{{
        {.right = 0.3, .down = 0.1, .forward = 2, .yaw = 0.5},
        {.right = -0.6, .down = -0.2, .forward = 2.5, .yaw = -0.7},
        {.right = 0.1, .down = 0.2, .forward = 1, .pitch = 0.5},
        {.right = -0.2, .down = 0.3, .forward = 1.5, .yaw = 0.4, .pitch = -0.4},
        {.right = 0, .down = 0, .forward = 3, .yaw = 1.0},
    }};
}  // namespace

// Every estimator must behave the same from the outside.
template <typename Estimator>
class SingleTagEstimatorTest : public testing::Test {
protected:
    Detections<TagPose> estimate(const Detections<TagDetection>& in, const config::CameraIntrinsics& camera) {
        Detections<TagPose> out;
        out.items.resize(3);  // leftovers in a reused slot
        Estimator(camera, estimate::SingleTagEstimatorConfig{}).estimate(in, out);
        return out;
    }
};

using EstimatorTypes = testing::Types<estimate::OpenCvSingleTagEstimator, estimate::NapaSingleTagEstimator>;
TYPED_TEST_SUITE(SingleTagEstimatorTest, EstimatorTypes);

TYPED_TEST(SingleTagEstimatorTest, RecoversExactPosesInWpilibAxes) {
    config::CameraIntrinsics camera = test::camera();
    camera.distortion = {0.05, -0.1, 0.001, -0.002, 0.02};
    for (const auto& placement : kPlacements) {
        Detections<TagDetection> in{.items = {test::exact_detection(7, test::true_pose(placement), camera)}};
        const auto out = this->estimate(in, camera);
        ASSERT_EQ(out.items.size(), 1u);
        EXPECT_EQ(out.items[0].tag_id, 7);
        expect_near(out.items[0], expected_pose(placement), 1e-3, 2e-3);
        EXPECT_LT(out.items[0].reprojection_error_px, 0.02);
        EXPECT_LT(out.items[0].ambiguity, 0.1);
    }
}

// Rotations of exactly 180 degrees, which OpenCV's own IPPE solver gets wrong.
TYPED_TEST(SingleTagEstimatorTest, HandlesTagsSquarelyFacingTheCamera) {
    for (const auto& placement : {test::Placement{}, {.right = 0.3, .down = 0.2, .forward = 1.5},
                                  {.forward = 1, .pitch = 0.5}, {.forward = 1, .pitch = -0.3}}) {
        const auto tag = test::exact_detection(7, test::true_pose(placement), test::camera());
        const auto out = this->estimate({.items = {tag}}, test::camera());
        ASSERT_EQ(out.items.size(), 1u);
        expect_near(out.items[0], expected_pose(placement), 1e-3, 2e-3);
        EXPECT_LT(out.items[0].reprojection_error_px, 0.02);
    }
}

TYPED_TEST(SingleTagEstimatorTest, RecoversPosesFromPictures) {
    detect::ArucoTagDetector detector;
    for (const auto& placement : kPlacements) {
        Detections<TagDetection> tags;
        detector.detect(test::render({placement}), tags);
        const auto out = this->estimate(tags, test::camera());
        ASSERT_EQ(out.items.size(), 1u);
        expect_near(out.items[0], expected_pose(placement), 0.03 * placement.forward, 0.1);
        EXPECT_EQ(out.frame_id, 42u);
        EXPECT_EQ(out.timestamp, tags.timestamp);
    }
}

TYPED_TEST(SingleTagEstimatorTest, DropsImpossibleCornersButKeepsTheRest) {
    TagDetection good = test::exact_detection(3, test::true_pose({.yaw = 0.5}), test::camera());
    TagDetection bow_tie = good;
    std::swap(bow_tie.corners[0], bow_tie.corners[2]);
    std::swap(bow_tie.corners[1], bow_tie.corners[3]);
    TagDetection nan = good;
    nan.corners[4] = std::nan("");
    const auto out = this->estimate({.items = {bow_tie, nan, good}}, test::camera());
    ASSERT_EQ(out.items.size(), 1u);
    EXPECT_EQ(out.items[0].tag_id, 3);
}

TYPED_TEST(SingleTagEstimatorTest, PublishesAnEmptyResultForNoTags) {
    const auto out = this->estimate({.items = {}, .timestamp = {}, .frame_id = 5}, test::camera());
    EXPECT_TRUE(out.items.empty());
    EXPECT_EQ(out.frame_id, 5u);
}

TYPED_TEST(SingleTagEstimatorTest, UncertaintyGrowsWithDistance) {
    const auto at = [&](double metres) {
        const auto pose = test::true_pose({.forward = metres, .yaw = 0.7});
        return this->estimate({.items = {test::exact_detection(7, pose, test::camera())}}, test::camera()).items.at(0);
    };
    EXPECT_GT(at(4).std_x, 2 * at(1).std_x);
    EXPECT_GT(at(4).std_x, at(4).std_y);  // distance is what one tag measures worst
}

// Results of NAPA 1.1.0's own SingleTagPoseSolver (Python), for corners with 0.3 px of noise.
TEST(NapaSingleTagEstimatorTest, MatchesTheOriginalImplementation) {
    struct Reference {
        std::array<double, 8> corners;
        std::array<double, 3> translation;
        std::array<double, 4> quaternion;
        double error_px, ambiguity;
        std::array<double, 6> std_devs;
    };
    const std::array<Reference, 4> references{{
        {{713.313, 367.756, 810.99, 374.183, 807.323, 473.607, 708.114, 467.638},
         {1.50109687, -0.200077252, -0.100191937}, {0.0532152325, 0.0182701008, -0.997937005, -0.030920474},
         0.0961102057, 0.0930888392,
         {0.0150347965, 0.00226315154, 0.00140936954, 0.0220757451, 0.0872867006, 0.197880723}},
        {{519.263, 317.238, 474.35, 329.624, 459.006, 280.919, 504.623, 270.638},
         {3.00073538, 0.500091905, 0.200173775}, {0.256279602, -0.0371359488, -0.146814538, -0.954666004},
         0.200290606, 0.281491384,
         {0.0621195682, 0.0105631635, 0.00453742027, 0.0782825359, 0.277903358, 0.446096028}},
        {{632.53, 341.057, 669.433, 341.298, 669.08, 378.808, 632.039, 378.471},
         {3.98662063, -0.0474875042, 0.000460174037}, {0.0143923178, -0.0692193743, -0.997485803, -0.00485924441},
         0.037090475, 0.450057867,
         {0.11011391, 0.00273410734, 0.00236473111, 0.0280510254, 0.301285375, 0.351389174}},
        {{857.854, 639.178, 934.33, 535.706, 1092.047, 649.316, 1031.858, 778.508},
         {0.79936443, -0.299501228, -0.249719695}, {0.325966214, 0.268151876, -0.839043253, 0.343288533},
         0.350342539, 0.0259886167,
         {0.00386000345, 0.00153324407, 0.00134990458, 0.00641052173, 0.00967872463, 0.00812514738}},
    }};
    const config::CameraIntrinsics camera{
        .fx = 900, .fy = 905, .cx = 640, .cy = 360, .distortion = {0.05, -0.1, 0.001, -0.002, 0.02}};
    const estimate::NapaSingleTagEstimator subject(camera, {});

    for (const Reference& r : references) {
        Detections<TagPose> out;
        subject.estimate({.items = {TagDetection{.id = 7, .corners = r.corners}}}, out);
        ASSERT_EQ(out.items.size(), 1u);
        const TagPose& p = out.items[0];
        const TagPose expected{.x = r.translation[0], .y = r.translation[1], .z = r.translation[2],
                               .qw = r.quaternion[0], .qx = r.quaternion[1], .qy = r.quaternion[2],
                               .qz = r.quaternion[3]};
        expect_near(p, expected, 1e-6, 1e-5);
        EXPECT_NEAR(p.reprojection_error_px, r.error_px, 1e-5);
        EXPECT_NEAR(p.ambiguity, r.ambiguity, 1e-5);
        const std::array<double, 6> std_devs{p.std_x, p.std_y, p.std_z, p.std_rx, p.std_ry, p.std_rz};
        for (int i = 0; i < 6; ++i) EXPECT_NEAR(std_devs[i], r.std_devs[i], 1e-5 + 1e-4 * r.std_devs[i]) << i;
    }
}
