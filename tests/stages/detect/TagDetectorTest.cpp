#include "stages/detect/ArucoTagDetector.hpp"
#if MOSAIC_WITH_NAPA
#include "stages/detect/NapaTagDetector.hpp"
#endif
#include "support/TagScene.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

using namespace mosaic;

namespace {
    double worst_corner_error(const TagDetection& found, const TagDetection& expected) {
        double worst = 0;
        for (int i = 0; i < 4; ++i)
            worst = std::max(worst, std::hypot(found.corners[2 * i] - expected.corners[2 * i],
                                               found.corners[2 * i + 1] - expected.corners[2 * i + 1]));
        return worst;
    }
}  // namespace

// Every detector must behave the same from the outside.
template <typename Detector>
class TagDetectorTest : public testing::Test {};

#if MOSAIC_WITH_NAPA
using DetectorTypes = testing::Types<detect::ArucoTagDetector, detect::NapaTagDetector>;
#else
using DetectorTypes = testing::Types<detect::ArucoTagDetector>;
#endif
TYPED_TEST_SUITE(TagDetectorTest, DetectorTypes);

TYPED_TEST(TagDetectorTest, FindsTagsWithAccurateCornersInTheDocumentedOrder) {
    TypeParam subject;
    Detections<TagDetection> out;
    for (const test::Placement& placement :
         {test::Placement{}, {.right = 0.4, .down = -0.2, .forward = 1.2, .yaw = 0.6},
          {.right = -0.5, .down = 0.1, .forward = 3, .yaw = -0.5, .pitch = 0.3}}) {
        subject.detect(test::render({placement}), out);
        ASSERT_EQ(out.items.size(), 1u);
        EXPECT_EQ(out.items[0].id, 7);
        const auto expected = test::exact_detection(7, test::true_pose(placement), test::camera());
        EXPECT_LT(worst_corner_error(out.items[0], expected), 0.5);
    }
}

TYPED_TEST(TagDetectorTest, CarriesTheFramesTimestampAndIdAndClearsOldResults) {
    TypeParam subject;
    Detections<TagDetection> out;
    subject.detect(test::render({{}}), out);
    ASSERT_EQ(out.items.size(), 1u);

    Frame empty = test::render({});
    empty.id = 43;
    subject.detect(empty, out);
    EXPECT_TRUE(out.items.empty());
    EXPECT_EQ(out.frame_id, 43u);
    EXPECT_EQ(out.timestamp, empty.timestamp);
}

TYPED_TEST(TagDetectorTest, FindsSeveralTags) {
    TypeParam subject;
    Detections<TagDetection> out;
    subject.detect(test::render({{.right = -0.5}, {.right = 0.0}, {.right = 0.5}}), out);
    EXPECT_EQ(out.items.size(), 3u);
}

#if MOSAIC_WITH_NAPA
TEST(NapaTagDetectorTest, EdgeFitAndThreadsWork) {
    detect::NapaTagDetector subject({.fit_tag_edges = true, .threads = 2});
    Detections<TagDetection> out;
    const test::Placement placement{.right = 0.2, .forward = 1.5, .yaw = 0.4};
    subject.detect(test::render({placement}), out);
    ASSERT_EQ(out.items.size(), 1u);
    EXPECT_LT(worst_corner_error(out.items[0], test::exact_detection(7, test::true_pose(placement), test::camera())),
              0.3);
}
#endif
