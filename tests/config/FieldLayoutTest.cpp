#include "config/FieldLayout.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <string>

using namespace mosaic;

namespace {
    std::string file_with(const std::string& json) {
        const std::string path = testing::TempDir() + "field_layout_test_" +
                                 testing::UnitTest::GetInstance()->current_test_info()->name() + ".json";
        std::ofstream(path) << json;
        return path;
    }

    std::string error_of(const std::string& json) {
        try {
            (void)config::FieldLayout::load(file_with(json));
        } catch (const std::runtime_error& e) {
            return e.what();
        }
        return "no error";
    }

    std::string tag(int id, double x, double y, const std::string& quaternion = R"("W": 1.0, "X": 0, "Y": 0, "Z": 0)") {
        return R"({"ID": )" + std::to_string(id) + R"(, "pose": {"translation": {"x": )" + std::to_string(x) +
               R"(, "y": )" + std::to_string(y) + R"(, "z": 0.5}, "rotation": {"quaternion": {)" + quaternion + "}}}}";
    }

    std::string wpilib_file(const std::string& tags) {
        return R"({"tags": [)" + tags + R"(], "field": {"length": 16.0, "width": 8.0}})";
    }
}  // namespace

// Expected values are from WPILib's own 2026-rebuilt-welded.json.
TEST(FieldLayoutTest, The2026MapIsInWpilibsFrame) {
    const auto layout = config::FieldLayout::load(MOSAIC_SOURCE_DIR "/field_maps/2026-rebuilt.json");
    EXPECT_EQ(layout.field_from_tag.size(), 32u);
    EXPECT_DOUBLE_EQ(layout.length, 16.541);
    EXPECT_DOUBLE_EQ(layout.width, 8.069);

    struct Expected {
        int id;
        double x, y, z, facing_degrees;
    };
    for (const Expected& e : std::array<Expected, 5>{{{1, 11.8780, 7.4248, 0.889, 180},
                                                      {2, 11.9154, 4.6380, 1.12395, 90},
                                                      {5, 11.9154, 3.4312, 1.12395, 270},
                                                      {20, 5.2292, 4.0346, 1.12395, 0},
                                                      {31, 0.0081, 3.7457, 0.55245, 0}}}) {
        SCOPED_TRACE(e.id);
        const Transform& actual = layout.field_from_tag.at(e.id);
        EXPECT_NEAR(actual.translation[0], e.x, 1e-4);
        EXPECT_NEAR(actual.translation[1], e.y, 1e-4);
        EXPECT_NEAR(actual.translation[2], e.z, 1e-4);
        const double angle = e.facing_degrees * std::numbers::pi / 180;
        EXPECT_NEAR(actual.rotation(0, 0), std::cos(angle), 1e-6);  // the direction the tag faces
        EXPECT_NEAR(actual.rotation(1, 0), std::sin(angle), 1e-6);
        EXPECT_NEAR(actual.rotation(2, 2), 1, 1e-6);  // upright
    }
}

TEST(FieldLayoutTest, PosesAreUsedAsTheyAre) {
    const auto layout = config::FieldLayout::load(
        file_with(wpilib_file(tag(3, 2, 1) + ", " + tag(4, 15, 7, R"("W": 0, "X": 0, "Y": 0, "Z": 1)"))));
    ASSERT_EQ(layout.field_from_tag.size(), 2u);
    EXPECT_DOUBLE_EQ(layout.field_from_tag.at(3).translation[0], 2);
    EXPECT_DOUBLE_EQ(layout.field_from_tag.at(3).rotation(0, 0), 1);
    EXPECT_DOUBLE_EQ(layout.field_from_tag.at(4).translation[1], 7);
    EXPECT_DOUBLE_EQ(layout.field_from_tag.at(4).rotation(0, 0), -1);
}

TEST(FieldLayoutTest, RejectsBadMaps) {
    EXPECT_NE(error_of(wpilib_file(tag(3, -5, 1))).find("tag 3 is outside the field"), std::string::npos);
    EXPECT_NE(error_of(wpilib_file(tag(3, 1, 1) + "," + tag(3, 2, 2))).find("tag 3 is listed twice"), std::string::npos);
    EXPECT_NE(error_of(wpilib_file(tag(3, 1, 1, R"("W": 1.0, "X": 1, "Y": 0, "Z": 0)"))).find("length 1"),
              std::string::npos);
    EXPECT_NE(error_of(wpilib_file(tag(3, 1, 1, R"("W": 1.0, "X": 0, "Y": 0)"))).find("missing 'Z'"),
              std::string::npos);
    EXPECT_NE(error_of(wpilib_file("")).find("field layout: "), std::string::npos);
    EXPECT_NE(error_of(R"({"something": 1})").find("missing 'field'"), std::string::npos);
    EXPECT_NE(error_of("not json").find("field layout: "), std::string::npos);
    EXPECT_THROW((void)config::FieldLayout::load(std::string("/does/not/exist.json")), std::runtime_error);
}
