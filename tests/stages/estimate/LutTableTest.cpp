#include "stages/estimate/LutTable.hpp"

#include <gtest/gtest.h>

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mosaic;

namespace {
    // Written by the Pose-Estimation-LUT project's own code, see generate.py next to it.
    const std::string kReferenceFile = MOSAIC_SOURCE_DIR "/tests/data/lut/tag_7.lut";
    constexpr double kDegree = std::numbers::pi / 180;
}  // namespace

TEST(LutTableTest, MatchesThePythonReference) {
    const estimate::LutTable table(kReferenceFile);
    EXPECT_EQ(table.header().tag_id, 7u);
    EXPECT_EQ(table.header().partner_id, 23u);
    EXPECT_EQ(table.header().n_entries, 7160u);
    EXPECT_DOUBLE_EQ(table.header().fy, 905);
    EXPECT_DOUBLE_EQ(table.header().field_length, 16.541);
    EXPECT_STREQ(table.header().field_layout, "2026-rebuilt-welded.json");

    struct Case {
        estimate::LutTable::Pixels pixels;
        double gyro, x, y, heading, error_px;  // lookup.py's results
    };
    const std::vector<Case> cases{
        {{933.776, 509.030, 910.397, 512.048, 905.946, 471.167, 930.276, 464.594}, -2.2194, 14.0000, 3.7500, -2.181662, 8.39373},
        {{728.805, 341.763, 596.379, 349.725, 596.814, 228.217, 721.919, 214.275}, 2.9032, 13.2500, 0.5000, 2.879793, 37.94673},
        {{289.349, 270.559, 78.623, 238.622, 103.819, 63.650, 298.872, 109.346}, 2.2379, 13.0000, 0.2500, 2.181662, 69.37803},
        {{1185.564, 442.028, 1155.612, 451.982, 1142.764, 386.321, 1173.466, 370.378}, -1.8039, 13.0000, 3.2500, -1.745329, 11.88415},
        {{1053.792, 488.465, 1004.902, 492.737, 998.607, 442.458, 1046.776, 435.564}, -2.6488, 15.2500, 2.2500, -2.617994, 10.21415},
        {{578.680, 527.474, 539.632, 527.944, 539.905, 488.843, 578.702, 487.812}, 2.9889, 15.7500, 1.5000, 2.967060, 3.92744},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const Case& c = cases[i];
        const auto match = table.nearest(c.pixels, c.gyro, 8 * kDegree);
        ASSERT_TRUE(match);
        const auto pose = table.pose(match->cell);
        EXPECT_NEAR(pose.x, c.x, 1e-6);
        EXPECT_NEAR(pose.y, c.y, 1e-6);
        EXPECT_NEAR(std::remainder(pose.heading - c.heading, 2 * std::numbers::pi), 0, 1e-5);
        EXPECT_NEAR(match->error_px, c.error_px, 1e-3);
        // Finding the same entry by its pose must give the same corners.
        EXPECT_EQ(table.cell_at(pose), match->cell);
        const auto stored = table.pixels(match->cell);
        ASSERT_TRUE(stored);
        EXPECT_NEAR(cv::norm(*stored - c.pixels) / 2, match->error_px, 1e-3);
    }
    EXPECT_FALSE(table.nearest(cases[0].pixels, 0, 8 * kDegree));  // looks away from the tag
}

TEST(LutTableTest, KnowsWhereItHasNoEntries) {
    const estimate::LutTable table(kReferenceFile);
    // Every entry can be found, and exactly as many as the file has.
    std::uint32_t found = 0;
    for (std::uint32_t theta = 0; theta < table.header().n_theta; ++theta)
        for (int x = -1; x < 70; ++x)
            for (int y = -1; y < 35; ++y) found += table.pixels({theta, x, y}).has_value();
    EXPECT_EQ(found, table.header().n_entries);
    EXPECT_FALSE(table.pixels({table.header().n_theta, 53, 2}));
    EXPECT_FALSE(table.linearize({0, 0, 0}));
}

TEST(LutTableTest, RejectsDamagedFiles) {
    std::ifstream file(kReferenceFile, std::ios::binary);
    const std::string good{std::istreambuf_iterator<char>(file), {}};
    const auto error_of = [](const std::string& content) -> std::string {
        const std::string path = testing::TempDir() + "damaged_" + std::to_string(::getpid()) + ".lut";
        std::ofstream(path, std::ios::binary) << content;
        std::string message = "no error";
        try {
            estimate::LutTable table(path);
        } catch (const std::runtime_error& e) {
            message = e.what();
        }
        ::unlink(path.c_str());
        return message;
    };
    const auto with = [&](std::size_t position, std::uint32_t value) {
        std::string bad = good;
        std::memcpy(bad.data() + position, &value, sizeof(value));
        return bad;
    };
    EXPECT_EQ(error_of(good), "no error");
    EXPECT_NE(error_of("").find("cannot be mapped"), std::string::npos);
    EXPECT_NE(error_of("not a table").find("is not a lookup table"), std::string::npos);
    EXPECT_NE(error_of(with(0, 0)).find("is not a lookup table"), std::string::npos);
    EXPECT_NE(error_of(with(8, 2)).find("format version 2, expected 1"), std::string::npos);
    EXPECT_NE(error_of(good.substr(0, good.size() - 1)).find("is cut off"), std::string::npos);
    EXPECT_NE(error_of(good + "x").find("longer than expected"), std::string::npos);
    EXPECT_NE(error_of(with(16, 0xffffffff)).find("is cut off"), std::string::npos);        // number of entries
    EXPECT_NE(error_of(with(256 + 4, 0xffffffff)).find("damaged index"), std::string::npos);  // first run of a heading
    EXPECT_THROW(estimate::LutTable("/does/not/exist.lut"), std::runtime_error);
}
