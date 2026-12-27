#include "config/CameraSetup.hpp"
#include "config/FieldLayout.hpp"
#include "config/RuntimeConfig.hpp"
#include "network/HeadingReceiver.hpp"
#include "network/NetworkTablesClient.hpp"
#include "stages/detect/ArucoTagDetector.hpp"
#include "stages/estimate/GyroPoseSolver.hpp"
#include "stages/estimate/LutRobotPoseEstimator.hpp"
#include "stages/estimate/RobotPoseEstimatorConfig.hpp"
#include "stages/publish/ConsolePublisher.hpp"
#include "stages/publish/NetworkTablesPublisher.hpp"
#if MOSAIC_WITH_NAPA
#include "stages/detect/NapaTagDetector.hpp"
#endif

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

using namespace mosaic;

namespace {
    config::RuntimeConfig parse(const std::string& yaml) {
        const std::string path =
            testing::TempDir() + "runtime_config_test_" +
            testing::UnitTest::GetInstance()->current_test_info()->name() + ".yaml";
        std::ofstream(path) << "%YAML:1.0\n---\n" << yaml;
        return config::RuntimeConfig(path);
    }

    template <typename Config>
    std::string error_of(const std::string& yaml, const std::string& kind, const std::string& id) {
        try {
            (void)parse(yaml).get<Config>(kind, id);
        } catch (const std::runtime_error& e) {
            return e.what();
        }
        return "no error";
    }
}  // namespace

TEST(RuntimeConfigTest, ReadsEveryValueType) {
    const auto runtime = parse(R"(cameras:
  front: { fx: 900, fy: 901.5, cx: 640, cy: 360, distortion: [ 0.1, -0.2, 0, 0 ] }
detectors:
  tags: { corner_refinement: "none", use_aruco3: true, max_corrected_bits: 1 }
)");
    const auto camera = runtime.get<config::CameraIntrinsics>("cameras", "front");
    EXPECT_DOUBLE_EQ(camera.fx, 900);
    EXPECT_DOUBLE_EQ(camera.fy, 901.5);
    EXPECT_EQ(camera.distortion, (std::vector<double>{0.1, -0.2, 0, 0}));
    const auto detector = runtime.get<detect::ArucoTagDetectorConfig>("detectors", "tags");
    EXPECT_EQ(detector.corner_refinement, "none");
    EXPECT_TRUE(detector.use_aruco3);
    EXPECT_EQ(detector.max_corrected_bits, 1);
}

TEST(RuntimeConfigTest, MissingEntriesUseDefaults) {
    const auto runtime = parse("detectors:\n  other: { use_aruco3: true }\n");
    EXPECT_FALSE(runtime.get<detect::ArucoTagDetectorConfig>("detectors", "tags").use_aruco3);
    EXPECT_DOUBLE_EQ(runtime.get<estimate::RobotPoseEstimatorConfig>("estimators", "poses").tag_size_m, 0.1651);
}

TEST(RuntimeConfigTest, MistakesNameTheKey) {
    using Aruco = detect::ArucoTagDetectorConfig;
    EXPECT_EQ(error_of<Aruco>("detectors:\n  tags: { use_arucoo3: true }\n", "detectors", "tags"),
              "config: 'detectors.tags': unknown key 'use_arucoo3'");
    EXPECT_EQ(error_of<Aruco>("detectors:\n  tags: { max_corrected_bits: \"three\" }\n", "detectors", "tags"),
              "config: 'detectors.tags.max_corrected_bits' must be a whole number");
    EXPECT_EQ(error_of<Aruco>("detectors:\n  tags: { corner_refinement: \"best\" }\n", "detectors", "tags"),
              "config: 'detectors.tags': corner_refinement must be none, subpix, contour or apriltag");
    EXPECT_EQ(error_of<config::CameraIntrinsics>("cameras:\n  front: { fx: 900 }\n", "cameras", "front"),
              "config: missing 'cameras.front.fy'");
    EXPECT_EQ(error_of<estimate::GyroRobotPoseEstimatorConfig>("estimators:\n  poses: { heading_std_deg: -1 }\n",
                                                               "estimators", "poses"),
              "config: 'estimators.poses': heading_std_deg must not be negative");
    try {
        (void)parse("network: { port: 5810 }\n").get_section<network::NetworkTablesConfig>("network");
        FAIL();
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "config: 'network': set either team or server");
    }
}

TEST(RuntimeConfigTest, CameraMountMustBeComplete) {
    const std::string start = "cameras:\n  front: { fx: 900, fy: 900, cx: 640, cy: 360";
    EXPECT_EQ(error_of<config::CameraSetup>(start + " }\n", "cameras", "front"),
              "config: missing 'cameras.front.mount'");
    EXPECT_EQ(error_of<config::CameraSetup>(start + ", mount: { x: 0, y: 0, z: 0, roll: 0, pitch: 0 } }\n", "cameras",
                                            "front"),
              "config: missing 'cameras.front.mount.yaw'");
    EXPECT_EQ(error_of<config::CameraSetup>(
                  start + ", mount: { x: 0, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0, tilt: 1 } }\n", "cameras", "front"),
              "config: 'cameras.front.mount': unknown key 'tilt'");
}

TEST(RuntimeConfigTest, PathsAreRelativeToTheFile) {
    const auto config = parse("estimators:\n  poses: { tables: \"../lut/front\" }\n")
                            .get<estimate::LutRobotPoseEstimatorConfig>("estimators", "poses");
    EXPECT_EQ(config.tables, (std::filesystem::path(testing::TempDir()) / "../lut/front").string());
    EXPECT_EQ(error_of<estimate::LutRobotPoseEstimatorConfig>("", "estimators", "poses"),
              "config: missing 'estimators.poses.tables'");
}

TEST(RuntimeConfigTest, MissingFileThrows) {
    EXPECT_THROW(config::RuntimeConfig("/does/not/exist.yaml"), std::runtime_error);
}

TEST(RuntimeConfigTest, TheProjectsOwnFileIsValid) {
    const config::RuntimeConfig runtime(MOSAIC_SOURCE_DIR "/config/runtime.yaml");
    EXPECT_NO_THROW((void)runtime.get<config::CameraSetup>("cameras", "front"));
    EXPECT_NO_THROW((void)config::FieldLayout::load(runtime));  // the path is relative to the file
    EXPECT_NO_THROW((void)runtime.get<detect::ArucoTagDetectorConfig>("detectors", "tags_aruco"));
#if MOSAIC_WITH_NAPA
    EXPECT_NO_THROW((void)runtime.get<detect::NapaTagDetectorConfig>("detectors", "tags_napa"));
#endif
    EXPECT_NO_THROW((void)runtime.get<estimate::RobotPoseEstimatorConfig>("estimators", "poses_napa"));
    EXPECT_NO_THROW((void)runtime.get<estimate::GyroRobotPoseEstimatorConfig>("estimators", "poses_napa_gyro"));
    EXPECT_NO_THROW((void)runtime.get<estimate::GyroRobotPoseEstimatorConfig>("estimators", "poses_opencv_gyro"));
    EXPECT_NO_THROW((void)runtime.get_section<network::NetworkTablesConfig>("network"));
    EXPECT_NO_THROW((void)runtime.get_section<network::HeadingConfig>("heading"));
    EXPECT_NO_THROW((void)runtime.get<publish::NetworkTablesPublisherConfig>("publishers", "network"));
    EXPECT_NO_THROW((void)runtime.get<publish::ConsolePublisherConfig>("publishers", "console"));
}
