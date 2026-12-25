// The whole program without its main(): video file -> detector -> estimator -> NetworkTables server.

#include "infrastructure/Worker.hpp"
#include "stages/capture/CameraCapture.hpp"
#include "stages/detect/ArucoTagDetector.hpp"
#include "stages/estimate/OpenCvSingleTagEstimator.hpp"
#include "stages/publish/NetworkTablesPublisher.hpp"
#include "support/TagScene.hpp"

#include <gtest/gtest.h>

#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace mosaic;

TEST(PipelineTest, PosesFromAVideoReachTheServer) {
    const std::string path = testing::TempDir() + "pipeline_test.avi";
    {
        cv::VideoWriter writer(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30, {1280, 720});
        if (!writer.isOpened()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
        const cv::Mat picture = test::render({{.right = 0.3, .forward = 2, .yaw = 0.5}}).image;
        for (int i = 0; i < 10; ++i) writer.write(picture);
    }

    constexpr int kPort = 58102;
    auto server = nt::NetworkTableInstance::Create();
    server.StartServer("", "127.0.0.1", 0, kPort);
    std::vector<std::uint8_t> bytes;  // read while the client is connected: its topics disappear with it
    auto values = server.GetRawTopic("/Mosaic/poses").Subscribe("struct:TagPose[]", {});
    {
        capture::CameraCapture camera({.device = path, .width = 1280, .height = 720, .fps = 30, .max_readers = 1,
                                       .playback = true});
        channel::BroadcastChannel<Detections<TagDetection>> tags(1, Detections<TagDetection>::make_slot);
        channel::BroadcastChannel<Detections<TagPose>> poses(1, Detections<TagPose>::make_slot);
        detect::ArucoTagDetector detector;
        estimate::OpenCvSingleTagEstimator estimator(test::camera(), {});
        publish::NetworkTablesPublisher publisher({.server = "127.0.0.1", .port = kPort});

        pipeline::Worker worker({.name = "all"},
                                pipeline::make_executor(std::bind_front(&detect::ArucoTagDetector::detect, &detector),
                                                        tags, camera.make_reader()),
                                pipeline::make_executor(
                                    std::bind_front(&estimate::OpenCvSingleTagEstimator::estimate, &estimator), poses,
                                    tags.make_reader()),
                                pipeline::make_sink(publisher.topic<TagPose>("poses"), poses.make_reader()));
        worker.start();
        camera.start();
        for (int i = 0; i < 1000 && bytes.empty(); ++i) {
            std::this_thread::sleep_for(10ms);
            bytes = values.Get();
        }
        camera.stop();
    }
    ASSERT_EQ(bytes.size(), publish::StructCodec<TagPose>::kSize);
    double xyz[3];
    std::memcpy(xyz, bytes.data() + sizeof(std::int32_t), sizeof(xyz));
    EXPECT_NEAR(xyz[0], 2, 0.05);
    EXPECT_NEAR(xyz[1], -0.3, 0.02);
    EXPECT_NEAR(xyz[2], 0, 0.02);
    nt::NetworkTableInstance::Destroy(server);
}
