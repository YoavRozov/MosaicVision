#include "config/CameraSetup.hpp"
#include "config/FieldLayout.hpp"
#include "config/RuntimeConfig.hpp"
#include "infrastructure/BroadcastChannel.hpp"
#include "infrastructure/Executor.hpp"
#include "infrastructure/ShutdownSignal.hpp"
#include "infrastructure/Worker.hpp"
#include "network/HeadingReceiver.hpp"
#include "network/NetworkTablesClient.hpp"
#include "stages/capture/CameraCapture.hpp"
#include "stages/detect/ArucoTagDetector.hpp"
#include "stages/detect/NapaTagDetector.hpp"
#include "stages/estimate/NapaGyroRobotPoseEstimator.hpp"
#include "stages/estimate/NapaRobotPoseEstimator.hpp"
#include "stages/estimate/OpenCvGyroRobotPoseEstimator.hpp"
#include "stages/estimate/OpenCvRobotPoseEstimator.hpp"
#include "stages/publish/ConsolePublisher.hpp"
#include "stages/publish/NetworkTablesPublisher.hpp"
#include "types/Detections.hpp"
#include "types/RobotPose.hpp"

#include <exception>
#include <functional>
#include <iostream>
#include <string>

using namespace mosaic;

namespace {
    void run(const std::string& runtime_config_path) {
        const ShutdownSignal shutdown;  // before any thread exists
        const config::RuntimeConfig runtime(runtime_config_path);
        const auto field_layout = config::FieldLayout::load(runtime);

        // Network
        const network::NetworkTablesClient network_client(runtime.get_section<network::NetworkTablesConfig>("network"));
        network::HeadingReceiver heading_receiver(network_client, runtime.get_section<network::HeadingConfig>("heading"));

        // Cameras
        capture::CameraCapture front_camera({.device = "/dev/video0", .width = 1280, .height = 720, .fps = 30, .cpu = 0, .max_readers = 2, .playback = false, .require_at_start = false});
        const auto front_setup = runtime.get<config::CameraSetup>("cameras", "front");

        // Channels
        channel::BroadcastChannel<Detections<TagDetection>> tags_napa_channel(2, Detections<TagDetection>::make_slot);
        channel::BroadcastChannel<Detections<TagDetection>> tags_aruco_channel(2, Detections<TagDetection>::make_slot);
        channel::BroadcastChannel<Detections<RobotPose>> poses_napa_channel(2, Detections<RobotPose>::make_slot);
        channel::BroadcastChannel<Detections<RobotPose>> poses_opencv_channel(1, Detections<RobotPose>::make_slot);
        channel::BroadcastChannel<Detections<RobotPose>> poses_napa_gyro_channel(1, Detections<RobotPose>::make_slot);
        channel::BroadcastChannel<Detections<RobotPose>> poses_opencv_gyro_channel(1, Detections<RobotPose>::make_slot);

        // Detectors
        detect::NapaTagDetector tags_napa_detector(runtime.get<detect::NapaTagDetectorConfig>("detectors", "tags_napa"));
        detect::ArucoTagDetector tags_aruco_detector(runtime.get<detect::ArucoTagDetectorConfig>("detectors", "tags_aruco"));

        // Estimators
        estimate::NapaRobotPoseEstimator poses_napa_estimator(front_setup, field_layout, runtime.get<estimate::RobotPoseEstimatorConfig>("estimators", "poses_napa"));
        estimate::OpenCvRobotPoseEstimator poses_opencv_estimator(front_setup, field_layout, runtime.get<estimate::RobotPoseEstimatorConfig>("estimators", "poses_opencv"));
        estimate::NapaGyroRobotPoseEstimator poses_napa_gyro_estimator(front_setup, field_layout, runtime.get<estimate::GyroRobotPoseEstimatorConfig>("estimators", "poses_napa_gyro"), std::bind_front(&network::HeadingReceiver::at, &heading_receiver));
        estimate::OpenCvGyroRobotPoseEstimator poses_opencv_gyro_estimator(front_setup, field_layout, runtime.get<estimate::GyroRobotPoseEstimatorConfig>("estimators", "poses_opencv_gyro"), std::bind_front(&network::HeadingReceiver::at, &heading_receiver));

        // Publishers
        publish::NetworkTablesPublisher network_publisher(network_client, runtime.get<publish::NetworkTablesPublisherConfig>("publishers", "network"));
        publish::ConsolePublisher console_publisher(runtime.get<publish::ConsolePublisherConfig>("publishers", "console"));

        // Threads
        pipeline::Worker detector0_worker(
            {.name = "detector0", .cpu = 1},
            pipeline::make_executor(std::bind_front(&detect::NapaTagDetector::detect, &tags_napa_detector), tags_napa_channel, front_camera.make_reader()));
        pipeline::Worker detector1_worker(
            {.name = "detector1", .cpu = 2},
            pipeline::make_executor(std::bind_front(&detect::ArucoTagDetector::detect, &tags_aruco_detector), tags_aruco_channel, front_camera.make_reader()));
        pipeline::Worker estimator0_worker(
            {.name = "estimator0", .cpu = 3},
            pipeline::make_executor(std::bind_front(&estimate::NapaRobotPoseEstimator::estimate, &poses_napa_estimator), poses_napa_channel, tags_napa_channel.make_reader()),
            pipeline::make_executor(std::bind_front(&estimate::OpenCvRobotPoseEstimator::estimate, &poses_opencv_estimator), poses_opencv_channel, tags_aruco_channel.make_reader()),
            pipeline::make_executor(std::bind_front(&estimate::NapaGyroRobotPoseEstimator::estimate, &poses_napa_gyro_estimator), poses_napa_gyro_channel, tags_napa_channel.make_reader()),
            pipeline::make_executor(std::bind_front(&estimate::OpenCvGyroRobotPoseEstimator::estimate, &poses_opencv_gyro_estimator), poses_opencv_gyro_channel, tags_aruco_channel.make_reader()));
        pipeline::Worker publisher0_worker(
            {.name = "publisher0", .cpu = 0},
            pipeline::make_sink(network_publisher.topic<RobotPose>("poses_napa"), poses_napa_channel.make_reader()),
            pipeline::make_sink(network_publisher.topic<RobotPose>("poses_opencv"), poses_opencv_channel.make_reader()),
            pipeline::make_sink(network_publisher.topic<RobotPose>("poses_napa_gyro"), poses_napa_gyro_channel.make_reader()),
            pipeline::make_sink(network_publisher.topic<RobotPose>("poses_opencv_gyro"), poses_opencv_gyro_channel.make_reader()),
            pipeline::make_sink(console_publisher.topic<RobotPose>("poses_napa"), poses_napa_channel.make_reader()));

        // Consumers first, so nothing is missed
        publisher0_worker.start();
        estimator0_worker.start();
        detector1_worker.start();
        detector0_worker.start();
        front_camera.start();

        std::cout << "MosaicVision is running, press Ctrl+C to stop" << std::endl;
        shutdown.wait();
        std::cout << "Stopping" << std::endl;
        front_camera.stop();
    }  // the workers stop here, last stage first
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <runtime.yaml>\n";
        return 2;
    }
    try {
        run(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "MosaicVision: " << e.what() << "\n";
        return 1;
    }
}
