#include "stages/capture/CameraCapture.hpp"

#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <optional>
#include <set>
#include <string>

using namespace std::chrono_literals;
using namespace mosaic;

namespace {
    constexpr int kWidth = 1920;
    constexpr int kHeight = 1080;

    // Writes a short 1080p MJPEG file (solid-color frames) to stand in for a camera. Returns "" if this
    // OpenCV build can't encode MJPEG.
    std::string make_test_video(int frame_count) {
        // One file per test: ctest -j runs them as separate processes at the same time.
        const std::string path = testing::TempDir() + "camera_capture_test_" +
                                 testing::UnitTest::GetInstance()->current_test_info()->name() + ".avi";
        cv::VideoWriter writer(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, {kWidth, kHeight});
        if (!writer.isOpened()) return "";
        for (int i = 0; i < frame_count; ++i) {
            const int level = 40 + (i * 7) % 180;
            writer.write(cv::Mat(kHeight, kWidth, CV_8UC3, cv::Scalar(level, level, level)));
        }
        return path;
    }

    capture::CameraConfig file_config(const std::string& path, std::uint32_t readers = 1) {
        capture::CameraConfig cfg;
        cfg.device = path;
        cfg.api = cv::CAP_ANY;  // read from a file instead of V4L2
        cfg.max_readers = readers;
        return cfg;
    }
}  // namespace

TEST(CameraCaptureTest, StartThrowsWhenCameraCannotBeOpened) {
    capture::CameraConfig cfg;
    cfg.device = "/dev/definitely-not-a-camera";
    capture::CameraCapture subject(cfg);

    EXPECT_THROW(subject.start(), std::runtime_error);
}

TEST(CameraCaptureTest, StartThrowsWhenResolutionDiffersFromTheRequestedMode) {
    const auto path = make_test_video(3);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    auto cfg = file_config(path);
    cfg.width = 1280;
    cfg.height = 720;  // the file is 1080p, slots would not match
    capture::CameraCapture subject(cfg);

    EXPECT_THROW(subject.start(), std::runtime_error);
}

TEST(CameraCaptureTest, StartCannotBeCalledTwice) {
    const auto path = make_test_video(5);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    capture::CameraCapture subject(file_config(path));
    subject.start();

    EXPECT_THROW(subject.start(), std::logic_error);
}

TEST(CameraCaptureTest, StartAfterStopThrows) {
    const auto path = make_test_video(5);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    capture::CameraCapture subject(file_config(path));
    subject.start();
    subject.stop();

    EXPECT_THROW(subject.start(), std::logic_error);
}

TEST(CameraCaptureTest, PublishesDecoded1080pFramesWithIncreasingIds) {
    const auto path = make_test_video(10);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    capture::CameraCapture subject(file_config(path));
    auto reader = subject.make_reader();
    const auto before = std::chrono::steady_clock::now();
    subject.start();

    std::uint64_t last_id = 0;
    for (int i = 0; i < 20; ++i) {
        const capture::Frame* frame = reader.wait_for_read(5s);
        ASSERT_NE(frame, nullptr);

        EXPECT_EQ(frame->image.cols, kWidth);
        EXPECT_EQ(frame->image.rows, kHeight);
        EXPECT_EQ(frame->image.type(), CV_8UC3);
        EXPECT_GT(cv::mean(frame->image)[0], 20.0);  // decoded video content, not the zero-filled slot
        EXPECT_GT(frame->id, last_id);               // latest-value channel: may skip ids, never repeats
        EXPECT_GE(frame->timestamp, before);
        last_id = frame->id;
    }
}

TEST(CameraCaptureTest, DecodesIntoPreallocatedSlotsWithoutReallocating) {
    const auto path = make_test_video(10);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    constexpr std::uint32_t kReaders = 2;
    capture::CameraCapture subject(file_config(path, kReaders));
    auto a = subject.make_reader();
    auto b = subject.make_reader();
    subject.start();

    std::set<const void*> buffers;
    for (int i = 0; i < 40; ++i) {
        auto* reader = (i % 2) ? &a : &b;
        const capture::Frame* frame = reader->wait_for_read(5s);
        ASSERT_NE(frame, nullptr);
        buffers.insert(frame->image.data);
    }
    // The ring has max_readers + 2 slots, so a capture loop that never allocates only ever shows that many.
    EXPECT_LE(buffers.size(), kReaders + 2u);
}

TEST(CameraCaptureTest, StopClosesChannelAndWakesReaders) {
    const auto path = make_test_video(10);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    capture::CameraCapture subject(file_config(path));
    auto reader = subject.make_reader();
    subject.start();
    ASSERT_NE(reader.wait_for_read(5s), nullptr);

    subject.stop();
    subject.stop();  // idempotent

    // Drain: at most one unseen final frame, then nothing more, and the channel reports closed.
    const capture::Frame* frame = reader.wait_for_read(1s);
    if (frame) frame = reader.wait_for_read(1s);
    EXPECT_EQ(frame, nullptr);
    EXPECT_TRUE(reader.is_closed());
}

TEST(CameraCaptureTest, BlockedReaderWakesWhenCaptureStops) {
    const auto path = make_test_video(10);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    capture::CameraCapture subject(file_config(path));
    auto reader = subject.make_reader();
    subject.start();
    subject.stop();

    // Whatever was published before stop() may still be delivered once; wait_and_read must then return nullptr
    // instead of blocking forever.
    while (reader.wait_and_read() != nullptr) {
    }
    EXPECT_TRUE(reader.is_closed());
}

TEST(CameraCaptureTest, KeepsPublishingAfterTheSourceEndsByReconnecting) {
    const auto path = make_test_video(3);  // ends almost immediately, forcing the reconnect path
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    capture::CameraCapture subject(file_config(path));
    auto reader = subject.make_reader();
    subject.start();

    std::uint64_t max_id = 0;
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (max_id < 12 && std::chrono::steady_clock::now() < deadline) {
        if (const capture::Frame* frame = reader.wait_for_read(2s)) max_id = frame->id;
    }
    EXPECT_GE(max_id, 12u);  // more frames than the 3 in the file => the file was reopened
}

TEST(CameraCaptureTest, DestructorStopsTheThreadAndClosesTheChannel) {
    const auto path = make_test_video(10);
    if (path.empty()) GTEST_SKIP() << "no MJPEG encoder in this OpenCV build";
    std::optional<channel::Reader<capture::Frame>> reader;
    {
        capture::CameraCapture subject(file_config(path));
        reader.emplace(subject.make_reader());
        subject.start();
        ASSERT_NE(reader->wait_for_read(5s), nullptr);
    }  // destructor

    EXPECT_TRUE(reader->is_closed());
}