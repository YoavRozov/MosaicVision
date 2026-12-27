#pragma once

#include "infrastructure/BroadcastChannel.hpp"
#include "infrastructure/ThreadUtils.hpp"
#include "types/Frame.hpp"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

// Capture stage: one camera -> one thread -> one BroadcastChannel<Frame>.
//
//   capture::CameraCapture cam({.device = "/dev/video0", .cpu = 0, .max_readers = 2});
//   auto detector_reader = cam.make_reader();        // before or after start(), up to max_readers
//   cam.start();                                     // throws if the camera can't deliver the requested mode
//   ...
//   while (const capture::Frame* f = detector_reader.wait_and_read()) { detect(f->image); }
//
// The class owns its channel (every stage creates its own channel for its outputs). The channel's slots are
// preallocated 1080p BGR frames, and the camera is decoded straight into the slot the writer is holding:
// no allocation and no frame copy in the capture loop (verified at runtime, see check below).
//
// Lifecycle: one-shot. start() once; stop() (or the destructor) joins the thread and CLOSES the channel, which
// wakes blocked readers (they get nullptr). A stopped CameraCapture cannot be restarted.
//
// Memory: (max_readers + 2) * width * height * 3 bytes, allocated and touched in the constructor
// (1920x1080, 2 readers -> 4 slots ~ 25 MB).

namespace mosaic::capture {

    using mosaic::Frame;

    struct CameraConfig {
        // Prefer a stable path such as /dev/v4l/by-id/usb-... : /dev/videoN numbers change between boots/ports.
        std::string device = "/dev/video0";
        int width = 1920;
        int height = 1080;
        int fps = 30;
        int cpu = -1;                   // pin the capture thread to this CPU, -1 = don't pin
        std::uint32_t max_readers = 2;  // how many stages will read this camera
        int driver_buffers = 1;         // V4L2 queue depth (best effort - fewer = lower latency)
        int api = cv::CAP_V4L2;         // cv::VideoCapture backend (CAP_ANY lets tests use a video file)
        bool playback = false;          // device is a video file: play it at `fps`, starting over at the end
        bool require_at_start = true;   // false: if the camera is missing at start(), keep trying instead of throwing
        bool require_mjpg = false;      // true: refuse cameras that won't switch to MJPG (raw 1080p is slow on USB 2)
    };

    class CameraCapture {
    public:
        explicit CameraCapture(CameraConfig config)
            : cfg_(std::move(config)),
              channel_(cfg_.max_readers, [w = cfg_.width, h = cfg_.height] {
                  return Frame{cv::Mat::zeros(h, w, CV_8UC3), {}, 0};  // zeros() touches every page up front
              }) {}

        ~CameraCapture() { stop(); }

        CameraCapture(const CameraCapture&) = delete;
        CameraCapture& operator=(const CameraCapture&) = delete;
        CameraCapture(CameraCapture&&) = delete;
        CameraCapture& operator=(CameraCapture&&) = delete;

        [[nodiscard]] channel::Reader<Frame> make_reader() { return channel_.make_reader(); }

        // Opens the camera (throws std::runtime_error if it can't deliver the requested mode) and starts
        // the capture thread. Later disconnects are handled inside the thread by reconnecting.
        void start() {
            if (started_) throw std::logic_error("CameraCapture: start() can only be called once");
            if (!open_camera()) {
                if (cfg_.require_at_start) throw std::runtime_error("CameraCapture: cannot open " + describe());
                std::cerr << "[capture] cannot open " << describe() << " yet, will keep trying\n";
            }
            started_ = true;
            thread_ = std::jthread([this](std::stop_token st) { run(st); });
        }

        // Stops the thread (waits for at most the grab in progress) and closes the channel. Idempotent.
        void stop() {
            if (thread_.joinable()) {
                thread_.request_stop();
                thread_.join();
            }
            channel_.close();
        }

    private:
        // 30 failed grabs in a row (~ a second of nothing) -> treat the camera as unplugged and reconnect.
        static constexpr int kMaxConsecutiveFailures = 30;

        std::string describe() const {
            return cfg_.device + " (" + std::to_string(cfg_.width) + "x" + std::to_string(cfg_.height) + "@" +
                   std::to_string(cfg_.fps) + ")";
        }

        bool open_camera() {
            cap_.release();
            if (!cap_.open(cfg_.device, cfg_.playback ? static_cast<int>(cv::CAP_ANY) : cfg_.api)) return false;

            // Order matters for V4L2: pixel format first, then size, then frame rate.
            cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            cap_.set(cv::CAP_PROP_FRAME_WIDTH, cfg_.width);
            cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cfg_.height);
            cap_.set(cv::CAP_PROP_FPS, cfg_.fps);
            cap_.set(cv::CAP_PROP_BUFFERSIZE, cfg_.driver_buffers);

            // The slots are preallocated for exactly width x height, so refuse anything else.
            const int w = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
            const int h = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
            if (w != cfg_.width || h != cfg_.height) {
                std::cerr << "[capture] " << cfg_.device << " gave " << w << "x" << h << ", wanted " << cfg_.width
                          << "x" << cfg_.height << "\n";
                cap_.release();
                return false;
            }

            const int fourcc = static_cast<int>(cap_.get(cv::CAP_PROP_FOURCC));
            const std::string fourcc_text{static_cast<char>(fourcc & 0xFF), static_cast<char>((fourcc >> 8) & 0xFF),
                                          static_cast<char>((fourcc >> 16) & 0xFF),
                                          static_cast<char>((fourcc >> 24) & 0xFF)};
            if (fourcc_text != "MJPG") {  // judge by what the driver reports, set()'s return value is unreliable
                std::cerr << "[capture] " << cfg_.device << " is not delivering MJPG (got '" << fourcc_text
                          << "'): 1080p raw video is likely limited to a few fps on USB 2\n";
                if (cfg_.require_mjpg) {
                    cap_.release();
                    return false;
                }
            }
            return true;
        }

        static void sleep_unless_stopped(const std::stop_token& st, std::chrono::milliseconds total) {
            using namespace std::chrono_literals;
            for (auto left = total; left > 0ms && !st.stop_requested(); left -= 50ms) std::this_thread::sleep_for(50ms);
        }

        void run(const std::stop_token& st) {
            using namespace std::chrono_literals;
            setup_current_thread("capture", cfg_.cpu);

            int failures = 0;
            auto next_playback_frame = std::chrono::steady_clock::now();
            bool warned_realloc = false;
            while (!st.stop_requested()) {
                if (!cap_.isOpened()) {  // first connection was made in start(); this is the reconnect path
                    if (!open_camera()) {
                        sleep_unless_stopped(st, 500ms);
                        continue;
                    }
                    failures = 0;
                }

                // grab() blocks until the camera delivers a frame, so the timestamp taken right after it is
                // the closest we get to the capture time. retrieve() then decodes into the slot.
                if (!cap_.grab()) {
                    if (cfg_.playback) {  // end of the file: reopen it
                        cap_.release();
                        continue;
                    }
                    if (++failures >= kMaxConsecutiveFailures) {
                        std::cerr << "[capture] lost " << cfg_.device << ", reconnecting\n";
                        cap_.release();
                    } else {
                        std::this_thread::sleep_for(5ms);
                    }
                    continue;
                }
                failures = 0;
                if (cfg_.playback) {
                    next_playback_frame = std::max(next_playback_frame + 1'000'000us / cfg_.fps,
                                                   std::chrono::steady_clock::now());
                    std::this_thread::sleep_until(next_playback_frame);
                }
                const auto timestamp = std::chrono::steady_clock::now();

                auto slot = channel_.begin_write();  // destroyed without commit() == nothing published
                const std::uint8_t* const buffer_before = slot->image.data;
                if (!cap_.retrieve(slot->image)) continue;

                if (slot->image.cols != cfg_.width || slot->image.rows != cfg_.height ||
                    slot->image.type() != CV_8UC3) {
                    std::cerr << "[capture] dropped a frame with unexpected size/type\n";
                    continue;
                }
                // If the backend swapped in its own buffer instead of decoding into ours, every frame costs an
                // allocation and the preallocated slots are pointless. Works, but worth knowing about.
                if (slot->image.data != buffer_before && !warned_realloc) {
                    warned_realloc = true;
                    std::cerr << "[capture] OpenCV replaced the slot's image buffer (allocating per frame)\n";
                }

                slot->timestamp = timestamp;
                slot->id = ++next_id_;
                if (!slot.commit()) break;  // channel closed
            }
        }

        CameraConfig cfg_;
        channel::BroadcastChannel<Frame> channel_;
        cv::VideoCapture cap_;
        std::uint64_t next_id_ = 0;
        bool started_ = false;  // one-shot guard (start() is called from the owning thread)
        std::jthread thread_;   // last member: destroyed (joined) first
    };

}  // namespace mosaic::capture