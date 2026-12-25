#pragma once

#include <opencv2/core/mat.hpp>

#include <chrono>
#include <cstdint>

namespace mosaic {

    struct Frame {
        cv::Mat image;                                    // BGR, CV_8UC3 - owned by the channel slot
        std::chrono::steady_clock::time_point timestamp;  // taken right after the camera handed the frame over
        std::uint64_t id = 0;                             // 1, 2, 3, ... counts frames captured by this camera
    };

}  // namespace mosaic
