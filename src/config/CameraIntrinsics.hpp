#pragma once

#include "config/RuntimeConfig.hpp"

#include <opencv2/core.hpp>

#include <vector>

namespace mosaic::config {

    // A camera's calibration, in OpenCV's model and in pixels at the resolution the camera runs at.
    struct CameraIntrinsics {
        double fx = 0, fy = 0, cx = 0, cy = 0;
        std::vector<double> distortion{};  // k1, k2, p1, p2[, k3[, k4, k5, k6[, ...]]]; empty = none

        cv::Matx33d matrix() const { return {fx, 0, cx, 0, fy, cy, 0, 0, 1}; }
    };

    inline void read_config(const Section& s, CameraIntrinsics& c) {
        s.required("fx", c.fx);
        s.required("fy", c.fy);
        s.required("cx", c.cx);
        s.required("cy", c.cy);
        s.optional("distortion", c.distortion);
        s.check(c.fx > 0 && c.fy > 0, "fx and fy must be positive");
        const auto n = c.distortion.size();
        s.check(n == 0 || n == 4 || n == 5 || n == 8 || n == 12 || n == 14,
                "distortion must have 0, 4, 5, 8, 12 or 14 values");
    }

}  // namespace mosaic::config
