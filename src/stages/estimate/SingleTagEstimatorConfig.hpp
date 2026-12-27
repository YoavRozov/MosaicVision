#pragma once

#include "config/RuntimeConfig.hpp"

namespace mosaic::estimate {

    // Shared by all single-tag estimators, so that switching between them needs no config changes.
    struct SingleTagEstimatorConfig {
        double tag_size_m = 0.1651;            // side of the black square: 6.5 in for FRC
        double corner_noise_px = 1.0;          // assumed corner error, scales the reported std devs
        double max_reprojection_error_px = 5;  // tags that fit worse than this are dropped
    };

    inline void read_config(const config::Section& s, SingleTagEstimatorConfig& c) {
        s.optional("tag_size_m", c.tag_size_m);
        s.optional("corner_noise_px", c.corner_noise_px);
        s.optional("max_reprojection_error_px", c.max_reprojection_error_px);
        s.check(c.tag_size_m > 0, "tag_size_m must be positive");
        s.check(c.corner_noise_px > 0, "corner_noise_px must be positive");
        s.check(c.max_reprojection_error_px > 0, "max_reprojection_error_px must be positive");
    }

}  // namespace mosaic::estimate
