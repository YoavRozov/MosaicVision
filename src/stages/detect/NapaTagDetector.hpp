#pragma once

// Uses NAPA, Copyright (c) 2026 Zachary Wilson (https://github.com/zwatx/NAPA), licensed under GPL-3.0-only.
// A program that includes this file must be distributed under the GPL and must credit NAPA's author.

#include "config/RuntimeConfig.hpp"
#include "types/Detections.hpp"
#include "types/Frame.hpp"

#include <opencv2/imgproc.hpp>

#if !__has_include(<napa_core.h>)
#error "NapaTagDetector needs NAPA: configure CMake with -DMOSAIC_WITH_NAPA=ON"
#endif
#include <napa_core.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>

namespace mosaic::detect {

    // The defaults are those of NAPA's Python package. See NAPA's docs/detection.md for tuning advice.
    struct NapaTagDetectorConfig {
        int min_tag_px = 22;         // smallest tag side to look for, in pixels (8+). Smaller finds more, slower
        int max_corrected_bits = 3;  // 0 to 3
        int min_contrast = 20;       // grey levels between the tag's black and white, 1 to 255
        bool fit_tag_edges = false;  // tighter corners (so better poses) for more time per tag
        int threads = 1;             // NAPA's own threads for one frame. Leave at 1 if other stages fill the CPUs
    };

    inline void read_config(const config::Section& s, NapaTagDetectorConfig& c) {
        s.optional("min_tag_px", c.min_tag_px);
        s.optional("max_corrected_bits", c.max_corrected_bits);
        s.optional("min_contrast", c.min_contrast);
        s.optional("fit_tag_edges", c.fit_tag_edges);
        s.optional("threads", c.threads);
        s.check(c.min_tag_px >= 8 && c.min_tag_px <= NAPA_MAX_SIDE, "min_tag_px must be 8 to 30000");
        s.check(c.max_corrected_bits >= 0 && c.max_corrected_bits <= 3, "max_corrected_bits must be 0 to 3");
        s.check(c.min_contrast >= 1 && c.min_contrast <= 255, "min_contrast must be 1 to 255");
        s.check(c.threads >= 1 && c.threads <= NAPA_MAX_THREADS, "threads must be 1 to 16");
    }

    // AprilTag 36h11 detector built on NAPA. Not thread-safe: use one per executor.
    class NapaTagDetector {
    public:
        explicit NapaTagDetector(const NapaTagDetectorConfig& config = {})
            : detector_(napa_create()), options_(config.fit_tag_edges ? NAPA_OPTION_FIT_TAG_EDGES : 0u) {
            if (napa_params_size() != static_cast<int>(sizeof(napa_params)))
                throw std::runtime_error("NapaTagDetector: napa_core.h doesn't match the linked NAPA library");
            if (!detector_) throw std::runtime_error("NapaTagDetector: napa_create failed");
            if (napa_set_threads(detector_.get(), config.threads) != 0)
                throw std::runtime_error("NapaTagDetector: cannot use " + std::to_string(config.threads) + " threads");
            params_.min_tag_px = config.min_tag_px;
            params_.max_hamming = config.max_corrected_bits;
            params_.min_contrast = config.min_contrast;
            params_.min_border_cells = NAPA_DEFAULT_MIN_BORDER_CELLS;
            params_.sharpening_x100 = 25;
            params_.split_touching = 2;
        }

        void detect(const Frame& frame, Detections<TagDetection>& out) {
            out.restart_from(frame);
            cv::cvtColor(frame.image, gray_, cv::COLOR_BGR2GRAY);
            const int max_found = static_cast<int>(found_.size());
            const int stride = static_cast<int>(gray_.step);
            const int count = napa_detect_options(detector_.get(), gray_.data, gray_.cols, gray_.rows, stride, &params_,
                                                  found_.data(), max_found, 0, 0, options_);
            if (count < 0) throw std::runtime_error("NapaTagDetector: detection failed, status " + std::to_string(count));
            for (int i = 0; i < count; ++i) {
                TagDetection tag{.id = found_[i].id};
                std::copy_n(found_[i].corners, 8, tag.corners.begin());
                out.items.push_back(tag);
            }
        }

    private:
        struct Destroy {
            void operator()(napa_detector* d) const noexcept { napa_destroy(d); }
        };

        std::unique_ptr<napa_detector, Destroy> detector_;
        unsigned options_;
        napa_params params_{};
        cv::Mat gray_;  // kept between frames so its memory is reused
        std::array<napa_detection, 64> found_{};
    };

}  // namespace mosaic::detect
