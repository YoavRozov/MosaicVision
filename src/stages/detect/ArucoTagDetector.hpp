#pragma once

#include "config/RuntimeConfig.hpp"
#include "types/Detections.hpp"
#include "types/Frame.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace mosaic::detect {

    struct ArucoTagDetectorConfig {
        // "none", "subpix", "contour" or "apriltag" (accurate, but many times slower)
        std::string corner_refinement = "subpix";
        bool use_aruco3 = false;      // faster search on a shrunken image, can miss small tags
        int max_corrected_bits = 3;   // of 36. The family's codes differ by 11 bits, so up to 5 is unambiguous
    };

    inline void read_config(const config::Section& s, ArucoTagDetectorConfig& c) {
        s.optional("corner_refinement", c.corner_refinement);
        s.optional("use_aruco3", c.use_aruco3);
        s.optional("max_corrected_bits", c.max_corrected_bits);
        const auto& r = c.corner_refinement;
        s.check(r == "none" || r == "subpix" || r == "contour" || r == "apriltag",
                "corner_refinement must be none, subpix, contour or apriltag");
        s.check(c.max_corrected_bits >= 0 && c.max_corrected_bits <= 5, "max_corrected_bits must be 0 to 5");
    }

    // AprilTag 36h11 detector built on OpenCV's ArUco module. Not thread-safe: use one per executor.
    class ArucoTagDetector {
    public:
        explicit ArucoTagDetector(const ArucoTagDetectorConfig& config = {}) : detector_(make_detector(config)) {}

        void detect(const Frame& frame, Detections<TagDetection>& out) {
            out.restart_from(frame);
            cv::cvtColor(frame.image, gray_, cv::COLOR_BGR2GRAY);
            detector_.detectMarkers(gray_, corners_, ids_);
            for (std::size_t i = 0; i < ids_.size(); ++i) {
                TagDetection tag{.id = ids_[i]};
                for (std::size_t c = 0; c < 4; ++c) {
                    tag.corners[2 * c] = corners_[i][c].x;
                    tag.corners[2 * c + 1] = corners_[i][c].y;
                }
                out.items.push_back(tag);
            }
        }

    private:
        static cv::aruco::ArucoDetector make_detector(const ArucoTagDetectorConfig& config) {
            auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
            dictionary.maxCorrectionBits = config.max_corrected_bits;
            cv::aruco::DetectorParameters p;
            p.errorCorrectionRate = 1.0;  // a factor on maxCorrectionBits, which is already what we want
            p.useAruco3Detection = config.use_aruco3;
            if (config.corner_refinement == "subpix") p.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
            else if (config.corner_refinement == "contour") p.cornerRefinementMethod = cv::aruco::CORNER_REFINE_CONTOUR;
            else if (config.corner_refinement == "apriltag") p.cornerRefinementMethod = cv::aruco::CORNER_REFINE_APRILTAG;
            else p.cornerRefinementMethod = cv::aruco::CORNER_REFINE_NONE;
            return cv::aruco::ArucoDetector(dictionary, p);
        }

        cv::aruco::ArucoDetector detector_;
        // Kept between frames so their memory is reused.
        cv::Mat gray_;
        std::vector<std::vector<cv::Point2f>> corners_;
        std::vector<int> ids_;
    };

}  // namespace mosaic::detect
