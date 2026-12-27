#pragma once

#include "types/Frame.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace mosaic {

    // Everything one step found in one frame, with the frame's own timestamp and id carried along untouched.
    // `items` is empty when nothing was found: that is published too, so consumers know the frame was processed.
    template <typename T>
    struct Detections {
        std::vector<T> items{};
        std::chrono::steady_clock::time_point timestamp{};
        std::uint64_t frame_id = 0;

        // Channel slot factory: reserves memory up front, so normal frames never allocate.
        static Detections make_slot() {
            Detections d;
            d.items.reserve(32);
            return d;
        }

        // Call first when filling a reused slot: drops the old items (keeping their memory) and copies the
        // timestamp and id of the source (a Frame, or the Detections this result is computed from).
        template <typename Source>
        void restart_from(const Source& source) {
            items.clear();
            timestamp = source.timestamp;
            if constexpr (requires { source.frame_id; }) frame_id = source.frame_id;
            else frame_id = source.id;
        }
    };

    struct TagDetection {
        static constexpr std::string_view kTypeName = "TagDetection";

        std::int32_t id = 0;
        // x0, y0, x1, y1, ... in pixels, (0, 0) is the centre of the top-left pixel. OpenCV ArUco's corner
        // order, which NAPA shares. On a printed FRC tag that is, seen from the front and upright:
        // bottom-right, bottom-left, top-left, top-right (OpenCV's own tag drawings are upside down).
        std::array<double, 8> corners{};
    };

}  // namespace mosaic
