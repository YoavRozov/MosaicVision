#pragma once

#include <cstdint>
#include <string_view>

namespace mosaic {

    // Pose of a tag relative to the camera, in WPILib axes (the same as PhotonVision's cameraToTarget):
    //   camera frame: +X forward (out of the lens), +Y left, +Z up
    //   tag frame:    +X out of the tag's face, +Z up; +Y is to the right for someone looking at the tag
    //
    // Flat and made of built-in types only, so every publisher can send it (see publish/StructCodec.hpp).
    struct TagPose {
        static constexpr std::string_view kTypeName = "TagPose";

        std::int32_t tag_id = 0;
        double x = 0, y = 0, z = 0;             // metres
        double qw = 1, qx = 0, qy = 0, qz = 0;  // rotation, unit quaternion
        double reprojection_error_px = 0;       // RMS distance between measured and predicted corners
        // One tag always has two candidate poses. This is best error / other error: 0 = certain, near 1 = both
        // fit equally well and the rotation may be wrong. A common rule is to reject above 0.2.
        double ambiguity = 0;
        // Expected error (1 sigma) along/around the camera axes, in metres and radians.
        double std_x = 0, std_y = 0, std_z = 0;
        double std_rx = 0, std_ry = 0, std_rz = 0;
    };

}  // namespace mosaic
