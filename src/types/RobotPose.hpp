#pragma once

#include <cstdint>
#include <string_view>

namespace mosaic {

    // Where the robot is on the field, from one picture of one camera. Same convention as WPILib's Pose3d with the
    // origin always at the blue alliance's corner, so it can go straight into addVisionMeasurement():
    //   field frame: +X away from the blue alliance wall, +Y left (seen from blue), +Z up
    //   robot frame: +X forward, +Y left, +Z up, origin on the floor below the robot's centre
    //
    // Flat and made of built-in types only, so every publisher can send it (see publish/StructCodec.hpp).
    struct RobotPose {
        static constexpr std::string_view kTypeName = "RobotPose";

        std::int32_t tag_count = 0;             // how many tags the pose was computed from
        double x = 0, y = 0, z = 0;             // metres
        double qw = 1, qx = 0, qy = 0, qz = 0;  // rotation, unit quaternion
        double reprojection_error_px = 0;       // RMS distance between measured and predicted corners
        // A single tag always has two candidate poses, and so do several tags on one wall. This is best error / other
        // error: 0 = certain, near 1 = both fit equally well and the pose may be the wrong one. A common rule is to
        // reject single-tag poses above 0.2.
        double ambiguity = 0;
        // Expected error (1 sigma) along/around the field's axes, in metres and radians. std_rz is the heading's.
        double std_x = 0, std_y = 0, std_z = 0;
        double std_rx = 0, std_ry = 0, std_rz = 0;
    };

}  // namespace mosaic
