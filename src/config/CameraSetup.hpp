#pragma once

#include "config/CameraIntrinsics.hpp"
#include "config/RuntimeConfig.hpp"
#include "types/Transform.hpp"

namespace mosaic::config {

    // Where a camera sits on the robot, in WPILib axes: metres from the robot's centre at floor level (+x forward,
    // +y left, +z up) and degrees. Positive yaw turns the camera left; positive pitch tilts it DOWN, so a camera
    // that looks up by 20 degrees has pitch -20.
    struct CameraMount {
        double x = 0, y = 0, z = 0;
        double roll = 0, pitch = 0, yaw = 0;

        Transform robot_from_camera() const { return {rotation_from_degrees(roll, pitch, yaw), {x, y, z}}; }
    };

    // All six are required: a forgotten one would quietly shift every pose.
    inline void read_config(const Section& s, CameraMount& c) {
        s.required("x", c.x);
        s.required("y", c.y);
        s.required("z", c.z);
        s.required("roll", c.roll);
        s.required("pitch", c.pitch);
        s.required("yaw", c.yaw);
    }

    // Everything the estimators need to know about one camera.
    struct CameraSetup {
        CameraIntrinsics intrinsics;
        CameraMount mount;
    };

    inline void read_config(const Section& s, CameraSetup& c) {
        read_config(s, c.intrinsics);
        s.required_section("mount", c.mount);
    }

}  // namespace mosaic::config
