#pragma once

#include <opencv2/core.hpp>

#include <cmath>
#include <numbers>

namespace mosaic {

    // A rigid transform. Variables are named a_from_b: it turns coordinates in frame b into coordinates in frame a,
    // which is also "the pose of b in a". Chains read naturally: a_from_c = a_from_b * b_from_c.
    struct Transform {
        cv::Matx33d rotation = cv::Matx33d::eye();
        cv::Vec3d translation{};

        cv::Vec3d operator*(const cv::Vec3d& point) const { return rotation * point + translation; }
        Transform operator*(const Transform& other) const {
            return {rotation * other.rotation, rotation * other.translation + translation};
        }
        Transform inverse() const { return {rotation.t(), -(rotation.t() * translation)}; }
    };

    // Of a unit quaternion.
    inline cv::Matx33d rotation_from_quaternion(double w, double x, double y, double z) {
        return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
    }

    // The same angles as WPILib's Rotation3d(roll, pitch, yaw), but in degrees: around X, then Y, then Z.
    inline cv::Matx33d rotation_from_degrees(double roll, double pitch, double yaw) {
        constexpr double kDegree = std::numbers::pi / 180;
        const double cr = std::cos(roll * kDegree), sr = std::sin(roll * kDegree);
        const double cp = std::cos(pitch * kDegree), sp = std::sin(pitch * kDegree);
        const double cy = std::cos(yaw * kDegree), sy = std::sin(yaw * kDegree);
        return cv::Matx33d(cy, -sy, 0, sy, cy, 0, 0, 0, 1) * cv::Matx33d(cp, 0, sp, 0, 1, 0, -sp, 0, cp) *
               cv::Matx33d(1, 0, 0, 0, cr, -sr, 0, sr, cr);
    }

}  // namespace mosaic
