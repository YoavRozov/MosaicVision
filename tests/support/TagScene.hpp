#pragma once

#include "config/CameraSetup.hpp"
#include "config/FieldLayout.hpp"
#include "stages/estimate/TagGeometry.hpp"
#include "types/Detections.hpp"
#include "types/Frame.hpp"
#include "types/RobotPose.hpp"
#include "types/Transform.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numbers>
#include <vector>

// Synthetic camera pictures of printed tags at exactly known poses.

namespace mosaic::test {

    inline constexpr double kTagSize = 0.1651;

    inline config::CameraIntrinsics camera() { return {.fx = 900, .fy = 900, .cx = 639.5, .cy = 359.5}; }

    // Official tag36h11 artwork (from AprilRobotics/apriltag-imgs), as it hangs on the wall. # = black.
    inline cv::Mat official_tag_7() {
        const std::array<const char*, 10> rows{
            "..........", ".########.", ".####.###.", ".####..##.", ".##.#.###.",
            ".#.#...##.", ".####...#.", ".##.#.###.", ".########.", "..........",
        };
        cv::Mat art(10, 10, CV_8UC1);
        for (int y = 0; y < 10; ++y)
            for (int x = 0; x < 10; ++x) art.at<uchar>(y, x) = rows[y][x] == '#' ? 20 : 230;
        return art;
    }

    // Where a tag is, in words. (0, 0, 2, 0, 0) is 2 m straight ahead, upright and facing the camera.
    struct Placement {
        double right = 0, down = 0, forward = 2;  // metres
        double yaw = 0;    // radians, counter-clockwise seen from above
        double pitch = 0;  // radians, top edge towards the camera
    };

    // In OpenCV axes, from the frame of TagGeometry.hpp. On an upright tag that frame's +X points to the viewer's
    // left and +Y down (its corner 0 is the bottom-right one), so facing the camera is a turn around Y.
    inline Transform true_pose(const Placement& p) {
        const cv::Matx33d facing(-1, 0, 0, 0, 1, 0, 0, 0, -1);
        const double cy = std::cos(-p.yaw), sy = std::sin(-p.yaw), cx = std::cos(p.pitch), sx = std::sin(p.pitch);
        const cv::Matx33d yaw(cy, 0, sy, 0, 1, 0, -sy, 0, cy);
        const cv::Matx33d pitch(1, 0, 0, 0, cx, -sx, 0, sx, cx);
        return {yaw * pitch * facing, {p.right, p.down, p.forward}};
    }

    inline TagDetection exact_detection(int id, const Transform& pose, const config::CameraIntrinsics& camera) {
        cv::Vec3d rvec;
        cv::Rodrigues(pose.rotation, rvec);
        std::vector<cv::Point2d> pixels;
        cv::projectPoints(estimate::tag_corners(kTagSize), rvec, pose.translation, camera.matrix(),
                          camera.distortion, pixels);
        TagDetection tag{.id = id};
        for (int i = 0; i < 4; ++i) {
            tag.corners[2 * i] = pixels[i].x;
            tag.corners[2 * i + 1] = pixels[i].y;
        }
        return tag;
    }

    // A 1280x720 picture (no lens distortion) of tag 7 at every given pose, anti-aliased and slightly blurred.
    inline Frame render(const std::vector<Placement>& tags) {
        constexpr int kScale = 4;
        cv::Mat big(720 * kScale, 1280 * kScale, CV_8UC1, cv::Scalar(120));
        const cv::Mat art = official_tag_7();
        for (const Placement& placement : tags) {
            const auto c = exact_detection(7, true_pose(placement), camera()).corners;
            // The black square covers artwork cells 1 to 8, whose outer edges are at 0.5 and 8.5. TagDetection
            // corners start at the bottom right.
            const std::array<cv::Point2f, 4> from{{{8.5f, 8.5f}, {0.5f, 8.5f}, {0.5f, 0.5f}, {8.5f, 0.5f}}};
            std::array<cv::Point2f, 4> to;
            for (int i = 0; i < 4; ++i)
                to[i] = {static_cast<float>((c[2 * i] + 0.5) * kScale - 0.5),
                         static_cast<float>((c[2 * i + 1] + 0.5) * kScale - 0.5)};
            cv::warpPerspective(art, big, cv::getPerspectiveTransform(from, to), big.size(), cv::INTER_NEAREST,
                                cv::BORDER_TRANSPARENT);
        }
        cv::Mat gray;
        cv::resize(big, gray, {1280, 720}, 0, 0, cv::INTER_AREA);
        cv::GaussianBlur(gray, gray, {3, 3}, 0.6);
        Frame frame;
        cv::cvtColor(gray, frame.image, cv::COLOR_GRAY2BGR);
        frame.timestamp = std::chrono::steady_clock::now();
        frame.id = 42;
        return frame;
    }

    // Exactly what a camera on a robot sees of the field. Deliberately shares no geometry with the estimators: the
    // corners are written down in WPILib's tag frame (+X out of the face, +Y to the viewer's right, +Z up).
    inline Detections<TagDetection> look_at_field(const Transform& field_from_robot, const config::CameraSetup& camera,
                                                  const config::FieldLayout& field) {
        constexpr double h = kTagSize / 2;
        const std::array<cv::Vec3d, 4> corners{{{0, h, -h}, {0, -h, -h}, {0, -h, h}, {0, h, h}}};
        const Transform camera_from_field = (field_from_robot * camera.mount.robot_from_camera()).inverse();
        Detections<TagDetection> seen;
        for (const auto& [id, field_from_tag] : field.field_from_tag) {
            const Transform camera_from_tag = camera_from_field * field_from_tag;
            if (camera_from_tag.inverse().translation[0] < 0.3) continue;  // seen from behind, or almost from the side
            std::vector<cv::Point3d> points;
            for (const cv::Vec3d& corner : corners) {
                const cv::Vec3d p = camera_from_tag * corner;
                points.emplace_back(-p[1], -p[2], p[0]);
            }
            if (std::ranges::any_of(points, [](const cv::Point3d& p) { return p.z < 0.2; })) continue;
            std::vector<cv::Point2d> pixels;
            cv::projectPoints(points, cv::Vec3d(), cv::Vec3d(), camera.intrinsics.matrix(),
                              camera.intrinsics.distortion, pixels);
            TagDetection tag{.id = id};
            bool in_picture = true;
            for (int i = 0; i < 4; ++i) {
                tag.corners[2 * i] = pixels[i].x;
                tag.corners[2 * i + 1] = pixels[i].y;
                in_picture &= pixels[i].x > 0 && pixels[i].x < 1279 && pixels[i].y > 0 && pixels[i].y < 719;
            }
            if (in_picture) seen.items.push_back(tag);
        }
        return seen;
    }

    // Angle between two rotations given as quaternions, in radians.
    inline double angle_between(const RobotPose& a, const RobotPose& b) {
        // From the distance between the quaternions: acos(dot) would lose all precision for small angles.
        const auto distance = [&](double sign) {
            return std::hypot(std::hypot(a.qw - sign * b.qw, a.qx - sign * b.qx),
                              std::hypot(a.qy - sign * b.qy, a.qz - sign * b.qz));
        };
        return 4 * std::asin(std::min(std::min(distance(1), distance(-1)) / 2, 1.0));
    }

}  // namespace mosaic::test
