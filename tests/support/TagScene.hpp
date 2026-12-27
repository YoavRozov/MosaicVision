#pragma once

#include "config/CameraIntrinsics.hpp"
#include "stages/estimate/TagGeometry.hpp"
#include "types/Detections.hpp"
#include "types/Frame.hpp"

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
    inline estimate::Pose true_pose(const Placement& p) {
        const cv::Matx33d facing(-1, 0, 0, 0, 1, 0, 0, 0, -1);
        const double cy = std::cos(-p.yaw), sy = std::sin(-p.yaw), cx = std::cos(p.pitch), sx = std::sin(p.pitch);
        const cv::Matx33d yaw(cy, 0, sy, 0, 1, 0, -sy, 0, cy);
        const cv::Matx33d pitch(1, 0, 0, 0, cx, -sx, 0, sx, cx);
        return {yaw * pitch * facing, {p.right, p.down, p.forward}};
    }

    inline TagDetection exact_detection(int id, const estimate::Pose& pose, const config::CameraIntrinsics& camera) {
        cv::Vec3d rvec;
        cv::Rodrigues(pose.rotation, rvec);
        std::vector<cv::Point2d> pixels;
        cv::projectPoints(estimate::object_points(kTagSize), rvec, pose.translation, camera.matrix(),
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

    // Angle between two rotations given as quaternions, in radians.
    inline double angle_between(const TagPose& a, const TagPose& b) {
        // From the distance between the quaternions: acos(dot) would lose all precision for small angles.
        const auto distance = [&](double sign) {
            return std::hypot(std::hypot(a.qw - sign * b.qw, a.qx - sign * b.qx),
                              std::hypot(a.qy - sign * b.qy, a.qz - sign * b.qz));
        };
        return 4 * std::asin(std::min(std::min(distance(1), distance(-1)) / 2, 1.0));
    }

}  // namespace mosaic::test
