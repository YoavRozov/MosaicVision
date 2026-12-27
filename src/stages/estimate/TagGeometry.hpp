#pragma once

#include "config/CameraIntrinsics.hpp"
#include "types/Detections.hpp"
#include "types/TagPose.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

// Math shared by the single-tag estimators. Everything here is in OpenCV's camera frame (+X right, +Y down,
// +Z forward) until to_tag_pose() converts to WPILib axes.

namespace mosaic::estimate {

    // A rigid transform from the tag's frame to the camera's.
    struct Pose {
        cv::Matx33d rotation = cv::Matx33d::eye();
        cv::Vec3d translation;
    };

    using ImagePoints = std::array<cv::Point2d, 4>;
    using ObjectPoints = std::array<cv::Point3d, 4>;

    inline ImagePoints image_points(const TagDetection& tag) {
        const auto& c = tag.corners;
        return {cv::Point2d{c[0], c[1]}, {c[2], c[3]}, {c[4], c[5]}, {c[6], c[7]}};
    }

    // The order SOLVEPNP_IPPE_SQUARE demands. It matches TagDetection::corners as they are.
    inline ObjectPoints object_points(double tag_size_m) {
        const double h = tag_size_m / 2;
        return {cv::Point3d{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
    }

    struct ReprojectionFit {
        double squared_error_px2 = 0;  // sum over the corners
        cv::Matx66d covariance;        // of [x, y, z, rx, ry, rz]; rotation about the camera's axes
        bool covariance_valid = false;

        double rms_px() const { return std::sqrt(squared_error_px2 / 4); }
    };

    // How well `pose` explains the measured corners, and the first-order uncertainty of the pose if each corner
    // coordinate has `corner_noise_px` of noise: sigma^2 * (J^T J)^-1.
    inline ReprojectionFit fit_reprojection(const Pose& pose, const ObjectPoints& object, const ImagePoints& image,
                                            const config::CameraIntrinsics& camera, double corner_noise_px) {
        std::array<cv::Vec3d, 4> rotated;
        std::array<cv::Point3d, 4> in_camera;
        for (int i = 0; i < 4; ++i) {
            rotated[i] = pose.rotation * cv::Vec3d(object[i].x, object[i].y, object[i].z);
            in_camera[i] = cv::Point3d(rotated[i] + pose.translation);
        }
        std::vector<cv::Point2d> projected;
        cv::Mat jacobian;  // 8 x (rvec, tvec, ...): with a zero pose, columns 3-5 are d(pixel)/d(camera point)
        cv::projectPoints(in_camera, cv::Vec3d(), cv::Vec3d(), camera.matrix(), camera.distortion, projected, jacobian);

        ReprojectionFit fit;
        cv::Matx<double, 8, 6> j;
        for (int row = 0; row < 8; ++row) {
            const double* d = jacobian.ptr<double>(row);
            const cv::Vec3d by_translation(d[3], d[4], d[5]);
            const cv::Vec3d by_rotation = rotated[row / 2].cross(by_translation);
            for (int k = 0; k < 3; ++k) {
                j(row, k) = by_translation[k];
                j(row, k + 3) = by_rotation[k];
            }
        }
        for (int i = 0; i < 4; ++i) {
            const cv::Point2d e = projected[i] - image[i];
            fit.squared_error_px2 += e.dot(e);
        }

        const cv::Matx66d information = j.t() * j;
        cv::Matx<double, 6, 1> values;  // descending
        cv::Matx66d vectors;            // one per row
        fit.covariance_valid = cv::checkRange(information) && cv::eigen(information, values, vectors) &&
                               values(5) > 1e-12 * values(0);
        if (fit.covariance_valid) {
            cv::Matx66d scale = cv::Matx66d::zeros();
            for (int i = 0; i < 6; ++i) scale(i, i) = corner_noise_px * corner_noise_px / values(i);
            fit.covariance = vectors.t() * scale * vectors;
        }
        return fit;
    }

    struct Candidate {
        Pose pose;
        ReprojectionFit fit;
    };

    // The translation that best explains `rays` (undistorted image points at depth 1) for a known rotation.
    // Linear least squares, the same as IPPE uses.
    inline cv::Vec3d translation_for(const cv::Matx33d& rotation, const ObjectPoints& object, const ImagePoints& rays) {
        cv::Matx33d a = cv::Matx33d::zeros();
        cv::Vec3d b;
        for (int i = 0; i < 4; ++i) {
            const cv::Vec3d p = rotation * cv::Vec3d(object[i].x, object[i].y, object[i].z);
            // (p + t) must be parallel to (u, v, 1):  t.x - u t.z = u p.z - p.x,  t.y - v t.z = v p.z - p.y
            for (const auto& [row, rhs] : {std::pair{cv::Vec3d(1, 0, -rays[i].x), rays[i].x * p[2] - p[0]},
                                           std::pair{cv::Vec3d(0, 1, -rays[i].y), rays[i].y * p[2] - p[1]}}) {
                a += row * row.t();
                b += row * rhs;
            }
        }
        return a.inv() * b;
    }

    // The two rotations a flat square can have for the same picture, in no particular order. NaN for degenerate
    // corners. This is IPPE: Collins & Bartoli, "Infinitesimal Plane-Based Pose Estimation", IJCV 2014.
    //
    // OpenCV has it as SOLVEPNP_IPPE_SQUARE, but (as of 4.10) that returns garbage or NaN when the rotation is exactly
    // 180 degrees or the tilt is around exactly one of the tag's axes, and an upright tag seen by a level camera is
    // just that. Camera noise usually hides it; simulated pictures don't.
    inline std::array<cv::Matx33d, 2> planar_rotations(const ObjectPoints& object, const ImagePoints& rays) {
        // The homography from the tag's plane to the rays, with h(2, 2) = 1.
        cv::Matx<double, 8, 8> a = cv::Matx<double, 8, 8>::zeros();
        cv::Matx<double, 8, 1> b;
        for (int i = 0; i < 4; ++i) {
            const double x = object[i].x, y = object[i].y, u = rays[i].x, v = rays[i].y;
            const std::array<double, 8> for_u{x, y, 1, 0, 0, 0, -u * x, -u * y}, for_v{0, 0, 0, x, y, 1, -v * x, -v * y};
            for (int k = 0; k < 8; ++k) {
                a(2 * i, k) = for_u[k];
                a(2 * i + 1, k) = for_v[k];
            }
            b(2 * i) = u;
            b(2 * i + 1) = v;
        }
        const cv::Matx<double, 8, 1> h = a.solve(b, cv::DECOMP_LU);

        // Where the tag's centre is seen, and how the picture stretches around it.
        const double p = h(2), q = h(5);
        const cv::Matx22d stretch(h(0) - h(6) * p, h(1) - h(7) * p, h(3) - h(6) * q, h(4) - h(7) * q);

        // The rotation that takes the optical axis to the ray through the tag's centre.
        const double n = std::sqrt(p * p + q * q + 1), k = 1 / (n * (n + 1));
        const cv::Matx33d to_ray(1 - p * p * k, -p * q * k, p / n, -p * q * k, 1 - q * q * k, q / n, -p / n, -q / n, 1 / n);

        // Seen along that ray, the stretch is the upper left part of the rotation, times an unknown scale: the
        // largest singular value, because the least foreshortened direction keeps its length.
        const cv::Matx22d seen(to_ray(0, 0) - p * to_ray(2, 0), to_ray(0, 1) - p * to_ray(2, 1),
                               to_ray(1, 0) - q * to_ray(2, 0), to_ray(1, 1) - q * to_ray(2, 1));
        cv::Matx22d r = seen.inv() * stretch;
        const double sum = r.dot(r), det = cv::determinant(r);
        r *= 1 / std::sqrt((sum + std::sqrt(std::max(sum * sum - 4 * det * det, 0.0))) / 2);

        // The columns of a rotation have length 1, which gives the third row up to its sign: the two solutions.
        const double c0 = std::sqrt(std::max(1 - r(0, 0) * r(0, 0) - r(1, 0) * r(1, 0), 0.0));
        double c1 = std::sqrt(std::max(1 - r(0, 1) * r(0, 1) - r(1, 1) * r(1, 1), 0.0));
        if (r(0, 0) * r(0, 1) + r(1, 0) * r(1, 1) > 0) c1 = -c1;  // the columns must be perpendicular
        std::array<cv::Matx33d, 2> rotations;
        for (const int sign : {1, -1}) {
            const cv::Vec3d x(r(0, 0), r(1, 0), sign * c0), y(r(0, 1), r(1, 1), sign * c1), z = x.cross(y);
            rotations[sign > 0 ? 0 : 1] =
                to_ray * cv::Matx33d(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]);
        }
        return rotations;
    }

    // The two poses a flat square can have for the same picture, best first. Poses that put any corner behind
    // the camera are dropped, so there may be fewer.
    inline std::vector<Candidate> planar_candidates(const ObjectPoints& object, const ImagePoints& image,
                                                    const config::CameraIntrinsics& camera, double corner_noise_px) {
        ImagePoints rays;
        cv::undistortPoints(image, rays, camera.matrix(), camera.distortion);
        std::vector<Candidate> candidates;
        for (const cv::Matx33d& rotation : planar_rotations(object, rays)) {
            Candidate c;
            c.pose = {rotation, translation_for(rotation, object, rays)};
            const bool in_front = std::ranges::all_of(object, [&](const cv::Point3d& p) {
                return (c.pose.rotation * cv::Vec3d(p.x, p.y, p.z) + c.pose.translation)[2] > 0;  // false for NaN
            });
            if (!in_front) continue;
            c.fit = fit_reprojection(c.pose, object, image, camera, corner_noise_px);
            if (std::isfinite(c.fit.squared_error_px2)) candidates.push_back(c);
        }
        std::ranges::sort(candidates, {}, [](const Candidate& c) { return c.fit.squared_error_px2; });
        return candidates;
    }

    // Best error / other error. 0 when there is no second pose to confuse this one with.
    inline double ambiguity(const std::vector<Candidate>& candidates) {
        if (candidates.size() < 2) return 0;
        const double other = candidates[1].fit.rms_px();
        return other > 0 ? candidates[0].fit.rms_px() / other : 1;
    }

    // Converts to WPILib axes on both sides (see TagPose). `covariance` as in ReprojectionFit.
    inline TagPose to_tag_pose(int tag_id, const Pose& pose, const cv::Matx66d& covariance, double rms_px,
                               double ambiguity) {
        static const cv::Matx33d wpilib_from_opencv(0, 0, 1, -1, 0, 0, 0, -1, 0);
        const cv::Matx33d r = wpilib_from_opencv * pose.rotation * wpilib_from_opencv.t();
        const cv::Vec3d t = wpilib_from_opencv * pose.translation;

        TagPose out{.tag_id = tag_id, .x = t[0], .y = t[1], .z = t[2]};
        out.reprojection_error_px = rms_px;
        out.ambiguity = ambiguity;

        // Quaternion: compute the largest component first, so we never divide by something near zero.
        const std::array<double, 4> squares{1 + r(0, 0) + r(1, 1) + r(2, 2), 1 + r(0, 0) - r(1, 1) - r(2, 2),
                                            1 - r(0, 0) + r(1, 1) - r(2, 2), 1 - r(0, 0) - r(1, 1) + r(2, 2)};
        const auto largest = std::ranges::max_element(squares) - squares.begin();
        const double big = std::sqrt(squares[largest]) / 2;
        const double f = 1 / (4 * big);
        std::array<double, 4> q{};
        switch (largest) {
            case 0: q = {big, (r(2, 1) - r(1, 2)) * f, (r(0, 2) - r(2, 0)) * f, (r(1, 0) - r(0, 1)) * f}; break;
            case 1: q = {(r(2, 1) - r(1, 2)) * f, big, (r(0, 1) + r(1, 0)) * f, (r(0, 2) + r(2, 0)) * f}; break;
            case 2: q = {(r(0, 2) - r(2, 0)) * f, (r(0, 1) + r(1, 0)) * f, big, (r(1, 2) + r(2, 1)) * f}; break;
            default: q = {(r(1, 0) - r(0, 1)) * f, (r(0, 2) + r(2, 0)) * f, (r(1, 2) + r(2, 1)) * f, big}; break;
        }
        const double sign = q[0] < 0 ? -1 : 1;
        out.qw = sign * q[0];
        out.qx = sign * q[1];
        out.qy = sign * q[2];
        out.qz = sign * q[3];

        // Each WPILib axis is an OpenCV axis, possibly flipped, so the deviations are just reordered.
        const auto sigma = [&](int i) { return std::sqrt(std::max(covariance(i, i), 0.0)); };
        out.std_x = sigma(2);
        out.std_y = sigma(0);
        out.std_z = sigma(1);
        out.std_rx = sigma(5);
        out.std_ry = sigma(3);
        out.std_rz = sigma(4);
        return out;
    }

}  // namespace mosaic::estimate
