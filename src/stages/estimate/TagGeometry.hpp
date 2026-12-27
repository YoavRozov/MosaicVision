#pragma once

#include "config/CameraSetup.hpp"
#include "config/FieldLayout.hpp"
#include "stages/estimate/RobotPoseEstimatorConfig.hpp"
#include "types/Detections.hpp"
#include "types/RobotPose.hpp"
#include "types/Transform.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

// Math shared by the robot pose estimators. The unknown they solve for is camera_from_field, with the camera in
// OpenCV's axes (+X right, +Y down, +Z forward). Everything else, including the results, is in WPILib's axes.

namespace mosaic::estimate {

    using ImagePoints = std::vector<cv::Point2d>;
    using ObjectPoints = std::vector<cv::Point3d>;

    inline const cv::Matx33d kWpilibFromOpenCv{0, 0, 1, -1, 0, 0, 0, -1, 0};

    // Corners in the tag's own flat frame, in the order of TagDetection::corners. Seen by someone looking at an
    // upright tag, +X is to the left and +Y down, so +Z points out of the tag's face.
    inline ObjectPoints tag_corners(double tag_size_m) {
        const double h = tag_size_m / 2;
        return {{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
    }

    // The usable tags of one picture, and their corners both on the field and in the picture (4 per tag).
    struct TagView {
        std::vector<int> ids;
        ObjectPoints object;
        ImagePoints image;

        std::size_t size() const { return ids.size(); }

        TagView without(std::size_t index) const {
            TagView v = *this;
            const auto i = static_cast<std::ptrdiff_t>(index);
            v.ids.erase(v.ids.begin() + i);
            v.object.erase(v.object.begin() + 4 * i, v.object.begin() + 4 * i + 4);
            v.image.erase(v.image.begin() + 4 * i, v.image.begin() + 4 * i + 4);
            return v;
        }
    };

    // The corners of every tag on the field, worked out once at startup.
    class FieldTags {
    public:
        FieldTags(const config::FieldLayout& layout, double tag_size_m) {
            for (const auto& [id, field_from_tag] : layout.field_from_tag) {
                Tag tag{.field_from_corners = field_from_tag * Transform{kWpilibFromOpenCv, {}}, .corners = {}};
                for (const cv::Point3d& p : tag_corners(tag_size_m))
                    tag.corners.push_back(cv::Point3d(tag.field_from_corners * cv::Vec3d(p)));
                tags_.emplace(id, std::move(tag));
            }
        }

        // Skips tags that aren't on the map, and ids that were seen twice: one of the two must be a false detection
        // or a spare tag lying around, and there is no telling which.
        TagView match(const Detections<TagDetection>& detections) const {
            TagView view;
            for (const TagDetection& tag : detections.items) {
                const auto on_field = tags_.find(tag.id);
                const auto times_seen = std::ranges::count(detections.items, tag.id, &TagDetection::id);
                const bool finite = std::ranges::all_of(tag.corners, [](double c) { return std::isfinite(c); });
                if (on_field == tags_.end() || times_seen > 1 || !finite) continue;
                view.ids.push_back(tag.id);
                for (int i = 0; i < 4; ++i) {
                    view.object.push_back(on_field->second.corners[i]);
                    view.image.emplace_back(tag.corners[2 * i], tag.corners[2 * i + 1]);
                }
            }
            return view;
        }

        // Pose on the field of the frame that tag_corners() uses.
        const Transform& field_from_corners(int id) const { return tags_.at(id).field_from_corners; }

    private:
        struct Tag {
            Transform field_from_corners;
            ObjectPoints corners;
        };
        std::map<int, Tag> tags_;
    };

    struct ReprojectionFit {
        double squared_error_px2 = 0;  // sum over the corners
        double rms_px = 0;
        double worst_tag_rms_px = 0;
        std::size_t worst_tag = 0;  // index in the TagView
        // Pose changes and errors below are [x, y, z, rx, ry, rz]; rotation about the camera's axes.
        cv::Matx66d information = cv::Matx66d::zeros();  // J^T J, for a Gauss-Newton step together with...
        cv::Matx61d gradient = cv::Matx61d::zeros();     // ...J^T (measured - predicted)
        cv::Matx66d covariance;
        bool covariance_valid = false;
    };

    // How well a pose explains the measured corners, and the first-order uncertainty of the pose if each corner
    // coordinate has `corner_noise_px` of noise: sigma^2 * (J^T J)^-1. All errors are infinite if a corner would be
    // behind the camera.
    inline ReprojectionFit fit_reprojection(const Transform& camera_from_object, const ObjectPoints& object,
                                            const ImagePoints& image, const config::CameraIntrinsics& camera,
                                            double corner_noise_px) {
        ReprojectionFit fit;
        ObjectPoints rotated, in_camera;
        for (std::size_t i = 0; i < object.size(); ++i) {
            rotated.emplace_back(camera_from_object.rotation * cv::Vec3d(object[i]));
            in_camera.push_back(rotated[i] + cv::Point3d(camera_from_object.translation));
            if (!(in_camera[i].z > 1e-3)) {  // also true for NaN
                fit.squared_error_px2 = fit.rms_px = fit.worst_tag_rms_px = std::numeric_limits<double>::infinity();
                fit.worst_tag = i / 4;
                return fit;
            }
        }
        ImagePoints projected;
        cv::Mat jacobian;  // 2N x (rvec, tvec, ...): with a zero pose, columns 3-5 are d(pixel)/d(camera point)
        cv::projectPoints(in_camera, cv::Vec3d(), cv::Vec3d(), camera.matrix(), camera.distortion, projected, jacobian);

        for (int row = 0; row < jacobian.rows; ++row) {
            const double* d = jacobian.ptr<double>(row);
            const cv::Vec3d by_translation(d[3], d[4], d[5]);
            const cv::Vec3d by_rotation = cv::Vec3d(rotated[row / 2]).cross(by_translation);
            const cv::Matx16d j(by_translation[0], by_translation[1], by_translation[2], by_rotation[0], by_rotation[1],
                                by_rotation[2]);
            const cv::Point2d e = image[row / 2] - projected[row / 2];
            fit.information += j.t() * j;
            fit.gradient += j.t() * (row % 2 == 0 ? e.x : e.y);
        }
        double tag_error = 0;
        for (std::size_t i = 0; i < image.size(); ++i) {
            const cv::Point2d e = projected[i] - image[i];
            fit.squared_error_px2 += e.dot(e);
            tag_error = (i % 4 == 0 ? 0 : tag_error) + e.dot(e);
            if (i % 4 == 3 && std::sqrt(tag_error / 4) > fit.worst_tag_rms_px) {
                fit.worst_tag_rms_px = std::sqrt(tag_error / 4);
                fit.worst_tag = i / 4;
            }
        }
        fit.rms_px = std::sqrt(fit.squared_error_px2 / static_cast<double>(image.size()));

        cv::Matx61d values;   // descending
        cv::Matx66d vectors;  // one per row
        fit.covariance_valid = cv::checkRange(fit.information) && cv::eigen(fit.information, values, vectors) &&
                               values(5) > 1e-12 * values(0);
        if (fit.covariance_valid) {
            cv::Matx66d scale = cv::Matx66d::zeros();
            for (int i = 0; i < 6; ++i) scale(i, i) = corner_noise_px * corner_noise_px / values(i);
            fit.covariance = vectors.t() * scale * vectors;
        }
        return fit;
    }

    // The translation that best explains `rays` (undistorted image points at depth 1) for a known rotation.
    // Linear least squares, the same as IPPE uses.
    inline cv::Vec3d translation_for(const cv::Matx33d& rotation, const ObjectPoints& object, const ImagePoints& rays) {
        cv::Matx33d a = cv::Matx33d::zeros();
        cv::Vec3d b;
        for (std::size_t i = 0; i < object.size(); ++i) {
            const cv::Vec3d p = rotation * cv::Vec3d(object[i]);
            // (p + t) must be parallel to (u, v, 1):  t.x - u t.z = u p.z - p.x,  t.y - v t.z = v p.z - p.y
            for (const auto& [row, rhs] : {std::pair{cv::Vec3d(1, 0, -rays[i].x), rays[i].x * p[2] - p[0]},
                                           std::pair{cv::Vec3d(0, 1, -rays[i].y), rays[i].y * p[2] - p[1]}}) {
                a += row * row.t();
                b += row * rhs;
            }
        }
        return a.inv() * b;
    }

    // The two rotations a flat target can have for the same picture, in no particular order. NaN for degenerate
    // corners. `object` must have z = 0 and be centred on the origin.
    // This is IPPE: Collins & Bartoli, "Infinitesimal Plane-Based Pose Estimation", IJCV 2014.
    //
    // OpenCV has it as SOLVEPNP_IPPE_SQUARE, but (as of 4.10) that returns garbage or NaN when the rotation is exactly
    // 180 degrees or the tilt is around exactly one of the tag's axes, and an upright tag seen by a level camera is
    // just that. Camera noise usually hides it; simulated pictures don't.
    inline std::array<cv::Matx33d, 2> planar_rotations(const ObjectPoints& object, const ImagePoints& rays) {
        // The homography from the target's plane to the rays, with h(2, 2) = 1.
        const int n_points = static_cast<int>(object.size());
        cv::Mat a(2 * n_points, 8, CV_64F), b(2 * n_points, 1, CV_64F), solution;
        for (int i = 0; i < n_points; ++i) {
            const double x = object[i].x, y = object[i].y, u = rays[i].x, v = rays[i].y;
            const std::array<double, 8> for_u{x, y, 1, 0, 0, 0, -u * x, -u * y}, for_v{0, 0, 0, x, y, 1, -v * x, -v * y};
            std::ranges::copy(for_u, a.ptr<double>(2 * i));
            std::ranges::copy(for_v, a.ptr<double>(2 * i + 1));
            b.at<double>(2 * i) = u;
            b.at<double>(2 * i + 1) = v;
        }
        cv::Matx<double, 8, 1> h = cv::Matx<double, 8, 1>::all(std::numeric_limits<double>::quiet_NaN());
        if (cv::solve(a, b, solution, cv::DECOMP_QR)) h = cv::Matx<double, 8, 1>(solution.ptr<double>());

        // Where the target's centre is seen, and how the picture stretches around it.
        const double p = h(2), q = h(5);
        const cv::Matx22d stretch(h(0) - h(6) * p, h(1) - h(7) * p, h(3) - h(6) * q, h(4) - h(7) * q);

        // The rotation that takes the optical axis to the ray through the target's centre.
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

    // The two poses a flat target can have for the same picture. Poses that put any corner behind the camera are
    // dropped, so there may be fewer. `object` as for planar_rotations().
    inline std::vector<Transform> planar_poses(const ObjectPoints& object, const ImagePoints& image,
                                               const config::CameraIntrinsics& camera) {
        ImagePoints rays;
        cv::undistortPoints(image, rays, camera.matrix(), camera.distortion);
        std::vector<Transform> poses;
        for (const cv::Matx33d& rotation : planar_rotations(object, rays)) {
            const Transform pose{rotation, translation_for(rotation, object, rays)};
            const bool in_front = std::ranges::all_of(
                object, [&](const cv::Point3d& p) { return (pose * cv::Vec3d(p))[2] > 0; });  // false for NaN
            if (in_front) poses.push_back(pose);
        }
        return poses;
    }

    struct Candidate {
        Transform camera_from_field;
        ReprojectionFit fit;
    };

    // Both poses of the camera that explain a view of a single tag, best first.
    inline std::vector<Candidate> single_tag_candidates(const TagView& view, const FieldTags& tags,
                                                        const config::CameraIntrinsics& camera,
                                                        const RobotPoseEstimatorConfig& config) {
        const Transform corners_from_field = tags.field_from_corners(view.ids.at(0)).inverse();
        std::vector<Candidate> candidates;
        for (const Transform& pose : planar_poses(tag_corners(config.tag_size_m), view.image, camera)) {
            Candidate c{.camera_from_field = pose * corners_from_field, .fit = {}};
            c.fit = fit_reprojection(c.camera_from_field, view.object, view.image, camera, config.corner_noise_px);
            if (std::isfinite(c.fit.rms_px)) candidates.push_back(c);
        }
        std::ranges::sort(candidates, {}, [](const Candidate& c) { return c.fit.squared_error_px2; });
        return candidates;
    }

    // Best error / other error.
    inline double ambiguity(const Candidate& best, const Candidate& other) {
        return other.fit.rms_px > 0 ? std::min(best.fit.rms_px / other.fit.rms_px, 1.0) : 1;
    }

    // The camera's pose from all corners of two or more tags, or nothing if no pose puts them all in front of it.
    inline std::optional<Candidate> multi_tag_candidate(const TagView& view, const config::CameraIntrinsics& camera,
                                                        double corner_noise_px) {
        std::vector<cv::Mat> rvecs, tvecs;
        try {
            cv::solvePnPGeneric(view.object, view.image, camera.matrix(), camera.distortion, rvecs, tvecs, false,
                                cv::SOLVEPNP_SQPNP);
        } catch (const cv::Exception&) {  // OpenCV's way of saying that the corners make no sense
            return std::nullopt;
        }
        std::optional<Candidate> best;
        for (std::size_t i = 0; i < rvecs.size(); ++i) {
            Candidate c;
            cv::Rodrigues(rvecs[i], c.camera_from_field.rotation);
            c.camera_from_field.translation = cv::Vec3d(tvecs[i].ptr<double>());
            c.fit = fit_reprojection(c.camera_from_field, view.object, view.image, camera, corner_noise_px);
            if (std::isfinite(c.fit.rms_px) && (!best || c.fit.rms_px < best->fit.rms_px)) best = c;
        }
        return best;
    }

    // Polishes a pose with Levenberg-Marquardt.
    inline Candidate refined(const Candidate& start, const TagView& view, const config::CameraIntrinsics& camera,
                             double corner_noise_px) {
        Candidate result = start;
        cv::Vec3d rvec, tvec = start.camera_from_field.translation;
        cv::Rodrigues(start.camera_from_field.rotation, rvec);
        cv::solvePnPRefineLM(view.object, view.image, camera.matrix(), camera.distortion, rvec, tvec);
        cv::Rodrigues(rvec, result.camera_from_field.rotation);
        result.camera_from_field.translation = tvec;
        result.fit = fit_reprojection(result.camera_from_field, view.object, view.image, camera, corner_noise_px);
        return result.fit.squared_error_px2 < start.fit.squared_error_px2 ? result : start;
    }

    // Tags on one wall form one flat target, which has two possible poses just like a single tag. Returns both (or
    // fewer, see planar_poses()), and nothing if the corners aren't (nearly) in one plane.
    inline std::vector<Candidate> flat_target_candidates(const TagView& view, const config::CameraIntrinsics& camera,
                                                         double corner_noise_px) {
        cv::Vec3d centre;
        for (const cv::Point3d& p : view.object) centre += cv::Vec3d(p);
        centre *= 1.0 / static_cast<double>(view.object.size());
        cv::Matx33d scatter = cv::Matx33d::zeros(), plane_from_field;  // rows: two directions in the plane, its normal
        for (const cv::Point3d& p : view.object) {
            const cv::Vec3d d = cv::Vec3d(p) - centre;
            scatter += d * d.t();
        }
        cv::Vec3d spread;  // squared, descending
        cv::eigen(scatter, spread, plane_from_field);
        if (spread[2] > 0.25 * 0.25 * spread[0]) return {};
        if (cv::determinant(plane_from_field) < 0)
            for (int i = 0; i < 3; ++i) plane_from_field(2, i) *= -1;

        const Transform to_plane{plane_from_field, -(plane_from_field * centre)};
        ObjectPoints flat;
        for (const cv::Point3d& p : view.object) {
            const cv::Vec3d q = to_plane * cv::Vec3d(p);
            flat.emplace_back(q[0], q[1], 0);
        }
        std::vector<Candidate> candidates;
        for (const Transform& pose : planar_poses(flat, view.image, camera)) {
            Candidate c{.camera_from_field = pose * to_plane, .fit = {}};
            c.fit = fit_reprojection(c.camera_from_field, view.object, view.image, camera, corner_noise_px);
            candidates.push_back(c);
        }
        return candidates;
    }

    inline double angle_between(const Transform& a, const Transform& b) {
        return std::acos(std::clamp((cv::trace(a.rotation * b.rotation.t()) - 1) / 2, -1.0, 1.0));
    }

    // How easily a solved pose of several tags is confused with its mirrored one. 0 if the tags aren't in one plane.
    inline double mirror_ambiguity(const Candidate& solved, const TagView& view, const config::CameraIntrinsics& camera,
                                   double corner_noise_px) {
        constexpr double kSamePose = 0.01;  // radians
        double worst = 0;
        for (const Candidate& c : flat_target_candidates(view, camera, corner_noise_px)) {
            const Candidate other = refined(c, view, camera, corner_noise_px);
            if (angle_between(solved.camera_from_field, other.camera_from_field) > kSamePose)
                worst = std::max(worst, ambiguity(solved, other));
        }
        return worst;
    }

    // Removes the tag without which the others agree best, and returns their pose. Not simply the one with the
    // largest error: a wrong tag drags the pose along, so the largest error is often on a correct one.
    // `solve` turns a TagView into an optional Candidate.
    template <typename Solve>
    std::optional<Candidate> drop_one_tag(TagView& view, const Solve& solve) {
        std::optional<Candidate> best;
        TagView best_view = view.without(0);
        for (std::size_t i = 0; i < view.size(); ++i) {
            TagView rest = view.without(i);
            const std::optional<Candidate> candidate = solve(rest);
            if (candidate && (!best || candidate->fit.rms_px < best->fit.rms_px)) {
                best = candidate;
                best_view = std::move(rest);
            }
        }
        view = std::move(best_view);
        return best;
    }

    // The robot's pose on the field with the covariance of [x, y, z, rx, ry, rz], rotation about the field's axes.
    struct RobotSolution {
        Transform field_from_robot;
        cv::Matx66d covariance;
    };

    // `covariance` as in ReprojectionFit. Moving the uncertainty along matters: far from the tags, a small error in
    // the camera's rotation is a large error in the robot's position.
    inline RobotSolution robot_solution(const Transform& camera_from_field, const cv::Matx66d& covariance,
                                        const Transform& camera_from_robot) {
        const Transform field_from_camera = camera_from_field.inverse();
        // With the camera's pose off by [dt, r], the robot's is off by
        //   position: -R (dt + r x lever),  rotation: -R r,  where R = field_from_camera.rotation
        const cv::Vec3d v = camera_from_robot.translation - camera_from_field.translation;
        const cv::Matx33d r = field_from_camera.rotation;
        const cv::Matx33d by_rotation = r * cv::Matx33d(0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0);
        cv::Matx66d j = cv::Matx66d::zeros();
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                j(row, col) = j(row + 3, col + 3) = -r(row, col);
                j(row, col + 3) = by_rotation(row, col);
            }
        }
        return {field_from_camera * camera_from_robot, j * covariance * j.t()};
    }

    inline Transform camera_from_robot(const config::CameraMount& mount) {
        return (mount.robot_from_camera() * Transform{kWpilibFromOpenCv, {}}).inverse();
    }

    inline RobotPose to_robot_pose(const RobotSolution& solution, std::size_t tag_count, double rms_px,
                                   double ambiguity) {
        const cv::Vec3d& t = solution.field_from_robot.translation;
        const cv::Matx33d& r = solution.field_from_robot.rotation;
        RobotPose out{.tag_count = static_cast<std::int32_t>(tag_count), .x = t[0], .y = t[1], .z = t[2]};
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

        const auto sigma = [&](int i) { return std::sqrt(std::max(solution.covariance(i, i), 0.0)); };
        out.std_x = sigma(0);
        out.std_y = sigma(1);
        out.std_z = sigma(2);
        out.std_rx = sigma(3);
        out.std_ry = sigma(4);
        out.std_rz = sigma(5);
        return out;
    }

}  // namespace mosaic::estimate
