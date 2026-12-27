#pragma once

#include "stages/estimate/RobotPoseEstimatorConfig.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <opencv2/calib3d.hpp>

#include <chrono>
#include <cmath>
#include <functional>
#include <numbers>
#include <optional>
#include <utility>

namespace mosaic::estimate {

    struct GyroRobotPoseEstimatorConfig : RobotPoseEstimatorConfig {
        // How far off the gyro's heading, and the assumption that the robot is level, may be (1 sigma). Smaller values
        // trust them more compared to the tags. 0 uses them exactly as they are.
        double heading_std_deg = 1.0;
        double tilt_std_deg = 1.0;
    };

    inline void read_config(const config::Section& s, GyroRobotPoseEstimatorConfig& c) {
        read_config(s, static_cast<RobotPoseEstimatorConfig&>(c));
        s.optional("heading_std_deg", c.heading_std_deg);
        s.optional("tilt_std_deg", c.tilt_std_deg);
        s.check(c.heading_std_deg >= 0, "heading_std_deg must not be negative");
        s.check(c.tilt_std_deg >= 0, "tilt_std_deg must not be negative");
    }

    // The robot's heading on the field at a moment, in radians, or nothing if it isn't known.
    using HeadingLookup = std::function<std::optional<double>(std::chrono::steady_clock::time_point)>;

    // The least squares problem that the gyro estimators solve. The unknowns are
    //   * camera_from_field's translation, in metres, and
    //   * how far its rotation is from the one the gyro says, around the field's axes, in units of its uncertainty.
    // The errors are those of the corners in pixels, and the second part of the unknowns times the corner noise: being
    // wrong by 1 sigma costs the same for a corner and for the gyro.
    class GyroPoseProblem {
    public:
        using Unknowns = cv::Matx61d;

        GyroPoseProblem(const cv::Matx33d& gyro_rotation, const cv::Vec3d& rotation_sigmas, const TagView& view,
                        const config::CameraIntrinsics& camera, double corner_noise_px)
            : gyro_rotation_(gyro_rotation), by_sigma_(gyro_rotation * cv::Matx33d::diag(rotation_sigmas)),
              image_(view.image), camera_matrix_(camera.matrix()), distortion_(camera.distortion),
              corner_noise_px_(corner_noise_px) {
            for (const cv::Point3d& p : view.object) rotated_.emplace_back(gyro_rotation * cv::Vec3d(p));
        }

        // `errors` gets one row per error, `jacobian` one column per unknown.
        void evaluate(const Unknowns& x, cv::Mat& errors, cv::Mat& jacobian) const {
            const int corners = static_cast<int>(image_.size());
            ImagePoints projected;
            cv::Mat d;  // columns: turn, translation, ...
            cv::projectPoints(rotated_, turn(x), cv::Vec3d(x(0), x(1), x(2)), camera_matrix_, distortion_, projected, d);
            errors = cv::Mat::zeros(2 * corners + 3, 1, CV_64F);
            jacobian = cv::Mat::zeros(2 * corners + 3, 6, CV_64F);
            for (int i = 0; i < corners; ++i) {
                errors.at<double>(2 * i) = projected[i].x - image_[i].x;
                errors.at<double>(2 * i + 1) = projected[i].y - image_[i].y;
            }
            d.colRange(3, 6).copyTo(jacobian(cv::Rect(0, 0, 3, 2 * corners)));
            cv::Mat(d.colRange(0, 3) * cv::Mat(by_sigma_)).copyTo(jacobian(cv::Rect(3, 0, 3, 2 * corners)));
            for (int i = 0; i < 3; ++i) {
                errors.at<double>(2 * corners + i) = corner_noise_px_ * x(3 + i);
                jacobian.at<double>(2 * corners + i, 3 + i) = corner_noise_px_;
            }
        }

        Transform camera_from_field(const Unknowns& x) const {
            cv::Matx33d turned;
            cv::Rodrigues(turn(x), turned);
            return {turned * gyro_rotation_, {x(0), x(1), x(2)}};
        }

        // Of camera_from_field, as in ReprojectionFit.
        std::optional<cv::Matx66d> covariance(const Unknowns& x) const {
            cv::Mat errors, jacobian;
            evaluate(x, errors, jacobian);
            const cv::Matx66d information = cv::Mat(jacobian.t() * jacobian);
            bool ok = false;
            const cv::Matx66d inverse = information.inv(cv::DECOMP_CHOLESKY, &ok);
            if (!ok || !cv::checkRange(inverse)) return std::nullopt;
            cv::Matx66d to_pose = cv::Matx66d::eye();
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col) to_pose(3 + row, 3 + col) = by_sigma_(row, col);
            return corner_noise_px_ * corner_noise_px_ * (to_pose * inverse * to_pose.t());
        }

    private:
        // Around the camera's axes, in radians.
        cv::Vec3d turn(const Unknowns& x) const { return by_sigma_ * cv::Vec3d(x(3), x(4), x(5)); }

        cv::Matx33d gyro_rotation_, by_sigma_;
        ObjectPoints rotated_;
        ImagePoints image_;
        cv::Matx33d camera_matrix_;
        std::vector<double> distortion_;
        double corner_noise_px_;
    };

    // What the gyro estimators have in common. The gyro's heading, and the assumption that the robot is level, tell how
    // the camera is turned. That removes the weak spot of the other estimators: how the robot is turned relative to a
    // distant tag is hardly visible in the picture, and an error in it moves the robot sideways. There is no mirrored
    // pose either.
    //
    // The heading isn't taken as exact, but as a measurement next to the corners. With few or distant tags it decides.
    // With several tags at different distances the picture shows the rotation much better than any gyro; insisting on a
    // heading that is 0.5 degrees off would then make correct tags contradict each other.
    //
    // Where the heading decides, the pose is only as good as the heading: 1 degree is 9 cm at 5 m from the tags, and
    // it doesn't show in the reprojection error.
    class GyroPoseSolver {
    public:
        GyroPoseSolver(const config::CameraSetup& camera, const config::FieldLayout& field,
                       const GyroRobotPoseEstimatorConfig& config, HeadingLookup heading)
            : camera_(camera.intrinsics), camera_from_robot_(camera_from_robot(camera.mount)), cfg_(config),
              tags_(field, config.tag_size_m), heading_(std::move(heading)) {}

        // `minimize(problem, unknowns)` improves the unknowns. `variance_factor` widens the reported std devs.
        // Publishes one pose, or none if there are no usable tags, no heading, or if the two contradict each other.
        template <typename Minimize>
        void estimate(const Detections<TagDetection>& in, Detections<RobotPose>& out, double variance_factor,
                      const Minimize& minimize) const {
            out.restart_from(in);
            TagView view = tags_.match(in);
            if (view.size() == 0) return;
            const std::optional<double> heading = heading_(in.timestamp);
            if (!heading) return;

            constexpr double kDegree = std::numbers::pi / 180;
            const cv::Matx33d gyro_rotation =
                camera_from_robot_.rotation * rotation_from_degrees(0, 0, *heading / kDegree).t();
            const cv::Vec3d sigmas(cfg_.tilt_std_deg * kDegree, cfg_.tilt_std_deg * kDegree,
                                   cfg_.heading_std_deg * kDegree);

            const auto solve = [&](const TagView& v) -> std::optional<Solution> {
                ImagePoints rays;
                cv::undistortPoints(v.image, rays, camera_.matrix(), camera_.distortion);
                const cv::Vec3d start = translation_for(gyro_rotation, v.object, rays);
                if (!std::isfinite(fit({gyro_rotation, start}, v).rms_px)) return std::nullopt;

                Solution s{.problem = {gyro_rotation, sigmas, v, camera_, cfg_.corner_noise_px},
                           .unknowns = {start[0], start[1], start[2], 0, 0, 0}, .fit = {}};
                minimize(s.problem, s.unknowns);
                s.fit = fit(s.problem.camera_from_field(s.unknowns), v);
                const double turned_sigmas = std::hypot(s.unknowns(3), s.unknowns(4), s.unknowns(5));
                if (!std::isfinite(s.fit.rms_px) || !(turned_sigmas < kMaxSigmas)) return std::nullopt;
                return s;
            };
            const auto fits = [&](const std::optional<Solution>& s) {
                return s && s->fit.worst_tag_rms_px <= cfg_.max_reprojection_error_px;
            };
            std::optional<Solution> best = solve(view);
            while (!fits(best) && view.size() > 2) best = drop_one_tag(view, solve);
            if (!fits(best)) return;
            const auto covariance = best->problem.covariance(best->unknowns);
            if (!covariance) return;
            out.items.push_back(to_robot_pose(robot_solution(best->problem.camera_from_field(best->unknowns),
                                                             variance_factor * *covariance, camera_from_robot_),
                                              view.size(), best->fit.rms_px, 0));
        }

    private:
        // Tags that want the robot turned by more than this contradict the gyro.
        static constexpr double kMaxSigmas = 5;

        struct Solution {
            GyroPoseProblem problem;
            GyroPoseProblem::Unknowns unknowns;
            ReprojectionFit fit;
        };

        ReprojectionFit fit(const Transform& camera_from_field, const TagView& view) const {
            return fit_reprojection(camera_from_field, view.object, view.image, camera_, cfg_.corner_noise_px);
        }

        config::CameraIntrinsics camera_;
        Transform camera_from_robot_;
        GyroRobotPoseEstimatorConfig cfg_;
        FieldTags tags_;
        HeadingLookup heading_;
    };

}  // namespace mosaic::estimate
