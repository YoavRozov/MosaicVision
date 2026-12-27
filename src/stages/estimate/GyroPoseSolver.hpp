#pragma once

#include "stages/estimate/RobotPoseEstimatorConfig.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

namespace mosaic::estimate {

    struct GyroRobotPoseEstimatorConfig : RobotPoseEstimatorConfig {
        // How far off the gyro's heading, and the assumptions that the robot is level and on the floor, may be (1 sigma).
        // Smaller values trust them more compared to the tags. 0 uses them exactly as they are.
        double heading_std_deg = 1.0;
        double tilt_std_deg = 1.0;
        double height_std_m = 0.05;  // a large value, such as 100, lets the tags alone decide the height
    };

    inline void read_config(const config::Section& s, GyroRobotPoseEstimatorConfig& c) {
        read_config(s, static_cast<RobotPoseEstimatorConfig&>(c));
        s.optional("heading_std_deg", c.heading_std_deg);
        s.optional("tilt_std_deg", c.tilt_std_deg);
        s.optional("height_std_m", c.height_std_m);
        s.check(c.heading_std_deg >= 0, "heading_std_deg must not be negative");
        s.check(c.tilt_std_deg >= 0, "tilt_std_deg must not be negative");
        s.check(c.height_std_m >= 0, "height_std_m must not be negative");
    }

    // The robot's heading on the field at a moment, in radians, or nothing if it isn't known.
    using HeadingLookup = std::function<std::optional<double>(std::chrono::steady_clock::time_point)>;

    // The least squares problem that the gyro estimators solve. The unknowns are the robot's
    //   * x and y on the field, in metres, and
    //   * height, lean around the field's x and y axes, and turn compared to the gyro's heading. These four are expected
    //     to be 0, and are in units of their uncertainty.
    // The errors are those of the corners in pixels, and the last four unknowns times the corner noise: being wrong by
    // 1 sigma costs the same for a corner, the gyro and the floor.
    class GyroPoseProblem {
    public:
        using Unknowns = cv::Matx61d;

        // `rays`: the corners without lens distortion, at depth 1.
        GyroPoseProblem(double heading, const cv::Vec4d& sigmas, const Transform& camera_from_robot, const TagView& view,
                        const ImagePoints& rays, const config::CameraIntrinsics& camera, double corner_noise_px)
            : level_(rotation_from_degrees(0, 0, heading * 180 / std::numbers::pi)), sigmas_(sigmas),
              camera_from_robot_(camera_from_robot), object_(view.object), rays_(rays), fx_(camera.fx), fy_(camera.fy),
              corner_noise_px_(corner_noise_px) {}

        int error_count() const { return static_cast<int>(2 * rays_.size()) + 4; }

        // Calls f(error, row of the Jacobian) for every error. False if a corner would be behind the camera.
        template <typename F>
        bool for_each_error(const Unknowns& x, const F& f) const {
            const cv::Vec3d lean = this->lean(x);
            const Transform robot = field_from_robot(x);
            const cv::Matx33d camera_from_field = camera_from_robot_.rotation * robot.rotation.t();
            // Turning by a bit more than `lean` isn't quite the same as adding the two; this corrects for that.
            const cv::Matx33d lean_step = cv::Matx33d::eye() + 0.5 * cross_matrix(lean);
            for (std::size_t i = 0; i < rays_.size(); ++i) {
                const cv::Vec3d arm = cv::Vec3d(object_[i]) - robot.translation;
                const cv::Vec3d p = camera_from_field * arm + camera_from_robot_.translation;
                if (!(p[2] > 1e-3)) return false;  // also for NaN
                const double u = p[0] / p[2], v = p[1] / p[2];
                const cv::Matx33d by_turn = camera_from_field * cross_matrix(arm) * lean_step;
                cv::Matx61d du, dv;
                for (int k = 0; k < 6; ++k) {
                    const cv::Vec3d d = k < 3 ? cv::Vec3d(-camera_from_field(0, k), -camera_from_field(1, k), -camera_from_field(2, k))
                                              : cv::Vec3d(by_turn(0, k - 3), by_turn(1, k - 3), by_turn(2, k - 3));
                    const double scale = k < 2 ? 1 : sigmas_[k - 2];
                    du(k) = scale * fx_ * (d[0] - u * d[2]) / p[2];
                    dv(k) = scale * fy_ * (d[1] - v * d[2]) / p[2];
                }
                f(fx_ * (u - rays_[i].x), du);
                f(fy_ * (v - rays_[i].y), dv);
            }
            for (int k = 2; k < 6; ++k) {
                cv::Matx61d row = cv::Matx61d::zeros();
                row(k) = corner_noise_px_;
                f(corner_noise_px_ * x(k), row);
            }
            return true;
        }

        // J^T J, J^T error and the sum of the squared errors.
        struct Normal {
            cv::Matx66d information = cv::Matx66d::zeros();
            cv::Matx61d gradient = cv::Matx61d::zeros();
            double squared_error = 0;
        };
        Normal normal(const Unknowns& x) const {
            Normal n;
            const bool in_front = for_each_error(x, [&](double error, const cv::Matx61d& row) {
                for (int i = 0; i < 6; ++i) {
                    for (int j = 0; j <= i; ++j) n.information(i, j) += row(i) * row(j);
                    n.gradient(i) += row(i) * error;
                }
                n.squared_error += error * error;
            });
            for (int i = 0; i < 6; ++i)
                for (int j = i + 1; j < 6; ++j) n.information(i, j) = n.information(j, i);
            if (!in_front) n.squared_error = std::numeric_limits<double>::infinity();
            return n;
        }

        Transform field_from_robot(const Unknowns& x) const {
            cv::Matx33d leaning;
            cv::Rodrigues(lean(x), leaning);
            return {leaning * level_, {x(0), x(1), sigmas_[0] * x(2)}};
        }

        // Only `rms_px` and `worst_tag_rms_px` are filled in.
        ReprojectionFit fit(const Unknowns& x) const {
            ReprojectionFit fit;
            const std::size_t count = 2 * rays_.size();
            std::size_t i = 0;
            double sum = 0, tag = 0;
            const bool in_front = for_each_error(x, [&](double error, const cv::Matx61d&) {
                if (i >= count) return;
                sum += error * error;
                tag = (i % 8 == 0 ? 0 : tag) + error * error;
                if (++i % 8 == 0) fit.worst_tag_rms_px = std::max(fit.worst_tag_rms_px, std::sqrt(tag / 4));
            });
            fit.rms_px = std::sqrt(sum / static_cast<double>(rays_.size()));
            if (!in_front) fit.rms_px = fit.worst_tag_rms_px = std::numeric_limits<double>::infinity();
            return fit;
        }

        // The robot's pose, with the covariance of [x, y, z, rx, ry, rz] around the field's axes.
        std::optional<RobotSolution> solution(const Unknowns& x) const {
            bool ok = false;
            cv::Matx66d covariance = normal(x).information.inv(cv::DECOMP_CHOLESKY, &ok);
            if (!ok || !cv::checkRange(covariance)) return std::nullopt;
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    covariance(i, j) *= corner_noise_px_ * corner_noise_px_ * (i < 2 ? 1 : sigmas_[i - 2]) *
                                        (j < 2 ? 1 : sigmas_[j - 2]);
            return RobotSolution{field_from_robot(x), covariance};
        }

    private:
        // Around the field's axes, in radians. Includes the turn compared to the gyro.
        cv::Vec3d lean(const Unknowns& x) const { return {sigmas_[1] * x(3), sigmas_[2] * x(4), sigmas_[3] * x(5)}; }

        static cv::Matx33d cross_matrix(const cv::Vec3d& v) { return {0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0}; }

        cv::Matx33d level_;  // field from robot, as the gyro says
        cv::Vec4d sigmas_;   // height, lean x, lean y, heading
        Transform camera_from_robot_;
        ObjectPoints object_;
        ImagePoints rays_;
        double fx_, fy_, corner_noise_px_;
    };

    // What the gyro estimators have in common. The gyro's heading, and the assumption that the robot is level, tell how
    // the camera is turned, and the floor tells how high it is. That removes the weak spot of the other estimators: how the robot is turned relative to a
    // distant tag is hardly visible in the picture, and an error in it moves the robot sideways. There is no mirrored
    // pose either.
    //
    // The heading isn't taken as exact, but as a measurement next to the corners. With few or distant tags it decides.
    // With several tags at different distances the picture shows the rotation much better than any gyro; insisting on a
    // heading that is 0.5 degrees off would then make correct tags contradict each other.
    //
    // The floor helps with distant tags: with a known height, how high a tag appears also tells its distance. How much it
    // helps depends on how level the robot stays (`tilt_std_deg`), because leaning moves the tag in the picture too.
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
            const cv::Vec4d sigmas(cfg_.height_std_m, cfg_.tilt_std_deg * kDegree, cfg_.tilt_std_deg * kDegree,
                                   cfg_.heading_std_deg * kDegree);

            const auto solve = [&](const TagView& v) -> std::optional<Solution> {
                ImagePoints rays;
                cv::undistortPoints(v.image, rays, camera_.matrix(), camera_.distortion);
                const Transform start = Transform{gyro_rotation, translation_for(gyro_rotation, v.object, rays)}.inverse() *
                                        camera_from_robot_;
                Solution s{.problem = {*heading, sigmas, camera_from_robot_, v, rays, camera_, cfg_.corner_noise_px},
                           .unknowns = {start.translation[0], start.translation[1], 0, 0, 0, 0}, .fit = {}};
                if (!std::isfinite(s.problem.fit(s.unknowns).rms_px)) return std::nullopt;
                minimize(s.problem, s.unknowns);
                s.fit = s.problem.fit(s.unknowns);
                const auto& x = s.unknowns;
                const double sigmas_off = std::hypot(std::hypot(x(2), x(3)), std::hypot(x(4), x(5)));
                if (!std::isfinite(s.fit.rms_px) || !(sigmas_off < kMaxSigmas)) return std::nullopt;
                return s;
            };
            const auto fits = [&](const std::optional<Solution>& s) {
                return s && s->fit.worst_tag_rms_px <= cfg_.max_reprojection_error_px;
            };
            std::optional<Solution> best = solve(view);
            while (!fits(best) && view.size() > 2) best = drop_one_tag(view, solve);
            if (!fits(best)) return;
            auto solution = best->problem.solution(best->unknowns);
            if (!solution) return;
            solution->covariance *= variance_factor;
            out.items.push_back(to_robot_pose(*solution, view.size(), best->fit.rms_px, 0));
        }

    private:
        // Tags that want the robot further than this from the gyro's heading, level and the floor contradict them.
        static constexpr double kMaxSigmas = 5;

        struct Solution {
            GyroPoseProblem problem;
            GyroPoseProblem::Unknowns unknowns;
            ReprojectionFit fit;
        };

        config::CameraIntrinsics camera_;
        Transform camera_from_robot_;
        GyroRobotPoseEstimatorConfig cfg_;
        FieldTags tags_;
        HeadingLookup heading_;
    };

}  // namespace mosaic::estimate
