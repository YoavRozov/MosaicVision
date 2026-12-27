#pragma once

// SPDX-License-Identifier: GPL-3.0-only
// The method in this file is ported to C++ from NAPA's Python package (solvers.py and covariance.py),
// Copyright (c) 2026 Zachary Wilson, https://github.com/zwatx/NAPA, and is therefore under NAPA's license.

#include "stages/estimate/RobotPoseEstimatorConfig.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace mosaic::estimate {

    // The robot's pose on the field from all tags in a picture, solved like NAPA's CameraPoseSolver. (NAPA's C
    // library only detects tags; its pose code exists only in Python.) Publishes one pose, or none if there are no
    // usable tags. One difference: when the tags don't agree, NAPA drops the one with the largest error, which is
    // often a correct one. This drops the one without which the others agree best.
    //
    // A flat target, which is a single tag but also several tags on one wall, always has a second, mirrored pose that
    // fits almost as well. The std devs here cover that one too, weighted by how well it fits. So when the two are
    // hard to tell apart they grow, and a filter that uses them mostly ignores the reading instead of trusting a pose
    // that may be wrong.
    class NapaRobotPoseEstimator {
    public:
        NapaRobotPoseEstimator(const config::CameraSetup& camera, const config::FieldLayout& field,
                               const RobotPoseEstimatorConfig& config)
            : camera_(camera.intrinsics), camera_from_robot_(camera_from_robot(camera.mount)), cfg_(config),
              tags_(field, config.tag_size_m) {}

        void estimate(const Detections<TagDetection>& in, Detections<RobotPose>& out) const {
            out.restart_from(in);
            TagView view = tags_.match(in);
            if (view.size() == 1) solve_single(view, out);
            else if (view.size() > 1) solve_multi(view, out);
        }

    private:
        static constexpr double kLikelihoodTempering = 2.0;
        static constexpr double kMirrorPathTempering = 1.0;
        static constexpr double kCorrelationSlack = 0.1;
        static constexpr double kMirrorSkipSigmas = 30;
        static constexpr double kMirrorSkipSquaredError = 100;

        void solve_single(const TagView& view, Detections<RobotPose>& out) const {
            const auto candidates = single_tag_candidates(view, tags_, camera_, cfg_);
            if (candidates.empty()) return;
            const ReprojectionFit& fit = candidates[0].fit;
            if (fit.rms_px > cfg_.max_reprojection_error_px || !fit.covariance_valid) return;
            out.items.push_back(
                to_robot_pose(mixture(candidates, kLikelihoodTempering), 1, fit.rms_px,
                              candidates.size() > 1 ? ambiguity(candidates[0], candidates[1]) : 0));
        }

        // Solves with all tags; while they don't agree, leaves one out and tries again.
        void solve_multi(TagView view, Detections<RobotPose>& out) const {
            const auto solve = [&](const TagView& v) { return multi_tag_candidate(v, camera_, cfg_.corner_noise_px); };
            const auto agrees = [&](const std::optional<Candidate>& c) {
                return c && c->fit.worst_tag_rms_px <= cfg_.max_reprojection_error_px;
            };
            std::optional<Candidate> best = solve(view);
            while (!agrees(best) && view.size() > 2) best = drop_one_tag(view, solve);
            if (!agrees(best)) return;
            const auto along_path = mirror_path(*best, view);
            if (along_path.empty()) return;
            out.items.push_back(to_robot_pose(mixture(along_path, kMirrorPathTempering), view.size(), best->fit.rms_px,
                                              mirror_ambiguity(*best, view, camera_, cfg_.corner_noise_px)));
        }

        ReprojectionFit fit(const Transform& camera_from_field, const TagView& view) const {
            return fit_reprojection(camera_from_field, view.object, view.image, camera_, cfg_.corner_noise_px);
        }

        // One pose with a covariance that spans all of them. The first is the answer; the others count by how well
        // they fit in comparison. Those without a covariance are skipped.
        RobotSolution mixture(const std::vector<Candidate>& poses, double tempering) const {
            double least = std::numeric_limits<double>::infinity();
            for (const Candidate& c : poses) least = std::min(least, c.fit.squared_error_px2);

            RobotSolution first;
            cv::Matx66d sum = cv::Matx66d::zeros();
            double total_weight = 0;
            for (std::size_t i = 0; i < poses.size(); ++i) {
                if (!poses[i].fit.covariance_valid) continue;
                const auto s = robot_solution(poses[i].camera_from_field, poses[i].fit.covariance, camera_from_robot_);
                if (i == 0) first = s;
                const cv::Matx61d offset = difference(first.field_from_robot, s.field_from_robot);
                const double weight = std::exp(-(poses[i].fit.squared_error_px2 - least) /
                                               (2 * tempering * cfg_.corner_noise_px * cfg_.corner_noise_px));
                sum += weight * (s.covariance + offset * offset.t());
                total_weight += weight;
            }
            first.covariance = sum * (1 / total_weight);
            for (int i = 0; i < 6; ++i) first.covariance(i, i) *= 1 + kCorrelationSlack;
            return first;
        }

        // [shift, turn] that takes pose a to pose b, both in the parent frame's axes.
        static cv::Matx61d difference(const Transform& a, const Transform& b) {
            cv::Vec3d turn;
            cv::Rodrigues(b.rotation * a.rotation.t(), turn);
            const cv::Vec3d shift = b.translation - a.translation;
            return {shift[0], shift[1], shift[2], turn[0], turn[1], turn[2]};
        }

        static Transform moved(const Transform& pose, const cv::Vec3d& shift, const cv::Vec3d& turn) {
            cv::Matx33d rotation;
            cv::Rodrigues(turn, rotation);
            return {rotation * pose.rotation, pose.translation + shift};
        }

        // If the tags are (nearly) in one plane: the other pose that plane could have. Only a rough guide to where it is.
        std::optional<Candidate> mirrored(const Candidate& solved, const TagView& view) const {
            std::optional<Candidate> farthest;
            for (const Candidate& c : flat_target_candidates(view, camera_, cfg_.corner_noise_px)) {
                const auto distance = [&](const Candidate& x) {
                    return angle_between(x.camera_from_field, solved.camera_from_field);
                };
                if (!farthest || distance(c) > distance(*farthest)) farthest = c;
            }
            return farthest;
        }

        // The solved pose, followed by poses on the way to the mirrored one (and a bit further): the rotation is fixed
        // along that way and everything else is solved again. This covers both a separate mirrored solution and the
        // long, flat valley between the two when the wall is seen nearly head-on. Empty if the solved pose has no
        // valid covariance.
        std::vector<Candidate> mirror_path(const Candidate& solved, const TagView& view) const {
            if (!solved.fit.covariance_valid) return {};
            std::vector<Candidate> path{solved};
            const auto mirror = mirrored(solved, view);
            if (!mirror) return path;

            const cv::Matx61d way = difference(solved.camera_from_field, mirror->camera_from_field);
            const cv::Vec3d shift(way(0), way(1), way(2)), turn(way(3), way(4), way(5));
            const double angle = cv::norm(turn);
            if (angle < 1e-9) return path;
            const cv::Vec3d axis = turn / angle;

            // Far away and clearly worse: it can't be the true pose.
            const cv::Matx33d turn_covariance = solved.fit.covariance.get_minor<3, 3>(3, 3);
            const double sigma = std::sqrt(axis.dot(turn_covariance * axis));
            const double worse_by = mirror->fit.squared_error_px2 - solved.fit.squared_error_px2;
            if (angle > kMirrorSkipSigmas * sigma &&
                worse_by > kMirrorSkipSquaredError * cfg_.corner_noise_px * cfg_.corner_noise_px)
                return path;

            // The five directions that are free: any shift, and turning around the two axes across the way.
            const cv::Vec3d helper = std::abs(axis[0]) < 0.7 ? cv::Vec3d(1, 0, 0) : cv::Vec3d(0, 1, 0);
            const cv::Vec3d across = cv::normalize(axis.cross(helper)), across_2 = axis.cross(across);
            cv::Matx<double, 6, 5> free = cv::Matx<double, 6, 5>::zeros();
            for (int i = 0; i < 3; ++i) {
                free(i, i) = 1;
                free(i + 3, 3) = across[i];
                free(i + 3, 4) = across_2[i];
            }
            for (const double step : {-0.25, 0.25, 0.5, 0.75, 1.0, 1.25}) {
                Candidate c{.camera_from_field = moved(solved.camera_from_field, step * shift, step * turn), .fit = {}};
                c.fit = fit(c.camera_from_field, view);
                if (!std::isfinite(c.fit.squared_error_px2)) continue;
                for (int iteration = 0; iteration < 3 && improve(c, free, view); ++iteration) {}
                path.push_back(c);
            }
            return path;
        }

        // One Gauss-Newton step in the free directions, shortened if necessary. False if it didn't help.
        bool improve(Candidate& c, const cv::Matx<double, 6, 5>& free, const TagView& view) const {
            cv::Matx<double, 5, 5> a = free.t() * c.fit.information * free;
            const double damping = 1e-9 * cv::trace(a) / 5 + 1e-12;
            for (int i = 0; i < 5; ++i) a(i, i) += damping;
            const cv::Matx61d update = free * a.solve(free.t() * c.fit.gradient, cv::DECOMP_CHOLESKY);
            for (const double scale : {1.0, 0.5, 0.25}) {
                Candidate next{.camera_from_field = moved(c.camera_from_field,
                                                          scale * cv::Vec3d(update(0), update(1), update(2)),
                                                          scale * cv::Vec3d(update(3), update(4), update(5))),
                               .fit = {}};
                next.fit = fit(next.camera_from_field, view);
                if (next.fit.squared_error_px2 < c.fit.squared_error_px2) {
                    c = next;
                    return true;
                }
            }
            return false;
        }

        config::CameraIntrinsics camera_;
        Transform camera_from_robot_;
        RobotPoseEstimatorConfig cfg_;
        FieldTags tags_;
    };

}  // namespace mosaic::estimate
