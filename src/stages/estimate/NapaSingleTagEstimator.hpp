#pragma once

// SPDX-License-Identifier: GPL-3.0-only
// The method in this file is ported to C++ from NAPA's Python package (solvers.py and covariance.py),
// Copyright (c) 2026 Zachary Wilson, https://github.com/zwatx/NAPA, and is therefore under NAPA's license.

#include "stages/estimate/SingleTagEstimatorConfig.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <cmath>
#include <utility>
#include <vector>

namespace mosaic::estimate {

    // Camera-relative pose of every tag, solved like NAPA's SingleTagPoseSolver. (NAPA's C library only detects
    // tags; its pose code exists only in Python.)
    //
    // The pose is the better of the two planar (IPPE) solutions. The std devs cover both: each solution is
    // weighted by how well it fits, so when the two are hard to tell apart they grow to span the other solution,
    // and a filter that uses them mostly ignores the reading instead of trusting a wrong rotation.
    class NapaSingleTagEstimator {
    public:
        NapaSingleTagEstimator(config::CameraIntrinsics camera, const SingleTagEstimatorConfig& config)
            : camera_(std::move(camera)), cfg_(config), object_(object_points(config.tag_size_m)) {}

        void estimate(const Detections<TagDetection>& in, Detections<TagPose>& out) const {
            out.restart_from(in);
            for (const TagDetection& tag : in.items) {
                const auto candidates = planar_candidates(object_, image_points(tag), camera_, cfg_.corner_noise_px);
                if (candidates.empty()) continue;
                const Candidate& best = candidates[0];
                if (best.fit.rms_px() > cfg_.max_reprojection_error_px || !best.fit.covariance_valid) continue;
                out.items.push_back(to_tag_pose(tag.id, best.pose, covariance_over_both(candidates), best.fit.rms_px(),
                                                ambiguity(candidates)));
            }
        }

    private:
        static constexpr double kLikelihoodTempering = 2.0;
        static constexpr double kCorrelationSlack = 0.1;

        cv::Matx66d covariance_over_both(const std::vector<Candidate>& candidates) const {
            cv::Matx66d covariance = candidates[0].fit.covariance;
            if (candidates.size() > 1 && candidates[1].fit.covariance_valid) {
                const Candidate &a = candidates[0], &b = candidates[1];
                const double noise = cfg_.corner_noise_px;
                const double likelihood_b = std::exp(-(b.fit.squared_error_px2 - a.fit.squared_error_px2) /
                                                     (2 * kLikelihoodTempering * noise * noise));
                const double weight_b = likelihood_b / (1 + likelihood_b);

                cv::Vec3d turn;
                cv::Rodrigues(b.pose.rotation * a.pose.rotation.t(), turn);
                const cv::Vec3d shift = b.pose.translation - a.pose.translation;
                const cv::Matx<double, 6, 1> offset(shift[0], shift[1], shift[2], turn[0], turn[1], turn[2]);
                covariance = (1 - weight_b) * a.fit.covariance + weight_b * b.fit.covariance +
                             weight_b * (offset * offset.t());
            }
            for (int i = 0; i < 6; ++i) covariance(i, i) *= 1 + kCorrelationSlack;
            return covariance;
        }

        config::CameraIntrinsics camera_;
        SingleTagEstimatorConfig cfg_;
        ObjectPoints object_;
    };

}  // namespace mosaic::estimate
