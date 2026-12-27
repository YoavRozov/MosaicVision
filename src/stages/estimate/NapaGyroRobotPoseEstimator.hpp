#pragma once

// SPDX-License-Identifier: GPL-3.0-only
// minimize() and the widened std devs are ported to C++ from NAPA's Python package (covariance.py),
// Copyright (c) 2026 Zachary Wilson, https://github.com/zwatx/NAPA, and are therefore under NAPA's license.

#include "stages/estimate/GyroPoseSolver.hpp"

#include <utility>

namespace mosaic::estimate {

    // The robot's pose on the field from all tags in a picture and the gyro's heading, see GyroPoseSolver.
    // NAPA itself has no such estimator. This one uses NAPA's way of refining a pose and its slightly wider std devs.
    class NapaGyroRobotPoseEstimator {
    public:
        NapaGyroRobotPoseEstimator(const config::CameraSetup& camera, const config::FieldLayout& field,
                                   const GyroRobotPoseEstimatorConfig& config, HeadingLookup heading)
            : solver_(camera, field, config, std::move(heading)) {}

        void estimate(const Detections<TagDetection>& in, Detections<RobotPose>& out) const {
            solver_.estimate(in, out, 1 + kCorrelationSlack, minimize);
        }

    private:
        static constexpr double kCorrelationSlack = 0.1;  // the errors of a tag's corners aren't independent

        // Gauss-Newton steps, each shortened if necessary, until they don't help any more.
        static void minimize(const GyroPoseProblem& problem, GyroPoseProblem::Unknowns& x) {
            constexpr int kMaxIterations = 10;
            GyroPoseProblem::Normal now = problem.normal(x);
            for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
                cv::Matx66d a = now.information;
                for (int i = 0; i < 6; ++i) a(i, i) += 1e-9 * a(i, i) + 1e-12;
                const cv::Matx61d step = a.solve(now.gradient, cv::DECOMP_CHOLESKY);
                bool better = false;
                for (const double scale : {1.0, 0.5, 0.25}) {
                    const GyroPoseProblem::Unknowns next = x - scale * step;
                    const GyroPoseProblem::Normal after = problem.normal(next);
                    if (!(after.squared_error < now.squared_error)) continue;
                    // Stop when only rounding errors are left to win.
                    better = now.squared_error - after.squared_error > 1e-9 * (1 + now.squared_error);
                    x = next;
                    now = after;
                    break;
                }
                if (!better) return;
            }
        }

        GyroPoseSolver solver_;
    };

}  // namespace mosaic::estimate
