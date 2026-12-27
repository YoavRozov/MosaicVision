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
            cv::Mat errors, jacobian, next_errors, next_jacobian;
            problem.evaluate(x, errors, jacobian);
            for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
                cv::Matx66d a = cv::Mat(jacobian.t() * jacobian);
                const cv::Matx61d b = cv::Mat(jacobian.t() * errors);
                const double damping = 1e-9 * cv::trace(a) / 6 + 1e-12;
                for (int i = 0; i < 6; ++i) a(i, i) += damping;
                const cv::Matx61d step = a.solve(b, cv::DECOMP_CHOLESKY);
                bool better = false;
                for (const double scale : {1.0, 0.5, 0.25}) {
                    const GyroPoseProblem::Unknowns next = x - scale * step;
                    problem.evaluate(next, next_errors, next_jacobian);
                    better = next_errors.dot(next_errors) < errors.dot(errors);
                    if (!better) continue;
                    x = next;
                    std::swap(errors, next_errors);
                    std::swap(jacobian, next_jacobian);
                    break;
                }
                if (!better) return;
            }
        }

        GyroPoseSolver solver_;
    };

}  // namespace mosaic::estimate
