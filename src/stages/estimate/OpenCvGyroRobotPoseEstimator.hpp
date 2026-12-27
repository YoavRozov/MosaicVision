#pragma once

#include "stages/estimate/GyroPoseSolver.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

namespace mosaic::estimate {

    // The robot's pose on the field from all tags in a picture and the gyro's heading, see GyroPoseSolver.
    // Solved with OpenCV's general Levenberg-Marquardt solver, because solvePnP can't be told about a gyro.
    class OpenCvGyroRobotPoseEstimator {
    public:
        OpenCvGyroRobotPoseEstimator(const config::CameraSetup& camera, const config::FieldLayout& field,
                                     const GyroRobotPoseEstimatorConfig& config, HeadingLookup heading)
            : solver_(camera, field, config, std::move(heading)) {}

        void estimate(const Detections<TagDetection>& in, Detections<RobotPose>& out) const {
            solver_.estimate(in, out, 1, minimize);
        }

    private:
        struct Callback : cv::LMSolver::Callback {
            explicit Callback(const GyroPoseProblem& p) : problem(p) {}

            bool compute(cv::InputArray x, cv::OutputArray errors, cv::OutputArray jacobian) const override {
                cv::Mat e(problem.error_count(), 1, CV_64F), j(problem.error_count(), 6, CV_64F);
                int row = 0;
                const bool in_front = problem.for_each_error(
                    GyroPoseProblem::Unknowns(x.getMat().ptr<double>()), [&](double error, const cv::Matx61d& by_unknown) {
                        e.at<double>(row) = error;
                        std::copy_n(by_unknown.val, 6, j.ptr<double>(row++));
                    });
                if (!in_front) {  // a very bad try, so that the solver takes a smaller step
                    e.setTo(1e6);
                    j.setTo(0);
                }
                e.copyTo(errors);
                if (jacobian.needed()) j.copyTo(jacobian);
                return true;
            }

            const GyroPoseProblem& problem;
        };

        static void minimize(const GyroPoseProblem& problem, GyroPoseProblem::Unknowns& x) {
            // From a bad start the solver can keep taking tiny steps, because a full step looks worse at first. Taking
            // that full step anyway and starting again helps. If it still isn't done after a few tries, its answer can be
            // a metre off, so there is no solution.
            constexpr int kMaxIterations = 15, kMaxRuns = 6;
            const auto solver = cv::LMSolver::create(cv::makePtr<Callback>(problem), kMaxIterations);
            for (int run = 0; run < kMaxRuns; ++run) {
                cv::Mat unknowns(x, true);
                // The number of iterations is negative when it ran out of them.
                const bool done = std::abs(solver->run(unknowns)) < kMaxIterations;
                x = GyroPoseProblem::Unknowns(unknowns.ptr<double>());
                if (done) return;
                const GyroPoseProblem::Normal n = problem.normal(x);
                x -= n.information.solve(n.gradient, cv::DECOMP_CHOLESKY);
            }
            x = GyroPoseProblem::Unknowns::all(std::numeric_limits<double>::quiet_NaN());
        }

        GyroPoseSolver solver_;
    };

}  // namespace mosaic::estimate
