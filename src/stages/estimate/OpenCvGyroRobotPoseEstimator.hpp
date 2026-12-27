#pragma once

#include "stages/estimate/GyroPoseSolver.hpp"

#include <opencv2/calib3d.hpp>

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
                cv::Mat e, j;
                problem.evaluate(GyroPoseProblem::Unknowns(x.getMat().ptr<double>()), e, j);
                e.copyTo(errors);
                if (jacobian.needed()) j.copyTo(jacobian);
                return true;
            }

            const GyroPoseProblem& problem;
        };

        static void minimize(const GyroPoseProblem& problem, GyroPoseProblem::Unknowns& x) {
            constexpr int kMaxIterations = 20;
            cv::Mat unknowns(x, true);
            cv::LMSolver::create(cv::makePtr<Callback>(problem), kMaxIterations)->run(unknowns);
            x = GyroPoseProblem::Unknowns(unknowns.ptr<double>());
        }

        GyroPoseSolver solver_;
    };

}  // namespace mosaic::estimate
