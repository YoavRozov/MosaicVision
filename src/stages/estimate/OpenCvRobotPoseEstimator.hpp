#pragma once

#include "stages/estimate/RobotPoseEstimatorConfig.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <cmath>
#include <optional>
#include <vector>

namespace mosaic::estimate {

    // The robot's pose on the field from all tags in a picture, with OpenCV's solvers: SQPNP for two or more tags,
    // the better of the two planar (IPPE) solutions for one, both polished with Levenberg-Marquardt.
    // Publishes one pose, or none if there are no usable tags.
    //
    // The std devs describe that one solution. They do NOT include the risk that a mirrored one is the true pose, so
    // check `ambiguity` (NapaRobotPoseEstimator's std devs do include it).
    class OpenCvRobotPoseEstimator {
    public:
        OpenCvRobotPoseEstimator(const config::CameraSetup& camera, const config::FieldLayout& field,
                                 const RobotPoseEstimatorConfig& config)
            : camera_(camera.intrinsics), camera_from_robot_(camera_from_robot(camera.mount)), cfg_(config),
              tags_(field, config.tag_size_m) {}

        void estimate(const Detections<TagDetection>& in, Detections<RobotPose>& out) const {
            out.restart_from(in);
            TagView view = tags_.match(in);
            std::optional<Candidate> best;
            double ambiguous = 0;
            if (view.size() == 1) {
                const auto candidates = single_tag_candidates(view, tags_, camera_, cfg_);
                if (candidates.size() > 1) ambiguous = ambiguity(candidates[0], candidates[1]);
                if (!candidates.empty()) best = refined(candidates[0], view, camera_, cfg_.corner_noise_px);
            } else if (view.size() > 1) {
                const auto solve = [&](const TagView& v) { return solve_multi(v); };
                best = solve(view);
                while (!fits(best) && view.size() > 2) best = drop_one_tag(view, solve);
                if (best) ambiguous = mirror_ambiguity(*best, view, camera_, cfg_.corner_noise_px);
            }
            if (!fits(best) || !best->fit.covariance_valid) return;
            out.items.push_back(
                to_robot_pose(robot_solution(best->camera_from_field, best->fit.covariance, camera_from_robot_),
                              view.size(), best->fit.rms_px, ambiguous));
        }

    private:
        bool fits(const std::optional<Candidate>& c) const {
            return c && c->fit.worst_tag_rms_px <= cfg_.max_reprojection_error_px;
        }

        std::optional<Candidate> solve_multi(const TagView& view) const {
            std::vector<Candidate> starts = flat_target_candidates(view, camera_, cfg_.corner_noise_px);
            if (const auto c = multi_tag_candidate(view, camera_, cfg_.corner_noise_px)) starts.push_back(*c);
            std::optional<Candidate> best;
            for (const Candidate& start : starts) {
                const Candidate c = refined(start, view, camera_, cfg_.corner_noise_px);
                if (std::isfinite(c.fit.rms_px) && (!best || c.fit.rms_px < best->fit.rms_px)) best = c;
            }
            return best;
        }

        config::CameraIntrinsics camera_;
        Transform camera_from_robot_;
        RobotPoseEstimatorConfig cfg_;
        FieldTags tags_;
    };

}  // namespace mosaic::estimate
