#pragma once

#include "stages/estimate/SingleTagEstimatorConfig.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <utility>

namespace mosaic::estimate {

    // Camera-relative pose of every tag, from OpenCV alone: takes the better of the two planar (IPPE) solutions
    // and polishes it with Levenberg-Marquardt.
    //
    // The std devs describe that one solution. They do NOT include the risk that the other one is the true pose,
    // so check `ambiguity` (NapaSingleTagEstimator's std devs do include it).
    class OpenCvSingleTagEstimator {
    public:
        OpenCvSingleTagEstimator(config::CameraIntrinsics camera, const SingleTagEstimatorConfig& config)
            : camera_(std::move(camera)), cfg_(config), object_(object_points(config.tag_size_m)) {}

        void estimate(const Detections<TagDetection>& in, Detections<TagPose>& out) const {
            out.restart_from(in);
            for (const TagDetection& tag : in.items) {
                const ImagePoints image = image_points(tag);
                auto candidates = planar_candidates(object_, image, camera_, cfg_.corner_noise_px);
                if (candidates.empty()) continue;
                refine(candidates[0], image);
                const Candidate& best = candidates[0];
                if (best.fit.rms_px() > cfg_.max_reprojection_error_px || !best.fit.covariance_valid) continue;
                out.items.push_back(
                    to_tag_pose(tag.id, best.pose, best.fit.covariance, best.fit.rms_px(), ambiguity(candidates)));
            }
        }

    private:
        void refine(Candidate& candidate, const ImagePoints& image) const {
            Candidate refined;
            cv::Vec3d rvec, tvec = candidate.pose.translation;
            cv::Rodrigues(candidate.pose.rotation, rvec);
            cv::solvePnPRefineLM(object_, image, camera_.matrix(), camera_.distortion, rvec, tvec);
            cv::Rodrigues(rvec, refined.pose.rotation);
            refined.pose.translation = tvec;
            refined.fit = fit_reprojection(refined.pose, object_, image, camera_, cfg_.corner_noise_px);
            if (tvec[2] > 0 && refined.fit.squared_error_px2 < candidate.fit.squared_error_px2) candidate = refined;
        }

        config::CameraIntrinsics camera_;
        SingleTagEstimatorConfig cfg_;
        ObjectPoints object_;
    };

}  // namespace mosaic::estimate
