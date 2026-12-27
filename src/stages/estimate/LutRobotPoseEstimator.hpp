#pragma once

#include "stages/estimate/GyroPoseSolver.hpp"
#include "stages/estimate/LutTable.hpp"
#include "stages/estimate/TagGeometry.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mosaic::estimate {

    // `height_std_m` has no effect here: the tables only have robots that are exactly on the floor.
    struct LutRobotPoseEstimatorConfig : GyroRobotPoseEstimatorConfig {
        std::string tables;             // folder with this camera's tag_<id>.lut files
        double heading_window_deg = 2;  // how far from the gyro's heading to search
    };

    inline void read_config(const config::Section& s, LutRobotPoseEstimatorConfig& c) {
        read_config(s, static_cast<GyroRobotPoseEstimatorConfig&>(c));
        s.required_path("tables", c.tables);
        s.optional("heading_window_deg", c.heading_window_deg);
        s.check(c.heading_window_deg > 0, "heading_window_deg must be positive");
        s.check(c.heading_std_deg > 0 && c.tilt_std_deg > 0, "heading_std_deg and tilt_std_deg must be positive");
    }

    // The robot's pose on the field from lookup tables, made for this camera by the Pose-Estimation-LUT project, and the
    // gyro's heading. The robot is assumed to stand on the floor.
    //
    //  1. For each tag, find the table entry whose corners are nearest to the measured ones, near the gyro's heading.
    //  2. The entries are 5 cm and 1 degree apart, and the robot is somewhere in between. Their neighbours tell how the
    //     corners move with the robot, so interpolate: find the pose that explains the corners of all tags best, together
    //     with the heading, and with a slight lean of the robot (which shifts the picture by many pixels).
    //  3. Look up the entries nearest to that pose and repeat.
    //
    // Tags that don't fit on their own are skipped, for example those further away than the tables go.
    // The pixel error is only checked after interpolating. Before, even a correct match can be off by 20 pixels.
    class LutRobotPoseEstimator {
    public:
        // Throws if a table was made for another camera, mount, tag size or map: that would give believable wrong poses.
        LutRobotPoseEstimator(const config::CameraSetup& camera, const config::FieldLayout& field,
                              const LutRobotPoseEstimatorConfig& config, HeadingLookup heading)
            : camera_(camera.intrinsics), camera_from_robot_(camera_from_robot(camera.mount).rotation),
              mount_(camera.mount.x, camera.mount.y, camera.mount.z), cfg_(config),
              heading_(std::move(heading)) {
            if (!std::filesystem::is_directory(cfg_.tables))
                throw std::runtime_error("lookup tables: there is no folder " + cfg_.tables);
            for (const auto& file : std::filesystem::directory_iterator(cfg_.tables)) {
                if (file.path().extension() != ".lut") continue;
                tables_.push_back(LutTable(file.path().string()));
                check(tables_.back(), camera, field);
            }
            if (tables_.empty()) throw std::runtime_error("lookup tables: no .lut files in " + cfg_.tables);
            for (std::size_t i = 0; i < tables_.size(); ++i) {
                const LutHeader& h = tables_[i].header();
                add_source(static_cast<int>(h.tag_id), {i, false});
                if (h.partner_id != 0) add_source(static_cast<int>(h.partner_id), {i, true});
            }
        }

        // Publishes one pose, or none if there are no usable tags, no heading, or if they contradict each other.
        void estimate(const Detections<TagDetection>& in, Detections<RobotPose>& out) const {
            out.restart_from(in);
            std::vector<Tag> tags = usable_tags(in);
            if (tags.empty()) return;
            const std::optional<double> heading = heading_(in.timestamp);
            if (!heading) return;

            const double window = cfg_.heading_window_deg * std::numbers::pi / 180;
            std::erase_if(tags, [&](Tag& tag) {
                const auto match = tag.table->nearest(tag.pixels, *heading + (tag.turned ? std::numbers::pi : 0), window);
                const auto near = match ? tag.table->linearize(match->cell) : std::nullopt;
                if (!near) return true;
                continue_from(tag, match->cell, *near);
                // A tag that is out of the table's range still has a nearest entry, but a useless one.
                return !fits(solve({tag}, *heading));
            });
            if (tags.empty()) return;

            std::optional<Solution> best = solve(tags, *heading);
            while (!fits(best) && tags.size() > 2) {
                // Leave out the tag without which the others agree best.
                best.reset();
                std::size_t dropped = 0;
                for (std::size_t i = 0; i < tags.size(); ++i) {
                    std::vector<Tag> rest = tags;
                    rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(i));
                    const auto candidate = solve(rest, *heading);
                    if (candidate && (!best || candidate->rms_px < best->rms_px)) {
                        best = candidate;
                        dropped = i;
                    }
                }
                tags.erase(tags.begin() + static_cast<std::ptrdiff_t>(dropped));
            }
            if (fits(best)) out.items.push_back(to_pose(*best, tags.size()));
        }

    private:
        struct Source {
            std::size_t table;
            bool turned;  // the table is for the tag on the opposite side of the field, 180 degrees around its centre
        };
        struct Tag {
            const LutTable* table;
            bool turned;
            LutTable::Pixels pixels;  // measured, without lens distortion
            cv::Matx<double, 8, 3> by_turn{}, by_shift{};  // of the camera, along and around the robot's axes
            LutTable::Cell cell{};
            LutTable::Linearized near{};
            cv::Matx<double, 8, 2> by_lean{};
        };
        // x, y, heading, and the robot's lean around its own x and y axes. In metres and radians.
        using Unknowns = cv::Vec<double, 5>;
        struct Solution {
            Unknowns pose;
            cv::Matx<double, 5, 5> covariance;
            double rms_px = 0, worst_tag_rms_px = 0;
        };

        static constexpr double kMaxSigmas = 5;  // beyond this, the tags contradict the gyro

        bool fits(const std::optional<Solution>& s) const {
            return s && s->worst_tag_rms_px <= cfg_.max_reprojection_error_px;
        }

        // Without ids that have no table, and those seen twice: there is no telling which one is real.
        std::vector<Tag> usable_tags(const Detections<TagDetection>& in) const {
            std::vector<Tag> tags;
            for (const TagDetection& seen : in.items) {
                const auto source = sources_.find(seen.id);
                const auto times_seen = std::ranges::count(in.items, seen.id, &TagDetection::id);
                const bool finite = std::ranges::all_of(seen.corners, [](double c) { return std::isfinite(c); });
                if (source == sources_.end() || times_seen > 1 || !finite) continue;

                Tag tag{.table = &tables_[source->second.table], .turned = source->second.turned, .pixels = {}};
                ImagePoints corners, rays;
                for (int i = 0; i < 4; ++i) corners.emplace_back(seen.corners[2 * i], seen.corners[2 * i + 1]);
                cv::undistortPoints(corners, rays, camera_.matrix(), camera_.distortion);
                // The tag's distance, roughly, from the height of its two upright edges. Good enough for by_shift.
                const double height = (cv::norm(rays[0] - rays[3]) + cv::norm(rays[1] - rays[2])) / 2;
                for (int i = 0; i < 4; ++i) {
                    tag.pixels[2 * i] = camera_.fx * rays[i].x + camera_.cx;
                    tag.pixels[2 * i + 1] = camera_.fy * rays[i].y + camera_.cy;
                    const cv::Vec3d ray(rays[i].x, rays[i].y, 1);
                    for (int axis = 0; axis < 3; ++axis) {
                        // When the camera turns or shifts, everything it sees goes the other way.
                        const cv::Vec3d a(camera_from_robot_.col(axis).val);
                        const cv::Vec3d turned = ray.cross(a), shifted = -height / cfg_.tag_size_m * a;
                        for (const auto& [moved, by] : {std::pair{turned, &tag.by_turn}, std::pair{shifted, &tag.by_shift}}) {
                            (*by)(2 * i, axis) = camera_.fx * (moved[0] - ray[0] * moved[2]);
                            (*by)(2 * i + 1, axis) = camera_.fy * (moved[1] - ray[1] * moved[2]);
                        }
                    }
                }
                tags.push_back(tag);
            }
            return tags;
        }

        void continue_from(Tag& tag, const LutTable::Cell& cell, const LutTable::Linearized& near) const {
            tag.cell = cell;
            tag.near = near;
            // The robot leans around a point on the floor, so its camera turns and also shifts: by lean x mount.
            const cv::Matx32d shift(0, mount_[2], -mount_[2], 0, mount_[1], -mount_[0]);
            tag.by_lean = tag.by_turn.get_minor<8, 2>(0, 0) + tag.by_shift * shift;
        }

        // Between the real field and the side that the table was made for. Works in both directions.
        static LutTable::Pose turned(const LutTable& table, const LutTable::Pose& p) {
            return {table.header().field_length - p.x, table.header().field_width - p.y, p.heading + std::numbers::pi};
        }

        // Measured minus expected pixels at `pose`.
        static LutTable::Pixels errors(const Tag& tag, const Unknowns& pose) {
            LutTable::Pose p{pose[0], pose[1], pose[2]};
            if (tag.turned) p = turned(*tag.table, p);
            const LutTable::Pose& at = tag.near.pose;
            const cv::Vec3d change(p.x - at.x, p.y - at.y, std::remainder(p.heading - at.heading, 2 * std::numbers::pi));
            const cv::Vec2d lean(pose[3], pose[4]);
            const cv::Matx<double, 8, 1> expected =
                cv::Matx<double, 8, 1>(tag.near.pixels) + tag.near.by_pose * change + tag.by_lean * lean;
            return tag.pixels - LutTable::Pixels(expected.val);
        }

        std::optional<Solution> solve(std::vector<Tag> tags, double heading) const {
            constexpr int kMaxIterations = 5;
            constexpr double kDegree = std::numbers::pi / 180;
            const double by_corner = 1 / (cfg_.corner_noise_px * cfg_.corner_noise_px);
            const double by_heading = 1 / std::pow(cfg_.heading_std_deg * kDegree, 2);
            const double by_lean = 1 / std::pow(cfg_.tilt_std_deg * kDegree, 2);

            const LutTable::Pose& first = tags[0].near.pose;
            const LutTable::Pose start = tags[0].turned ? turned(*tags[0].table, first) : first;
            Solution s{.pose = {start.x, start.y, heading, 0, 0}, .covariance = {}};
            for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
                // Least squares. Linear, so one step solves it.
                cv::Matx<double, 5, 5> information = cv::Matx<double, 5, 5>::zeros();
                information(2, 2) = by_heading;
                information(3, 3) = information(4, 4) = by_lean;
                cv::Matx<double, 5, 1> gradient(0, 0, by_heading * (heading - s.pose[2]), -by_lean * s.pose[3],
                                                -by_lean * s.pose[4]);
                for (const Tag& tag : tags) {
                    cv::Matx<double, 8, 5> j;
                    for (int row = 0; row < 8; ++row) {
                        for (int i = 0; i < 2; ++i) {
                            j(row, i) = (tag.turned ? -1 : 1) * tag.near.by_pose(row, i);
                            j(row, 3 + i) = tag.by_lean(row, i);
                        }
                        j(row, 2) = tag.near.by_pose(row, 2);
                    }
                    information += by_corner * (j.t() * j);
                    gradient += by_corner * (j.t() * cv::Matx<double, 8, 1>(errors(tag, s.pose).val));
                }
                bool ok = false;
                s.covariance = information.inv(cv::DECOMP_CHOLESKY, &ok);
                if (!ok || !cv::checkRange(s.covariance)) return std::nullopt;
                const cv::Matx<double, 5, 1> step = s.covariance * gradient;
                s.pose += Unknowns(step.val);

                // Continue from the entries around the new pose. Where the table has none, keep the old ones.
                bool moved = false;
                for (Tag& tag : tags) {
                    LutTable::Pose p{s.pose[0], s.pose[1], s.pose[2]};
                    if (tag.turned) p = turned(*tag.table, p);
                    const LutTable::Cell cell = tag.table->cell_at(p);
                    if (cell == tag.cell) continue;
                    if (const auto near = tag.table->linearize(cell)) {
                        continue_from(tag, cell, *near);
                        moved = true;
                    }
                }
                if (!moved) break;
            }
            if (!plausible(tags, s.pose, heading)) return std::nullopt;

            double sum = 0;
            for (const Tag& tag : tags) {
                const LutTable::Pixels e = errors(tag, s.pose);
                sum += e.dot(e);
                s.worst_tag_rms_px = std::max(s.worst_tag_rms_px, std::sqrt(e.dot(e) / 4));
            }
            s.rms_px = std::sqrt(sum / (4 * static_cast<double>(tags.size())));
            return s;
        }

        bool plausible(const std::vector<Tag>& tags, const Unknowns& pose, double heading) const {
            constexpr double kDegree = std::numbers::pi / 180;
            const double sigmas = std::hypot((pose[2] - heading) / (cfg_.heading_std_deg * kDegree),
                                             std::hypot(pose[3], pose[4]) / (cfg_.tilt_std_deg * kDegree));
            if (!(sigmas < kMaxSigmas)) return false;
            // The table knows nothing about places far from its entries, where the tag is partly outside the picture.
            constexpr double kMaxSteps = 2;
            return std::ranges::all_of(tags, [&](const Tag& tag) {
                LutTable::Pose p{pose[0], pose[1], pose[2]};
                if (tag.turned) p = turned(*tag.table, p);
                const LutHeader& h = tag.table->header();
                const LutTable::Pose& at = tag.near.pose;
                return std::hypot(p.x - at.x, p.y - at.y) < kMaxSteps * h.xy_resolution &&
                       std::abs(std::remainder(p.heading - at.heading, 2 * std::numbers::pi)) <
                           kMaxSteps * h.theta_resolution_deg * kDegree;
            });
        }

        static RobotPose to_pose(const Solution& s, std::size_t tag_count) {
            // The lean is only an auxiliary unknown: report the robot flat on the floor.
            const double half = std::remainder(s.pose[2], 2 * std::numbers::pi) / 2;
            const auto sigma = [&](int i) { return std::sqrt(std::max(s.covariance(i, i), 0.0)); };
            return {.tag_count = static_cast<std::int32_t>(tag_count), .x = s.pose[0], .y = s.pose[1],
                    .qw = std::cos(half), .qz = std::sin(half), .reprojection_error_px = s.rms_px,
                    .std_x = sigma(0), .std_y = sigma(1), .std_rx = sigma(3), .std_ry = sigma(4), .std_rz = sigma(2)};
        }

        void add_source(int tag_id, Source source) {
            if (!sources_.emplace(tag_id, source).second)
                throw std::runtime_error("lookup tables: two tables for tag " + std::to_string(tag_id) + " in " +
                                         cfg_.tables);
        }

        // Compares what the table was made for with our own settings.
        void check(const LutTable& table, const config::CameraSetup& camera, const config::FieldLayout& field) const {
            const LutHeader& h = table.header();
            const auto require = [&](bool ok, const std::string& what) {
                if (!ok)
                    throw std::runtime_error("lookup table: " + table.path() + " was made for another " + what +
                                             " than the one in runtime.yaml. Generate the tables again");
            };
            const auto near = [](double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; };
            const auto& k = camera.intrinsics;
            require(near(h.fx, k.fx, 0.1) && near(h.fy, k.fy, 0.1) && near(h.cx, k.cx, 0.1) && near(h.cy, k.cy, 0.1),
                    "calibration (fx, fy, cx, cy)");

            const double* m = h.robot_from_camera;
            const Transform theirs{rotation_from_quaternion(m[6], m[3], m[4], m[5]), {m[0], m[1], m[2]}};
            const Transform ours = camera.mount.robot_from_camera();
            require(cv::norm(theirs.translation - ours.translation) < 1e-3 &&
                        angle_between(theirs, ours) < 0.05 * std::numbers::pi / 180,
                    "camera mount");

            require(near(h.field_length, field.length, 1e-3) && near(h.field_width, field.width, 1e-3),
                    "field size (the table's map is " + std::string(h.field_layout, strnlen(h.field_layout, 64)) + ")");
            const auto tag = field.field_from_tag.find(static_cast<int>(h.tag_id));
            require(tag != field.field_from_tag.end(), "field map: ours has no tag " + std::to_string(h.tag_id));

            // The header doesn't contain the tag's size and place, so compare some entries with our own calculation.
            const double half = cfg_.tag_size_m / 2;
            constexpr double kMaxError = 0.5;  // pixels
            for (const LutTable::Cell& cell : table.samples(50)) {
                const LutTable::Pose p = table.pose(cell);
                const Transform field_from_robot{rotation_from_degrees(0, 0, p.heading * 180 / std::numbers::pi), {p.x, p.y, 0}};
                const Transform camera_from_tag = (field_from_robot * ours).inverse() * tag->second;
                const LutTable::Pixels stored = table.pixels(cell).value();
                const std::array<cv::Vec3d, 4> corners{{{0, half, -half}, {0, -half, -half}, {0, -half, half}, {0, half, half}}};
                for (int i = 0; i < 4; ++i) {
                    const cv::Vec3d c = camera_from_tag * corners[i];  // +x forward, +y left, +z up
                    require(c[0] > 0 && near(stored[2 * i], k.cx - k.fx * c[1] / c[0], kMaxError) &&
                                near(stored[2 * i + 1], k.cy - k.fy * c[2] / c[0], kMaxError),
                            "tag size or field map");
                }
            }

            if (h.partner_id == 0) return;
            const auto partner = field.field_from_tag.find(static_cast<int>(h.partner_id));
            require(partner != field.field_from_tag.end(), "field map: ours has no tag " + std::to_string(h.partner_id));
            const Transform half_turn{{-1, 0, 0, 0, -1, 0, 0, 0, 1}, {field.length, field.width, 0}};
            const Transform expected = half_turn * tag->second;
            require(cv::norm(expected.translation - partner->second.translation) < 0.01 &&
                        angle_between(expected, partner->second) < 0.1 * std::numbers::pi / 180,
                    "field map: tag " + std::to_string(h.partner_id) + " isn't opposite of tag " + std::to_string(h.tag_id));
        }

        config::CameraIntrinsics camera_;
        cv::Matx33d camera_from_robot_;
        cv::Vec3d mount_;
        LutRobotPoseEstimatorConfig cfg_;
        HeadingLookup heading_;
        std::vector<LutTable> tables_;
        std::map<int, Source> sources_;
    };

}  // namespace mosaic::estimate
