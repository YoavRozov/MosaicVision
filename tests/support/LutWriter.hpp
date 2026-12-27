#pragma once

#include "stages/estimate/LutTable.hpp"
#include "support/TagScene.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

namespace mosaic::test {

    // Robot poses that a small test table covers, in the table's grid steps of 5 cm and 1 degree.
    struct LutRegion {
        int x_begin, x_end, y_begin, y_end;
        int heading_begin, heading_end;  // 0 to 360
    };

    // Writes a table like the Pose-Estimation-LUT project does, but only for a part of the field.
    inline void write_lut(const std::string& path, int tag_id, int partner_id, const LutRegion& region,
                          const config::CameraSetup& camera, const config::FieldLayout& field) {
        constexpr double kStep = 0.05;
        estimate::LutHeader h{};
        std::memcpy(h.magic, "VVLUT", 5);
        h.version = 1;
        h.tag_id = static_cast<std::uint32_t>(tag_id);
        h.partner_id = static_cast<std::uint32_t>(partner_id);
        h.n_theta = 360;
        h.xy_resolution = kStep;
        h.theta_resolution_deg = 1;
        h.field_length = field.length;
        h.field_width = field.width;
        h.corner_scale = 65535.0 / 1280;
        h.corner_offset = 0.5;
        h.fx = camera.intrinsics.fx;
        h.fy = camera.intrinsics.fy;
        h.cx = camera.intrinsics.cx;
        h.cy = camera.intrinsics.cy;
        h.image_width = 1280;
        h.image_height = 720;
        const Transform mount = camera.mount.robot_from_camera();
        const auto q = estimate::to_robot_pose({mount, cv::Matx66d::zeros()}, 1, 0, 0);  // for its quaternion
        const double values[7] = {mount.translation[0], mount.translation[1], mount.translation[2], q.qx, q.qy, q.qz, q.qw};
        std::memcpy(h.robot_from_camera, values, sizeof(values));

        config::FieldLayout only_tag = field;
        std::erase_if(only_tag.field_from_tag, [&](const auto& t) { return t.first != tag_id; });
        config::CameraSetup ideal = camera;
        ideal.intrinsics.distortion.clear();

        std::vector<std::uint32_t> theta_start{0}, run_start{0};
        std::vector<std::uint16_t> run_x, run_y, corners;
        std::uint32_t entries = 0;
        for (int theta = 0; theta < 360; ++theta) {
            for (int x = region.x_begin; theta >= region.heading_begin && theta < region.heading_end && x < region.x_end; ++x) {
                bool in_run = false;
                for (int y = region.y_begin; y < region.y_end; ++y) {
                    const Transform robot{rotation_from_degrees(0, 0, theta), {x * kStep, y * kStep, 0}};
                    const auto seen = look_at_field(robot, ideal, only_tag);
                    if (seen.items.empty()) {
                        in_run = false;
                        continue;
                    }
                    if (!in_run) {
                        run_x.push_back(static_cast<std::uint16_t>(x));
                        run_y.push_back(static_cast<std::uint16_t>(y));
                        run_start.push_back(entries);
                        in_run = true;
                    }
                    for (const double c : seen.items[0].corners)
                        corners.push_back(static_cast<std::uint16_t>(std::lround((c + 0.5) * h.corner_scale)));
                    run_start.back() = ++entries;
                }
            }
            theta_start.push_back(static_cast<std::uint32_t>(run_x.size()));
        }
        h.n_runs = static_cast<std::uint32_t>(run_x.size());
        h.n_entries = entries;

        std::ofstream file(path, std::ios::binary);
        const auto write = [&](const auto& v) {
            file.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
        };
        file.write(reinterpret_cast<const char*>(&h), sizeof(h));
        write(theta_start);
        write(run_start);
        write(run_x);
        write(run_y);
        write(corners);
    }

}  // namespace mosaic::test
