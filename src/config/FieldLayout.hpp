#pragma once

#include "config/RuntimeConfig.hpp"
#include "types/Transform.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/persistence.hpp>

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

namespace mosaic::config {

    struct FieldConfig {
        std::string layout;  // path of the map, relative to the folder of runtime.yaml
    };

    inline void read_config(const Section& s, FieldConfig& c) { s.required("layout", c.layout); }

    // Where every AprilTag is on the field, in WPILib's frame: origin at the blue alliance's corner, metres, a tag's
    // +X points out of its face.
    //
    // Reads WPILib's own JSON format ("tags" and "field") and uses the poses as they are. Maps in another format or with
    // another origin have to be converted first.
    struct FieldLayout {
        double length = 0, width = 0;
        std::map<int, Transform> field_from_tag;

        static FieldLayout load(const RuntimeConfig& runtime) {
            return load(runtime.resolve(runtime.get_section<FieldConfig>("field").layout));
        }

        static FieldLayout load(const std::string& path) {
            cv::FileStorage file;
            try {
                file.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
            } catch (const cv::Exception& e) {
                throw std::runtime_error("field layout: cannot parse " + path + ": " + e.err);
            }
            if (!file.isOpened()) throw std::runtime_error("field layout: cannot open " + path);
            const auto check = [&](bool ok, const std::string& message) {
                if (!ok) throw std::runtime_error("field layout: " + path + ": " + message);
            };
            const auto child = [&](const cv::FileNode& node, const char* key) {
                check(node.isMap() && !node[key].empty(), std::string("missing '") + key + "'");
                return node[key];
            };
            const auto number = [&](const cv::FileNode& node, const char* key) {
                const cv::FileNode n = child(node, key);
                check(n.isInt() || n.isReal(), std::string("'") + key + "' must be a number");
                return static_cast<double>(n);
            };

            const cv::FileNode root = file.root();
            const cv::FileNode size = child(root, "field"), tags = child(root, "tags");
            check(tags.isSeq(), "the tags must be a list");

            FieldLayout layout{.length = number(size, "length"), .width = number(size, "width"), .field_from_tag = {}};
            for (const cv::FileNode& tag : tags) {
                const int id = static_cast<int>(number(tag, "ID"));
                const std::string name = "tag " + std::to_string(id);
                const cv::FileNode pose = child(tag, "pose"), t = child(pose, "translation"),
                                   q = child(child(pose, "rotation"), "quaternion");
                cv::Vec4d wxyz(number(q, "W"), number(q, "X"), number(q, "Y"), number(q, "Z"));
                const double norm = cv::norm(wxyz);
                check(std::abs(norm - 1) < 0.01, name + ": the quaternion must have length 1");
                wxyz *= 1 / norm;
                const Transform field_from_tag{rotation(wxyz), {number(t, "x"), number(t, "y"), number(t, "z")}};

                // Catches files with another origin, which would otherwise give believable but wrong poses.
                constexpr double kMargin = 0.5;
                const cv::Vec3d& p = field_from_tag.translation;
                check(p[0] > -kMargin && p[0] < layout.length + kMargin && p[1] > -kMargin &&
                          p[1] < layout.width + kMargin,
                      name + " is outside the field, is the origin right?");
                check(layout.field_from_tag.emplace(id, field_from_tag).second, name + " is listed twice");
            }
            check(!layout.field_from_tag.empty(), "there are no tags in it");
            return layout;
        }

    private:
        static cv::Matx33d rotation(const cv::Vec4d& q) {
            const double w = q[0], x = q[1], y = q[2], z = q[3];
            return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
        }
    };

}  // namespace mosaic::config
