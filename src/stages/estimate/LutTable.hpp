#pragma once

#include <opencv2/core.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mosaic::estimate {

    // The first 256 bytes of a file. Must match HEADER in lut_format.py of the Pose-Estimation-LUT project.
    struct LutHeader {
        char magic[8];
        std::uint32_t version, tag_id, n_entries, n_runs, n_theta;
        std::uint32_t partner_id;  // the tag that uses this table turned by 180 degrees, 0 = none
        double x_min, y_min, xy_resolution, theta_resolution_deg;
        double field_length, field_width;
        double corner_scale, corner_offset;
        double fx, fy, cx, cy;
        std::uint32_t image_width, image_height;
        double robot_from_camera[7];  // x, y, z, qx, qy, qz, qw; the camera in WPILib's axes
        char field_layout[64];
    };
    static_assert(sizeof(LutHeader) == 256 && std::endian::native == std::endian::little);

    // One tag's lookup table: the pixels where a camera without lens distortion sees the tag's corners, for every robot
    // pose on a grid. Made by the Pose-Estimation-LUT project; lut_format.py there describes the file.
    //
    // The file is mapped into memory instead of read, so programs share it and it can leave memory when it isn't used.
    class LutTable {
    public:
        // A place on the grid.
        struct Cell {
            std::uint32_t theta = 0;
            std::int64_t x = 0, y = 0;
            bool operator==(const Cell&) const = default;
        };
        struct Pose {
            double x = 0, y = 0, heading = 0;  // metres and radians
        };
        struct Match {
            Cell cell;
            double error_px = 0;  // RMS distance per corner
        };
        using Pixels = cv::Vec<double, 8>;  // x0, y0, ... in the order of TagDetection::corners

        // What the camera sees near a cell: pixels + by_pose * (change of x, y and heading).
        struct Linearized {
            Pose pose;
            Pixels pixels;
            cv::Matx<double, 8, 3> by_pose;
        };

        explicit LutTable(const std::string& path) : path_(path) {
            const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (file < 0) throw std::runtime_error("lookup table: cannot open " + path);
            struct stat info {};
            void* data = MAP_FAILED;
            if (::fstat(file, &info) == 0 && info.st_size > 0) {
                size_ = static_cast<std::size_t>(info.st_size);
                data = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, file, 0);
            }
            ::close(file);
            check(data != MAP_FAILED, "cannot be mapped into memory");
            data_ = static_cast<const std::byte*>(data);
            try {
                parse();
            } catch (...) {
                unmap();
                throw;
            }
            ::madvise(data, size_, MADV_WILLNEED);  // starts loading it, so the first pictures don't wait for the disk
        }
        ~LutTable() { unmap(); }
        LutTable(LutTable&& other) noexcept { *this = std::move(other); }
        LutTable& operator=(LutTable&& other) noexcept {
            std::swap(path_, other.path_);
            std::swap(data_, other.data_);
            std::swap(size_, other.size_);
            std::swap(header_, other.header_);
            std::swap(theta_start_, other.theta_start_);
            std::swap(run_start_, other.run_start_);
            std::swap(run_x_, other.run_x_);
            std::swap(run_y_, other.run_y_);
            std::swap(corners_, other.corners_);
            return *this;
        }

        const LutHeader& header() const { return header_; }
        const std::string& path() const { return path_; }

        Pose pose(const Cell& c) const {
            return {header_.x_min + static_cast<double>(c.x) * header_.xy_resolution,
                    header_.y_min + static_cast<double>(c.y) * header_.xy_resolution, c.theta * theta_step()};
        }

        // The cell closest to a pose. It may be outside the table.
        Cell cell_at(const Pose& p) const {
            const auto n = static_cast<std::int64_t>(header_.n_theta);
            const auto theta = std::llround(std::remainder(p.heading, 2 * std::numbers::pi) / theta_step());
            return {static_cast<std::uint32_t>((theta % n + n) % n),
                    std::llround((p.x - header_.x_min) / header_.xy_resolution),
                    std::llround((p.y - header_.y_min) / header_.xy_resolution)};
        }

        // The entry whose corners are nearest to `pixels`, among those within `window` of `heading` (radians). Gives the
        // same result as lookup.py. Nothing if the table has no such entry.
        std::optional<Match> nearest(const Pixels& pixels, double heading, double window) const {
            std::array<float, 8> wanted;  // in the table's units
            for (int i = 0; i < 8; ++i)
                wanted[i] = static_cast<float>((pixels[i] + header_.corner_offset) * header_.corner_scale);
            float least = std::numeric_limits<float>::infinity();
            Cell best;
            for (std::uint32_t theta = 0; theta < header_.n_theta; ++theta) {
                if (std::abs(std::remainder(theta * theta_step() - heading, 2 * std::numbers::pi)) > window + 1e-6) continue;
                for (std::uint32_t r = theta_start_[theta]; r < theta_start_[theta + 1]; ++r) {
                    for (std::uint32_t e = run_start_[r]; e < run_start_[r + 1]; ++e) {
                        const std::uint16_t* c = &corners_[8 * std::size_t{e}];
                        float sum = 0;
                        for (int i = 0; i < 8; ++i) {
                            const float d = static_cast<float>(c[i]) - wanted[i];
                            sum += d * d;
                        }
                        if (sum < least) {
                            least = sum;
                            best = {theta, run_x_[r], std::int64_t{run_y_[r]} + (e - run_start_[r])};
                        }
                    }
                }
            }
            if (!std::isfinite(least)) return std::nullopt;
            return Match{best, std::sqrt(least) / header_.corner_scale / 2};
        }

        // The stored corners of a cell, or nothing if the tag can't be seen from there.
        std::optional<Pixels> pixels(const Cell& c) const {
            if (c.theta >= header_.n_theta) return std::nullopt;
            // The last run that starts at or before the cell; runs are sorted by x, then y.
            std::uint32_t low = theta_start_[c.theta], high = theta_start_[c.theta + 1];
            const std::uint32_t first = low;
            while (low < high) {
                const std::uint32_t middle = low + (high - low) / 2;
                if (run_x_[middle] < c.x || (run_x_[middle] == c.x && run_y_[middle] <= c.y)) low = middle + 1;
                else high = middle;
            }
            if (low == first) return std::nullopt;
            const std::uint32_t run = low - 1;
            const std::int64_t offset = c.y - run_y_[run];
            if (run_x_[run] != c.x || offset >= run_start_[run + 1] - run_start_[run]) return std::nullopt;
            const std::size_t entry = run_start_[run] + static_cast<std::size_t>(offset);
            Pixels out;
            for (int i = 0; i < 8; ++i)
                out[i] = corners_[8 * entry + i] / header_.corner_scale - header_.corner_offset;
            return out;
        }

        // From the cell and its neighbours. Nothing if there aren't enough of them, at the edge of what can be seen.
        std::optional<Linearized> linearize(const Cell& c) const {
            const auto centre = pixels(c);
            if (!centre) return std::nullopt;
            Linearized out{pose(c), *centre, {}};
            const std::uint32_t n = header_.n_theta;
            const std::array<std::pair<Cell, Cell>, 3> neighbours{{{{c.theta, c.x - 1, c.y}, {c.theta, c.x + 1, c.y}},
                                                                  {{c.theta, c.x, c.y - 1}, {c.theta, c.x, c.y + 1}},
                                                                  {{(c.theta + n - 1) % n, c.x, c.y},
                                                                   {(c.theta + 1) % n, c.x, c.y}}}};
            for (int axis = 0; axis < 3; ++axis) {
                const auto before = pixels(neighbours[axis].first), after = pixels(neighbours[axis].second);
                if (!before && !after) return std::nullopt;
                const double step = (axis == 2 ? theta_step() : header_.xy_resolution) * (before && after ? 2 : 1);
                const Pixels change = after.value_or(*centre) - before.value_or(*centre);
                for (int i = 0; i < 8; ++i) out.by_pose(i, axis) = change[i] / step;
            }
            return out;
        }

        // About `count` cells, spread over the whole table.
        std::vector<Cell> samples(std::uint32_t count) const {
            std::vector<Cell> out;
            const std::uint32_t step = std::max(header_.n_runs / count, 1u);
            for (std::uint32_t theta = 0; theta < header_.n_theta; ++theta)
                for (std::uint32_t r = theta_start_[theta]; r < theta_start_[theta + 1]; ++r)
                    if (r % step == 0 && run_start_[r + 1] > run_start_[r]) out.push_back({theta, run_x_[r], run_y_[r]});
            return out;
        }

    private:
        double theta_step() const { return header_.theta_resolution_deg * std::numbers::pi / 180; }

        void check(bool ok, const std::string& message) const {
            if (!ok) throw std::runtime_error("lookup table: " + path_ + ": " + message);
        }

        template <typename T>
        std::span<const T> take(std::size_t& position, std::size_t count) const {
            check(count <= (size_ - position) / sizeof(T), "is cut off");
            const std::span out(reinterpret_cast<const T*>(data_ + position), count);
            position += count * sizeof(T);
            return out;
        }

        // Also checks the index, so that a damaged file can't make a search read outside the file.
        void parse() {
            constexpr char kMagic[8] = "VVLUT";
            constexpr std::uint32_t kVersion = 1;
            check(size_ >= sizeof(header_), "is not a lookup table");
            std::memcpy(&header_, data_, sizeof(header_));
            check(std::memcmp(header_.magic, kMagic, sizeof(kMagic)) == 0, "is not a lookup table");
            check(header_.version == kVersion, "has format version " + std::to_string(header_.version) + ", expected " +
                                                   std::to_string(kVersion));
            check(header_.xy_resolution > 0 && header_.theta_resolution_deg > 0 && header_.corner_scale > 0 && header_.n_theta > 0 &&
                      std::abs(header_.n_theta * header_.theta_resolution_deg - 360) < 1e-6,
                  "has a damaged header");
            std::size_t position = sizeof(header_);
            theta_start_ = take<std::uint32_t>(position, std::size_t{header_.n_theta} + 1);
            run_start_ = take<std::uint32_t>(position, std::size_t{header_.n_runs} + 1);
            run_x_ = take<std::uint16_t>(position, header_.n_runs);
            run_y_ = take<std::uint16_t>(position, header_.n_runs);
            corners_ = take<std::uint16_t>(position, std::size_t{header_.n_entries} * 8);
            check(position == size_, "is longer than expected");
            check(std::ranges::is_sorted(theta_start_) && theta_start_.back() == header_.n_runs &&
                      std::ranges::is_sorted(run_start_) && run_start_.back() == header_.n_entries,
                  "has a damaged index");
        }

        void unmap() {
            if (data_) ::munmap(const_cast<std::byte*>(data_), size_);
            data_ = nullptr;
        }

        std::string path_;
        const std::byte* data_ = nullptr;
        std::size_t size_ = 0;
        LutHeader header_{};
        std::span<const std::uint32_t> theta_start_, run_start_;
        std::span<const std::uint16_t> run_x_, run_y_, corners_;
    };

}  // namespace mosaic::estimate
