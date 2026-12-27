#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>

namespace mosaic::network {

    // The robot's recent headings, to look up the one at the moment a picture was taken. In radians; full turns don't
    // matter. Not thread-safe.
    class HeadingHistory {
    public:
        using Time = std::chrono::steady_clock::time_point;

        // `max_gap`: how far apart two samples may be to believe a value between them, and how far past the newest
        // one a value may be predicted.
        explicit HeadingHistory(std::chrono::steady_clock::duration max_gap) : max_gap_(max_gap) {}

        void add(Time time, double heading) {
            if (!std::isfinite(heading)) return;
            // The clocks are synchronized again from time to time, so time may step back a little. The latest counts.
            while (size_ > 0 && newest(0).time >= time) {
                next_ = (next_ + kCapacity - 1) % kCapacity;
                --size_;
            }
            samples_[next_] = {time, heading};
            next_ = (next_ + 1) % kCapacity;
            if (size_ < kCapacity) ++size_;
        }

        // Nothing if there are no samples close enough to `time`.
        std::optional<double> at(Time time) const {
            if (size_ == 0) return std::nullopt;
            if (time >= newest(0).time) return predict(time);
            for (std::size_t i = 1; i < size_; ++i) {
                const Sample &before = newest(i), &after = newest(i - 1);
                if (time < before.time) continue;
                if (after.time - before.time > max_gap_) return std::nullopt;
                return before.heading + rate(before, after) * seconds(time - before.time);
            }
            return std::nullopt;
        }

    private:
        struct Sample {
            Time time;
            double heading = 0;
        };
        static constexpr std::size_t kCapacity = 512;  // 2 s at 250 Hz

        static double seconds(std::chrono::steady_clock::duration d) { return std::chrono::duration<double>(d).count(); }

        // Radians per second, the short way around.
        static double rate(const Sample& a, const Sample& b) {
            return std::remainder(b.heading - a.heading, 2 * std::numbers::pi) / seconds(b.time - a.time);
        }

        // A picture is often newer than the last heading that has arrived. Assumes the robot keeps turning as fast as
        // it did. The speed is measured over at least kBaseline, or a little jitter in the times would matter a lot.
        std::optional<double> predict(Time time) const {
            constexpr std::chrono::milliseconds kBaseline{15};
            const Sample& last = newest(0);
            if (time - last.time > max_gap_) return std::nullopt;
            for (std::size_t i = 1; i < size_ && last.time - newest(i).time <= max_gap_; ++i)
                if (last.time - newest(i).time >= kBaseline)
                    return last.heading + rate(newest(i), last) * seconds(time - last.time);
            return time == last.time ? std::optional(last.heading) : std::nullopt;
        }

        const Sample& newest(std::size_t i) const { return samples_[(next_ + kCapacity - 1 - i) % kCapacity]; }

        std::chrono::steady_clock::duration max_gap_;
        std::array<Sample, kCapacity> samples_;
        std::size_t next_ = 0, size_ = 0;
    };

}  // namespace mosaic::network
