#pragma once

#include "config/RuntimeConfig.hpp"
#include "stages/publish/StructCodec.hpp"
#include "types/Detections.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace mosaic::publish {

    struct ConsolePublisherConfig {
        int min_interval_ms = 200;  // per topic, so the terminal stays readable. 0 = print everything
    };

    inline void read_config(const config::Section& s, ConsolePublisherConfig& c) {
        s.optional("min_interval_ms", c.min_interval_ms);
        s.check(c.min_interval_ms >= 0, "min_interval_ms can't be negative");
    }

    // Prints results. topic<T>(name) returns the function to run in a sink executor.
    class ConsolePublisher {
    public:
        explicit ConsolePublisher(const ConsolePublisherConfig& config = {}, std::ostream& out = std::cout)
            : cfg_(config), out_(&out) {}

        template <typename T>
        auto topic(std::string name) const {
            using Clock = std::chrono::steady_clock;
            return [out = out_, interval = std::chrono::milliseconds(cfg_.min_interval_ms), name = std::move(name),
                    next = Clock::time_point{}](const Detections<T>& data) mutable {
                const auto now = Clock::now();
                if (now < next) return;
                next = now + interval;

                const std::chrono::duration<double, std::milli> age = now - data.timestamp;
                std::ostringstream text;  // written in one go, so topics on different threads don't interleave
                text << std::fixed << std::setprecision(3) << '[' << name << "] frame " << data.frame_id << ", "
                     << data.items.size() << " found, " << age.count() << " ms after capture\n";
                for (const T& item : data.items) {
                    text << "  ";
                    StructCodec<T>::print(item, text);
                    text << '\n';
                }
                *out << text.str() << std::flush;
            };
        }

    private:
        ConsolePublisherConfig cfg_;
        std::ostream* out_;
    };

}  // namespace mosaic::publish
