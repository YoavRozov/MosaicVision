#pragma once

#include "config/RuntimeConfig.hpp"
#include "network/HeadingHistory.hpp"
#include "network/NetworkTablesClient.hpp"

#include <networktables/RawTopic.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mosaic::network {

    struct HeadingConfig {
        std::string topic = "/Mosaic/heading";
        int max_age_ms = 100;  // without a heading this close to the picture, the gyro estimators publish no pose
    };

    inline void read_config(const config::Section& s, HeadingConfig& c) {
        s.optional("topic", c.topic);
        s.optional("max_age_ms", c.max_age_ms);
        s.check(c.topic.starts_with('/'), "topic must look like \"/Mosaic/heading\"");
        s.check(c.max_age_ms > 0, "max_age_ms must be positive");
    }

    // Receives the robot's heading on the field, which the robot program publishes as a WPILib Rotation2d struct:
    // 0 = facing away from the blue alliance's wall, counter-clockwise positive. The robot program must
    //   * publish in every loop, with the time at which the gyro was read, and
    //   * set the keepDuplicates option: otherwise nothing is sent while the robot stands still, which looks the same
    //     as a lost connection.
    class HeadingReceiver {
    public:
        HeadingReceiver(const NetworkTablesClient& client, const HeadingConfig& config)
            : client_(client), cfg_(config), history_(std::chrono::milliseconds(config.max_age_ms)),
              subscriber_(client.instance().GetRawTopic(config.topic).Subscribe(
                  "struct:Rotation2d", {},
                  {.pollStorage = 512, .periodic = 0.005, .sendAll = true, .keepDuplicates = true})) {}

        // The heading at that moment, in radians, or nothing if it isn't known. Callable from any thread.
        std::optional<double> at(std::chrono::steady_clock::time_point time) {
            const std::lock_guard lock(mutex_);
            const bool usable = client_.is_time_synchronized();
            for (const nt::TimestampedRaw& sample : subscriber_.ReadQueue()) {
                double heading = 0;  // the struct's only field
                if (!usable || sample.value.size() != sizeof(heading)) continue;
                std::memcpy(&heading, sample.value.data(), sizeof(heading));
                history_.add(NetworkTablesClient::from_network_time(sample.time), heading);
            }
            const auto heading = history_.at(time);
            if (!heading) complain();
            return heading;
        }

    private:
        void complain() {
            const auto now = std::chrono::steady_clock::now();
            if (last_complaint_ && now - *last_complaint_ < std::chrono::seconds(5)) return;
            last_complaint_ = now;
            std::cerr << "[heading] tags seen, but no recent heading on " << cfg_.topic
                      << " (struct:Rotation2d), so no gyro poses\n";
        }

        const NetworkTablesClient& client_;
        HeadingConfig cfg_;
        std::mutex mutex_;
        HeadingHistory history_;
        nt::RawSubscriber subscriber_;
        std::optional<std::chrono::steady_clock::time_point> last_complaint_;
    };

}  // namespace mosaic::network
