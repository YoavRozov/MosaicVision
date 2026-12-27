#include "network/HeadingHistory.hpp"
#include "network/HeadingReceiver.hpp"
#include "network/NetworkTablesClient.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace mosaic;

namespace {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point kStart = Clock::time_point{} + 1h;
}  // namespace

TEST(HeadingHistoryTest, InterpolatesBetweenSamples) {
    network::HeadingHistory history(100ms);
    EXPECT_FALSE(history.at(kStart));
    history.add(kStart, 1.0);
    history.add(kStart + 20ms, 1.2);
    history.add(kStart + 40ms, 1.0);
    EXPECT_NEAR(history.at(kStart).value(), 1.0, 1e-9);
    EXPECT_NEAR(history.at(kStart + 5ms).value(), 1.05, 1e-9);
    EXPECT_NEAR(history.at(kStart + 20ms).value(), 1.2, 1e-9);
    EXPECT_NEAR(history.at(kStart + 30ms).value(), 1.1, 1e-9);
    EXPECT_FALSE(history.at(kStart - 1ms));  // before the first sample
}

TEST(HeadingHistoryTest, TurnsTheShortWayAround) {
    constexpr double kPi = std::numbers::pi;
    network::HeadingHistory history(100ms);
    history.add(kStart, kPi - 0.1);
    history.add(kStart + 20ms, -kPi + 0.1);
    EXPECT_NEAR(std::abs(std::remainder(history.at(kStart + 10ms).value(), 2 * kPi)), kPi, 1e-9);
    history.add(kStart + 40ms, 6 * kPi - kPi + 0.3);  // gyros that count full turns are fine too
    EXPECT_NEAR(std::remainder(history.at(kStart + 30ms).value() - (kPi + 0.2), 2 * kPi), 0, 1e-9);
}

TEST(HeadingHistoryTest, PredictsOnlyAShortWayAhead) {
    network::HeadingHistory history(100ms);
    history.add(kStart, 0);
    EXPECT_FALSE(history.at(kStart + 5ms));  // the speed isn't known yet
    history.add(kStart + 20ms, 0.2);
    EXPECT_NEAR(history.at(kStart + 50ms).value(), 0.5, 1e-9);
    EXPECT_FALSE(history.at(kStart + 121ms));
}

TEST(HeadingHistoryTest, DoesNotGuessAcrossAGap) {
    network::HeadingHistory history(100ms);
    for (const auto t : {0ms, 20ms, 500ms, 520ms}) history.add(kStart + t, 0.5);
    EXPECT_TRUE(history.at(kStart + 10ms));
    EXPECT_FALSE(history.at(kStart + 250ms));
    EXPECT_TRUE(history.at(kStart + 510ms));
}

TEST(HeadingHistoryTest, KeepsWorkingForeverAndWhenTimeStepsBack) {
    network::HeadingHistory history(100ms);
    for (int i = 0; i < 5000; ++i) history.add(kStart + i * 4ms, i * 0.01);
    EXPECT_NEAR(history.at(kStart + 4999 * 4ms - 1s).value(), 49.99 - 2.5, 1e-9);
    EXPECT_FALSE(history.at(kStart));  // overwritten long ago
    history.add(kStart + 5000 * 4ms, std::numeric_limits<double>::quiet_NaN());  // ignored
    EXPECT_NEAR(history.at(kStart + 4999 * 4ms).value(), 49.99, 1e-9);
    // The clocks were synchronized again and everything is 1 s earlier now.
    for (int i = 0; i < 10; ++i) history.add(kStart + 19s + i * 4ms, 7);
    EXPECT_NEAR(history.at(kStart + 19s + 36ms).value(), 7, 1e-9);
}

TEST(HeadingReceiverTest, KnowsTheHeadingWhenAPictureWasTaken) {
    constexpr int kPort = 58103;
    auto server = nt::NetworkTableInstance::Create();  // stands in for the robot
    server.StartServer("", "127.0.0.1", 0, kPort);
    auto robot = server.GetRawTopic("/Mosaic/heading").Publish("struct:Rotation2d", {.keepDuplicates = true});
    {
        const network::NetworkTablesClient client({.server = "127.0.0.1", .client_name = "heading", .port = kPort});
        network::HeadingReceiver subject(client, {});
        EXPECT_FALSE(subject.at(Clock::now()));

        // Turns at 3 rad/s, publishes every 10 ms.
        const auto begin = Clock::now();
        const auto heading_at = [&](Clock::time_point t) { return 3 * std::chrono::duration<double>(t - begin).count(); };
        const auto turn = [&](int steps, bool moving) {
            for (int i = 0; i < steps; ++i) {
                const auto now = Clock::now();
                const double heading = moving ? heading_at(now) : 1.25;
                std::vector<std::uint8_t> bytes(sizeof(heading));
                std::memcpy(bytes.data(), &heading, sizeof(heading));
                robot.Set(bytes, network::NetworkTablesClient::to_network_time(now));
                server.Flush();
                std::this_thread::sleep_for(10ms);
            }
        };
        for (int i = 0; i < 500 && !client.is_time_synchronized(); ++i) turn(1, true);
        ASSERT_TRUE(client.is_time_synchronized());
        turn(60, true);
        const auto picture = Clock::now() - 60ms;
        const auto heading = subject.at(picture);
        ASSERT_TRUE(heading);
        EXPECT_NEAR(*heading, heading_at(picture), 0.03);  // 10 ms

        turn(30, false);  // standing still: the unchanged value must keep arriving
        const auto still = subject.at(Clock::now() - 10ms);
        ASSERT_TRUE(still);
        EXPECT_NEAR(*still, 1.25, 1e-6);

        std::this_thread::sleep_for(250ms);  // the robot program stopped
        EXPECT_FALSE(subject.at(Clock::now()));
    }
    nt::NetworkTableInstance::Destroy(server);
}
