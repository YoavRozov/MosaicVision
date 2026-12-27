#include "stages/publish/ConsolePublisher.hpp"
#include "stages/publish/NetworkTablesPublisher.hpp"
#include "stages/publish/StructCodec.hpp"
#include "types/RobotPose.hpp"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace mosaic;

struct EveryType {
    static constexpr std::string_view kTypeName = "EveryType";
    bool flag = false;
    std::uint8_t small = 0;
    std::int16_t medium = 0;
    float real = 0;
    std::uint64_t large = 0;
    std::array<double, 2> pair{};
};

TEST(StructCodecTest, DescribesAndPacksEveryFieldWithoutPadding) {
    using Codec = publish::StructCodec<EveryType>;
    EXPECT_EQ(Codec::schema(), "bool flag;uint8 small;int16 medium;float real;uint64 large;double pair[2]");
    ASSERT_EQ(Codec::kSize, 1u + 1 + 2 + 4 + 8 + 16);

    const EveryType value{true, 200, -2, 1.5f, 1ull << 40, {2.5, -3.5}};
    std::array<std::uint8_t, Codec::kSize> bytes{};
    Codec::encode(value, bytes.data());
    const auto read = [&]<typename T>(std::size_t offset, T) {
        T out;
        std::memcpy(&out, bytes.data() + offset, sizeof(T));
        return out;
    };
    EXPECT_EQ(bytes[0], 1);
    EXPECT_EQ(bytes[1], 200);
    EXPECT_EQ(read(2, std::int16_t{}), -2);
    EXPECT_EQ(read(4, 0.0f), 1.5f);
    EXPECT_EQ(read(8, std::uint64_t{}), 1ull << 40);
    EXPECT_EQ(read(16, 0.0), 2.5);
    EXPECT_EQ(read(24, 0.0), -3.5);

    std::ostringstream text;
    Codec::print(value, text);
    EXPECT_EQ(text.str(), "flag=1 small=200 medium=-2 real=1.5 large=1099511627776 pair=[2.5 -3.5]");
}

TEST(ConsolePublisherTest, PrintsItemsAndLimitsTheRate) {
    std::ostringstream text;
    const publish::ConsolePublisher subject({.min_interval_ms = 60'000}, text);
    auto print = subject.topic<RobotPose>("poses");
    Detections<RobotPose> data{.items = {{.tag_count = 7, .x = 1.5}}, .timestamp = std::chrono::steady_clock::now(),
                             .frame_id = 12};
    print(data);
    EXPECT_NE(text.str().find("[poses] frame 12, 1 found"), std::string::npos) << text.str();
    EXPECT_NE(text.str().find("tag_count=7 x=1.500"), std::string::npos) << text.str();
    const auto length = text.str().size();
    print(data);
    EXPECT_EQ(text.str().size(), length);
}

TEST(NetworkTablesPublisherTest, ServerReceivesStructsSchemaAndCaptureTime) {
    constexpr int kPort = 58101;
    auto server = nt::NetworkTableInstance::Create();
    server.StartServer("", "127.0.0.1", 0, kPort);
    auto values = server.GetRawTopic("/Test/poses").Subscribe("struct:RobotPose[]", {}, {.sendAll = true});
    auto schema = server.GetRawTopic("/.schema/struct:RobotPose").Subscribe("structschema", {});
    {
        const network::NetworkTablesClient client({.server = "127.0.0.1", .client_name = "test", .port = kPort});
        publish::NetworkTablesPublisher subject(client, {.table = "/Test"});
        auto send = subject.topic<RobotPose>("poses");
        for (int i = 0; i < 500 && !client.is_connected(); ++i) std::this_thread::sleep_for(10ms);
        ASSERT_TRUE(client.is_connected());

        // Time synchronization finishes shortly after connecting, so keep sending like a camera would.
        const auto age = 200ms;
        nt::TimestampedRaw last;
        double age_seen_ms = 0;
        for (int i = 0; i < 100 && (last.value.empty() || std::abs(age_seen_ms - 200) > 20); ++i) {
            send({.items = {{.tag_count = 7, .x = 1.5}, {.tag_count = 8, .x = 2.5}},
                  .timestamp = std::chrono::steady_clock::now() - age});
            std::this_thread::sleep_for(20ms);
            last = values.GetAtomic();
            age_seen_ms = static_cast<double>(nt::Now() - last.time) / 1000 - 20;
        }
        using Codec = publish::StructCodec<RobotPose>;
        ASSERT_EQ(last.value.size(), 2 * Codec::kSize);
        std::int32_t second_count = 0;
        std::memcpy(&second_count, last.value.data() + Codec::kSize, sizeof(second_count));
        EXPECT_EQ(second_count, 8);
        EXPECT_NEAR(age_seen_ms, 200, 20);  // the server sees when the picture was taken, not when it was sent

        const auto text = schema.Get();
        EXPECT_EQ(std::string(text.begin(), text.end()), Codec::schema());

        send({.items = {}, .timestamp = std::chrono::steady_clock::now()});  // "nothing found" must arrive too
        for (int i = 0; i < 200 && !values.Get().empty(); ++i) std::this_thread::sleep_for(10ms);
        EXPECT_TRUE(values.Get().empty());
    }
    nt::NetworkTableInstance::Destroy(server);
}
