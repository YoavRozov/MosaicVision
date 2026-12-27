#pragma once

#include "config/RuntimeConfig.hpp"
#include "stages/publish/StructCodec.hpp"
#include "types/Detections.hpp"

#include <networktables/NetworkTableInstance.h>
#include <networktables/RawTopic.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mosaic::publish {

    struct NetworkTablesPublisherConfig {
        int team = 0;                 // finds the roboRIO by team number...
        std::string server;           // ...or connect to this address instead, e.g. "127.0.0.1" for simulation
        std::string client_name = "mosaic";  // must be unique per coprocessor
        std::string table = "/Mosaic";
        int port = 5810;
    };

    inline void read_config(const config::Section& s, NetworkTablesPublisherConfig& c) {
        s.optional("team", c.team);
        s.optional("server", c.server);
        s.optional("client_name", c.client_name);
        s.optional("table", c.table);
        s.optional("port", c.port);
        s.check((c.team > 0) != !c.server.empty(), "set either team or server");
        s.check(c.table.starts_with('/') && !c.table.ends_with('/'), "table must look like \"/Mosaic\"");
        s.check(c.port > 0 && c.port < 65536, "port must be 1 to 65535");
    }

    // Publishes results to a NetworkTables 4 server (the roboRIO), as one array of structs per topic:
    //
    //   <table>/<name>    type "struct:<kTypeName>[]"
    //
    //  * One value holds everything found in one frame, so a robot program can never read half of a result.
    //  * The value's NetworkTables timestamp is the CAPTURE time of the frame, already synchronized to the
    //    server's clock: use it directly for latency compensation (addVisionMeasurement).
    //  * An empty array means "frame processed, nothing found".
    //
    // Reconnects by itself. Must outlive the functions returned by topic().
    class NetworkTablesPublisher {
    public:
        explicit NetworkTablesPublisher(const NetworkTablesPublisherConfig& config)
            : cfg_(config), instance_(nt::NetworkTableInstance::Create()) {
            const auto port = static_cast<unsigned>(cfg_.port);
            if (!cfg_.server.empty()) instance_.SetServer(cfg_.server, port);
            else instance_.SetServerTeam(static_cast<unsigned>(cfg_.team), port);
            instance_.StartClient4(cfg_.client_name);
        }
        ~NetworkTablesPublisher() { nt::NetworkTableInstance::Destroy(instance_); }

        NetworkTablesPublisher(const NetworkTablesPublisher&) = delete;
        NetworkTablesPublisher& operator=(const NetworkTablesPublisher&) = delete;

        bool is_connected() const { return instance_.IsConnected(); }

        // Returns the function to run in a sink executor.
        template <typename T>
        auto topic(const std::string& name) {
            using Codec = StructCodec<T>;
            const std::string type = "struct:" + std::string(T::kTypeName);
            instance_.AddSchema(type, "structschema", Codec::schema());
            // keepDuplicates: an unchanged value still carries a new timestamp.
            nt::RawPublisher publisher = instance_.GetRawTopic(cfg_.table + "/" + name)
                                             .Publish(type + "[]", {.periodic = 0.01, .keepDuplicates = true});
            return [instance = instance_, publisher = std::move(publisher),
                    buffer = std::vector<std::uint8_t>()](const Detections<T>& data) mutable {
                buffer.resize(data.items.size() * Codec::kSize);
                for (std::size_t i = 0; i < data.items.size(); ++i)
                    Codec::encode(data.items[i], buffer.data() + i * Codec::kSize);
                publisher.Set(buffer, to_network_time(data.timestamp));
                instance.Flush();  // send now instead of at the next periodic update
            };
        }

    private:
        // Works whatever clock ntcore uses: only the age of the frame is carried over. Never 0, which would mean
        // "now" to ntcore.
        static std::int64_t to_network_time(std::chrono::steady_clock::time_point t) {
            const auto age = std::chrono::steady_clock::now() - t;
            const auto time = nt::Now() - std::chrono::duration_cast<std::chrono::microseconds>(age).count();
            return time > 0 ? time : 1;
        }

        NetworkTablesPublisherConfig cfg_;
        nt::NetworkTableInstance instance_;
    };

}  // namespace mosaic::publish
