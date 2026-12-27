#pragma once

#include "config/RuntimeConfig.hpp"

#include <networktables/NetworkTableInstance.h>

#include <chrono>
#include <cstdint>
#include <string>

namespace mosaic::network {

    struct NetworkTablesConfig {
        int team = 0;                        // finds the roboRIO by team number...
        std::string server;                  // ...or connect to this address instead, e.g. "127.0.0.1" for simulation
        std::string client_name = "mosaic";  // must be unique per coprocessor
        int port = 5810;
    };

    inline void read_config(const config::Section& s, NetworkTablesConfig& c) {
        s.optional("team", c.team);
        s.optional("server", c.server);
        s.optional("client_name", c.client_name);
        s.optional("port", c.port);
        s.check((c.team > 0) != !c.server.empty(), "set either team or server");
        s.check(c.port > 0 && c.port < 65536, "port must be 1 to 65535");
    }

    // The program's one connection to the NetworkTables 4 server (the roboRIO), for everything that sends or receives.
    // Reconnects by itself. Must outlive everything that uses it.
    class NetworkTablesClient {
    public:
        explicit NetworkTablesClient(const NetworkTablesConfig& config)
            : instance_(nt::NetworkTableInstance::Create()) {
            const auto port = static_cast<unsigned>(config.port);
            if (!config.server.empty()) instance_.SetServer(config.server, port);
            else instance_.SetServerTeam(static_cast<unsigned>(config.team), port);
            instance_.StartClient4(config.client_name);
        }
        ~NetworkTablesClient() { nt::NetworkTableInstance::Destroy(instance_); }

        NetworkTablesClient(const NetworkTablesClient&) = delete;
        NetworkTablesClient& operator=(const NetworkTablesClient&) = delete;

        nt::NetworkTableInstance instance() const { return instance_; }
        bool is_connected() const { return instance_.IsConnected(); }

        // Until the clocks are synchronized, shortly after connecting, times from the server are meaningless.
        bool is_time_synchronized() const { return instance_.GetServerTimeOffset().has_value(); }

        // Between our clock and ntcore's local one, whatever that is: only the age is carried over.
        // Never 0, which would mean "now" to ntcore.
        static std::int64_t to_network_time(std::chrono::steady_clock::time_point t) {
            const auto age = std::chrono::steady_clock::now() - t;
            const auto time = nt::Now() - std::chrono::duration_cast<std::chrono::microseconds>(age).count();
            return time > 0 ? time : 1;
        }
        static std::chrono::steady_clock::time_point from_network_time(std::int64_t time) {
            return std::chrono::steady_clock::now() - std::chrono::microseconds(nt::Now() - time);
        }

    private:
        nt::NetworkTableInstance instance_;
    };

}  // namespace mosaic::network
