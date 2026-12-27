#pragma once

#include "config/RuntimeConfig.hpp"
#include "network/NetworkTablesClient.hpp"
#include "stages/publish/StructCodec.hpp"
#include "types/Detections.hpp"

#include <networktables/NetworkTableInstance.h>
#include <networktables/RawTopic.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mosaic::publish {

    struct NetworkTablesPublisherConfig {
        std::string table = "/Mosaic";
    };

    inline void read_config(const config::Section& s, NetworkTablesPublisherConfig& c) {
        s.optional("table", c.table);
        s.check(c.table.starts_with('/') && !c.table.ends_with('/'), "table must look like \"/Mosaic\"");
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
    // Must outlive the functions returned by topic().
    class NetworkTablesPublisher {
    public:
        NetworkTablesPublisher(const network::NetworkTablesClient& client, const NetworkTablesPublisherConfig& config)
            : cfg_(config), instance_(client.instance()) {}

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
                publisher.Set(buffer, network::NetworkTablesClient::to_network_time(data.timestamp));
                instance.Flush();  // send now instead of at the next periodic update
            };
        }

    private:
        NetworkTablesPublisherConfig cfg_;
        nt::NetworkTableInstance instance_;
    };

}  // namespace mosaic::publish
