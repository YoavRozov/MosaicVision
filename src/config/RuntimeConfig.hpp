#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/persistence.hpp>

#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// Settings read once at startup, so tuning doesn't need a rebuild (the pipeline graph itself is compiled in).
//
// The file is YAML in OpenCV's dialect (first line: %YAML:1.0), with one section per kind of component and one
// entry per component id. Every component has a config struct and a function describing its keys:
//
//   struct MyConfig { int threshold = 10; };
//   inline void read_config(const config::Section& s, MyConfig& c) { s.optional("threshold", c.threshold); }
//
// Unknown keys are errors: a typo must not silently leave a default in place.

namespace mosaic::config {

    class Section {
    public:
        // `folder` is the one that paths in the file are relative to.
        Section(std::string path, cv::FileNode node, std::filesystem::path folder = {})
            : path_(std::move(path)), node_(std::move(node)), folder_(std::move(folder)) {
            if (!node_.empty() && !node_.isMap()) throw std::runtime_error("config: '" + path_ + "' must be a map");
        }

        // Keeps the current value of `value` if the key is missing.
        template <typename T>
        void optional(const std::string& key, T& value) const {
            known_.insert(key);
            if (const cv::FileNode child = find(key); !child.empty()) read(key, child, value);
        }

        template <typename T>
        void required(const std::string& key, T& value) const {
            known_.insert(key);
            const cv::FileNode child = find(key);
            if (child.empty()) throw std::runtime_error("config: missing '" + path_ + "." + key + "'");
            read(key, child, value);
        }

        // A file or folder. Relative paths start at the config file's own folder.
        void required_path(const std::string& key, std::string& value) const {
            required(key, value);
            value = (folder_ / value).string();
        }

        // A nested map with its own config struct.
        template <typename Config>
        void required_section(const std::string& key, Config& config) const {
            known_.insert(key);
            const cv::FileNode child = find(key);
            if (child.empty()) throw std::runtime_error("config: missing '" + path_ + "." + key + "'");
            const Section section(path_ + "." + key, child, folder_);
            read_config(section, config);
            section.reject_unknown_keys();
        }

        // Rejects a value with a readable message: s.check(c.fps > 0, "fps must be positive").
        void check(bool ok, const std::string& message) const {
            if (!ok) throw std::runtime_error("config: '" + path_ + "': " + message);
        }

        void reject_unknown_keys() const {
            if (node_.empty()) return;
            for (const std::string& key : node_.keys()) check(known_.contains(key), "unknown key '" + key + "'");
        }

    private:
        cv::FileNode find(const std::string& key) const { return node_.empty() ? cv::FileNode() : node_[key]; }

        [[noreturn]] void wrong_type(const std::string& key, const char* expected) const {
            throw std::runtime_error("config: '" + path_ + "." + key + "' must be " + expected);
        }

        void read(const std::string& key, const cv::FileNode& n, int& value) const {
            if (!n.isInt()) wrong_type(key, "a whole number");
            value = static_cast<int>(n);
        }
        void read(const std::string& key, const cv::FileNode& n, double& value) const {
            if (!n.isInt() && !n.isReal()) wrong_type(key, "a number");
            value = static_cast<double>(n);
        }
        void read(const std::string& key, const cv::FileNode& n, bool& value) const {
            // Depending on its version, OpenCV stores true/false as a number or as text.
            if (n.isInt()) value = static_cast<int>(n) != 0;
            else if (n.isString() && (n.string() == "true" || n.string() == "false")) value = n.string() == "true";
            else wrong_type(key, "true or false");
        }
        void read(const std::string& key, const cv::FileNode& n, std::string& value) const {
            if (!n.isString()) wrong_type(key, "text (use quotes)");
            value = n.string();
        }
        void read(const std::string& key, const cv::FileNode& n, std::vector<double>& value) const {
            if (!n.isSeq()) wrong_type(key, "a list of numbers");
            value.clear();
            for (const cv::FileNode& item : n) {
                double v = 0;
                read(key, item, v);
                value.push_back(v);
            }
        }

        std::string path_;
        cv::FileNode node_;
        std::filesystem::path folder_;
        mutable std::set<std::string> known_;
    };

    class RuntimeConfig {
    public:
        explicit RuntimeConfig(const std::string& path) : folder_(std::filesystem::path(path).parent_path()) {
            try {
                file_.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_YAML);
            } catch (const cv::Exception& e) {
                throw std::runtime_error("config: cannot parse " + path + ": " + e.err);
            }
            if (!file_.isOpened()) throw std::runtime_error("config: cannot open " + path);
        }

        // Reads e.g. detectors: { tags_front: {...} }. A missing entry means all defaults (and is an error if
        // the component has required keys).
        template <typename Config>
        Config get(const std::string& kind, const std::string& id) const {
            const cv::FileNode entries = file_[kind];
            return read_all<Config>(Section(kind + "." + id, entries.isMap() ? entries[id] : cv::FileNode(),
                                            folder_));
        }

        // Reads a top-level section that isn't about one component, such as `field`.
        template <typename Config>
        Config get_section(const std::string& name) const {
            return read_all<Config>(Section(name, file_[name], folder_));
        }

        // Paths in the file are relative to its own folder, so the program can be started from anywhere.
        std::string resolve(const std::string& path) const { return (folder_ / path).string(); }

    private:
        template <typename Config>
        static Config read_all(const Section& section) {
            Config config;
            read_config(section, config);
            section.reject_unknown_keys();
            return config;
        }

        std::filesystem::path folder_;
        cv::FileStorage file_;
    };

}  // namespace mosaic::config
