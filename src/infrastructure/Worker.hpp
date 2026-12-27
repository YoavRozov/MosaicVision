#pragma once

#include "infrastructure/Executor.hpp"
#include "infrastructure/Signal.hpp"
#include "infrastructure/ThreadUtils.hpp"

#include <bit>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

namespace mosaic::pipeline {

    struct WorkerConfig {
        std::string name = "worker";  // shown in logs and as the thread name (first 15 characters)
        int cpu = -1;                 // pin the thread to this CPU, -1 = don't pin
    };

    // One thread that runs one or more executors.
    //
    //   Worker detector0({.name = "detector0", .cpu = 1},
    //                    make_executor(detect_tags, tags, camera.make_reader()),
    //                    make_executor(detect_pieces, pieces, camera.make_reader()));
    //   detector0.start();
    //
    //  * The thread sleeps until any input of any executor has news, so a quiet input never stalls the
    //    others. Executors do share the thread: while one computes, its neighbours wait.
    //  * An exception from an executor is logged and that value is skipped; the thread keeps running.
    //  * The thread ends by itself once all inputs are closed and consumed, closing each output on the way,
    //    so stopping the cameras shuts down the whole pipeline in order.
    //
    // Lifecycle: one-shot, like CameraCapture. stop() (or the destructor) finishes the running tick, joins
    // the thread and closes the outputs. Call start() and stop() from the owning thread.
    template <typename... Executors>
    class Worker {
        static_assert(sizeof...(Executors) > 0, "a Worker needs at least one Executor");

    public:
        explicit Worker(WorkerConfig config, Executors... executors)
            : cfg_(std::move(config)), executors_(std::move(executors)...) {}

        ~Worker() { stop(); }

        Worker(const Worker&) = delete;
        Worker& operator=(const Worker&) = delete;
        Worker(Worker&&) = delete;
        Worker& operator=(Worker&&) = delete;

        void start() {
            if (started_) throw std::logic_error("Worker: start() can only be called once");
            started_ = true;
            for_each_executor([this](auto& executor) { executor.attach(signal_); });
            thread_ = std::jthread([this](std::stop_token st) { run(st); });
        }

        // Idempotent. A stopped Worker cannot be started again.
        void stop() {
            started_ = true;
            if (thread_.joinable()) {
                thread_.request_stop();
                signal_->notify();
                thread_.join();
            }
            for_each_executor([](auto& executor) { executor.close_output(); });
        }

    private:
        template <typename F>
        void for_each_executor(F&& f) {
            std::apply([&](auto&... executor) { (f(executor), ...); }, executors_);
        }

        void run(const std::stop_token& st) {
            setup_current_thread(cfg_.name, cfg_.cpu);
            while (!st.stop_requested()) {
                bool any_ran = false;
                bool all_finished = true;
                for_each_executor([&](auto& executor) {
                    const TickResult result = tick(executor);
                    any_ran |= result == TickResult::kRan;
                    all_finished &= result == TickResult::kFinished;
                });
                if (all_finished) return;
                // Sleep only after a full idle round. News that arrived meanwhile makes wait() return at once.
                if (!any_ran) signal_->wait();
            }
        }

        template <typename E>
        TickResult tick(E& executor) {
            try {
                return executor.tick();
            } catch (const std::exception& e) {
                report_error(e.what());
            } catch (...) {
                report_error("unknown exception");
            }
            return TickResult::kRan;  // the inputs were consumed, so this can't spin on the same value
        }

        void report_error(const char* what) {
            // Log errors 1, 2, 4, 8, ... so that a failure on every frame can't flood the log.
            if (std::has_single_bit(++errors_)) std::cerr << "[" << cfg_.name << "] error #" << errors_ << ": " << what << "\n";
        }

        WorkerConfig cfg_;
        std::shared_ptr<channel::Signal> signal_ = std::make_shared<channel::Signal>();
        std::tuple<Executors...> executors_;
        std::uint64_t errors_ = 0;  // worker thread only
        bool started_ = false;
        std::jthread thread_;  // last member: destroyed (joined) first
    };

}  // namespace mosaic::pipeline
