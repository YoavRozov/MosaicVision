#pragma once

#include "infrastructure/BroadcastChannel.hpp"

#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mosaic::pipeline {

    enum class TickResult {
        kIdle,      // no input had anything new
        kRan,       // the function ran
        kFinished,  // every input is closed and fully consumed: this executor will never run again
    };

    // One pipeline step: input readers -> function -> optional output channel. Create it with
    // make_executor() or make_sink(), and run it on a Worker.
    //
    // The function receives its inputs first and the output slot last:
    //
    //   one input:        fn(const In& in, Out& out)
    //   several inputs:   fn(const A* a, const B* b, Out& out)
    //   no output:        the same, without `out`
    //
    //  * It runs when ANY input has a new value, and gets the latest value of each one. With several inputs,
    //    some may therefore be old (compare timestamps) or null (that input hasn't published anything yet).
    //  * `out` is a reused slot that still holds an old value: overwrite everything (e.g. clear() vectors).
    //  * Return void to always publish, or bool to decide: false publishes nothing.
    //  * Input references are valid only during the call. Copy what you keep (clone() for cv::Mat).
    //
    // The output channel must outlive the executor, and the executor must be its only writer.
    template <typename Fn, typename Out, typename... Ins>
    class Executor {
        static_assert(sizeof...(Ins) > 0, "an Executor needs at least one input");
        static constexpr bool kHasOutput = !std::is_void_v<Out>;

    public:
        Executor(Fn fn, channel::BroadcastChannel<Out>* output, channel::Reader<Ins>... inputs)
            : fn_(std::move(fn)), output_(output), inputs_(std::move(inputs)...) {}

        // Never blocks waiting for input. Exceptions from the function propagate; nothing is published then.
        TickResult tick() {
            return std::apply(
                [this](auto&... in) {
                    if (!(in.has_new_data() || ...)) {
                        if (!(in.is_drained() && ...)) return TickResult::kIdle;
                        close_output();
                        return TickResult::kFinished;
                    }
                    if constexpr (sizeof...(Ins) == 1)
                        run(*in.read_latest()...);  // it has new data, so never null
                    else
                        run(in.read_latest()...);
                    return TickResult::kRan;
                },
                inputs_);
        }

        // Makes every input wake `signal`, so one thread can wait for all of them at once.
        void attach(const std::shared_ptr<channel::Signal>& signal) {
            std::apply([&](auto&... in) { (in.set_signal(signal), ...); }, inputs_);
        }

        // Tells downstream stages that no more values are coming. Idempotent.
        void close_output() {
            if constexpr (kHasOutput) output_->close();
        }

    private:
        template <typename... Args>
        void run(Args&&... args) {
            if constexpr (kHasOutput) {
                using Result = std::invoke_result_t<Fn&, Args..., Out&>;
                static_assert(std::is_void_v<Result> || std::is_same_v<Result, bool>,
                              "a function with an output must return void or bool (false = don't publish)");
                auto slot = output_->begin_write();  // destroyed without commit() == nothing published
                if constexpr (std::is_same_v<Result, bool>) {
                    if (!std::invoke(fn_, std::forward<Args>(args)..., *slot)) return;
                } else {
                    std::invoke(fn_, std::forward<Args>(args)..., *slot);
                }
                (void)slot.commit();  // false == output closed, i.e. we are shutting down
            } else {
                std::invoke(fn_, std::forward<Args>(args)...);
            }
        }

        Fn fn_;
        channel::BroadcastChannel<Out>* output_;  // unused when Out is void
        std::tuple<channel::Reader<Ins>...> inputs_;
    };

    template <typename Fn, typename Out, typename... Ins>
    [[nodiscard]] auto make_executor(Fn fn, channel::BroadcastChannel<Out>& output, channel::Reader<Ins>... inputs) {
        return Executor<Fn, Out, Ins...>(std::move(fn), &output, std::move(inputs)...);
    }

    // An executor without an output channel, e.g. a publisher.
    template <typename Fn, typename... Ins>
    [[nodiscard]] auto make_sink(Fn fn, channel::Reader<Ins>... inputs) {
        return Executor<Fn, void, Ins...>(std::move(fn), nullptr, std::move(inputs)...);
    }

}  // namespace mosaic::pipeline
