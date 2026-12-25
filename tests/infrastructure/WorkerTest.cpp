#include "infrastructure/Worker.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

using namespace std::chrono_literals;
using namespace mosaic;
using pipeline::make_executor;
using pipeline::make_sink;
using pipeline::Worker;

namespace {
    template <typename Condition>
    bool eventually(Condition condition) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!condition()) {
            if (std::chrono::steady_clock::now() > deadline) return false;
            std::this_thread::sleep_for(1ms);
        }
        return true;
    }
}  // namespace

TEST(WorkerTest, QuietInputDoesNotStallOtherExecutors) {
    channel::BroadcastChannel<int> quiet(1);
    channel::BroadcastChannel<int> busy(1);
    std::atomic<int> quiet_seen{0};
    std::atomic<int> busy_seen{0};
    Worker subject({.name = "shared"}, make_sink([&](const int& x) { quiet_seen = x; }, quiet.make_reader()),
                   make_sink([&](const int& x) { busy_seen = x; }, busy.make_reader()));
    subject.start();

    for (int i = 1; i <= 20; ++i) {
        busy.write(i);
        ASSERT_TRUE(eventually([&] { return busy_seen == i; })) << "stalled at " << i;
    }
    EXPECT_EQ(quiet_seen, 0);
    quiet.write(1);
    EXPECT_TRUE(eventually([&] { return quiet_seen == 1; }));
}

TEST(WorkerTest, ProcessesValuesPublishedBeforeStart) {
    channel::BroadcastChannel<int> in(1);
    std::atomic<int> seen{0};
    Worker subject({}, make_sink([&](const int& x) { seen = x; }, in.make_reader()));
    in.write(3);
    subject.start();
    EXPECT_TRUE(eventually([&] { return seen == 3; }));
}

TEST(WorkerTest, KeepsRunningAfterAnException) {
    channel::BroadcastChannel<int> in(1);
    std::atomic<int> seen{0};
    std::atomic<bool> threw{false};
    Worker subject({.name = "throwing"}, make_sink(
                                             [&](const int& x) {
                                                 if (x == 1) {
                                                     threw = true;
                                                     throw std::runtime_error("expected by this test");
                                                 }
                                                 seen = x;
                                             },
                                             in.make_reader()));
    subject.start();
    in.write(1);
    ASSERT_TRUE(eventually([&] { return threw.load(); }));
    in.write(2);
    EXPECT_TRUE(eventually([&] { return seen == 2; }));
}

TEST(WorkerTest, StopWakesAnIdleWorkerAndClosesItsOutput) {
    channel::BroadcastChannel<int> in(1);
    channel::BroadcastChannel<int> out(1);
    auto result = out.make_reader();
    Worker subject({}, make_executor([](const int& x, int& y) { y = x; }, out, in.make_reader()));
    subject.start();
    std::this_thread::sleep_for(20ms);  // let it fall asleep

    subject.stop();
    subject.stop();  // idempotent
    EXPECT_EQ(result.wait_and_read(), nullptr);
    EXPECT_THROW(subject.start(), std::logic_error);
}

TEST(WorkerTest, StartCannotBeCalledTwice) {
    channel::BroadcastChannel<int> in(1);
    Worker subject({}, make_sink([](const int&) {}, in.make_reader()));
    subject.start();
    EXPECT_THROW(subject.start(), std::logic_error);
}

// A whole fake pipeline: source -> two parallel steps -> fusion -> sink, on three threads.
// The last value must arrive, and closing the source must shut everything down in order.
TEST(WorkerTest, PipelineDeliversTheFinalValueAndShutsDownFromTheSource) {
    for (int round = 0; round < 50; ++round) {
        channel::BroadcastChannel<int> source(2);
        channel::BroadcastChannel<int> doubled(1);
        channel::BroadcastChannel<int> negated(1);
        channel::BroadcastChannel<int> fused(1);
        auto result = fused.make_reader();

        Worker first({.name = "first"},
                     make_executor([](const int& x, int& y) { y = 2 * x; }, doubled, source.make_reader()));
        Worker second({.name = "second"},
                      make_executor([](const int& x, int& y) { y = -x; }, negated, source.make_reader()));
        Worker fusion({.name = "fusion"}, make_executor(
                                              [](const int* d, const int* n, int& sum) {
                                                  if (!d || !n) return false;
                                                  sum = *d + *n;
                                                  return true;
                                              },
                                              fused, doubled.make_reader(), negated.make_reader()));
        first.start();
        second.start();
        fusion.start();

        for (int i = 1; i <= 200; ++i) source.write(i);
        source.close();

        int last = 0;
        while (const int* p = result.wait_for_read(5s)) last = *p;
        ASSERT_TRUE(result.is_drained()) << "pipeline did not shut down";
        ASSERT_EQ(last, 200);  // 2 * 200 - 200
    }
}
