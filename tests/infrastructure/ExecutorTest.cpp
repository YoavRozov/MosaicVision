#include "infrastructure/Executor.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <vector>

using namespace mosaic;
using pipeline::make_executor;
using pipeline::make_sink;
using pipeline::TickResult;

TEST(ExecutorTest, IsIdleUntilTheInputHasNewData) {
    channel::BroadcastChannel<int> in(1);
    channel::BroadcastChannel<int> out(1);
    auto result = out.make_reader();
    auto subject = make_executor([](const int& x, int& y) { y = x * 2; }, out, in.make_reader());

    EXPECT_EQ(subject.tick(), TickResult::kIdle);
    in.write(21);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    EXPECT_EQ(subject.tick(), TickResult::kIdle);  // each value is processed once

    const int* p = result.try_read();
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(*p, 42);
}

TEST(ExecutorTest, RunsWhenAnyInputIsNewAndPassesTheLatestOfEach) {
    channel::BroadcastChannel<int> a(1);
    channel::BroadcastChannel<int> b(1);
    std::vector<std::pair<int, int>> calls;  // -1 == null
    auto subject = make_sink(
        [&](const int* x, const int* y) { calls.emplace_back(x ? *x : -1, y ? *y : -1); }, a.make_reader(),
        b.make_reader());

    b.write(10);  // the first input is silent: a dead camera must not stop the others
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    a.write(1);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    b.write(20);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    a.write(2);
    b.write(30);
    EXPECT_EQ(subject.tick(), TickResult::kRan);  // both new: still a single run
    EXPECT_EQ(subject.tick(), TickResult::kIdle);

    const std::vector<std::pair<int, int>> expected{{-1, 10}, {1, 10}, {1, 20}, {2, 30}};
    EXPECT_EQ(calls, expected);
}

TEST(ExecutorTest, ReturningFalsePublishesNothing) {
    channel::BroadcastChannel<int> in(1);
    channel::BroadcastChannel<int> out(1);
    auto result = out.make_reader();
    auto subject = make_executor(
        [](const int& x, int& y) {
            y = x;
            return x > 0;
        },
        out, in.make_reader());

    in.write(-1);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    EXPECT_FALSE(result.has_new_data());
    in.write(1);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    EXPECT_TRUE(result.has_new_data());
}

TEST(ExecutorTest, ThrowingFunctionPublishesNothingAndCanRunAgain) {
    channel::BroadcastChannel<int> in(1);
    channel::BroadcastChannel<int> out(1);
    auto result = out.make_reader();
    auto subject = make_executor(
        [](const int& x, int& y) {
            if (x == 1) throw std::runtime_error("boom");
            y = x;
        },
        out, in.make_reader());

    in.write(1);
    EXPECT_THROW((void)subject.tick(), std::runtime_error);
    EXPECT_FALSE(result.has_new_data());
    in.write(2);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    EXPECT_TRUE(result.has_new_data());
}

TEST(ExecutorTest, FinishesAndClosesOutputOnlyWhenAllInputsAreDrained) {
    channel::BroadcastChannel<int> a(1);
    channel::BroadcastChannel<int> b(1);
    channel::BroadcastChannel<int> out(1);
    auto result = out.make_reader();
    auto subject = make_executor([](const int* x, const int*, int& y) { y = x ? *x : 0; }, out, a.make_reader(),
                                 b.make_reader());

    a.write(7);
    a.close();
    EXPECT_EQ(subject.tick(), TickResult::kRan);  // the final value is still processed
    EXPECT_EQ(subject.tick(), TickResult::kIdle);  // b is still open
    EXPECT_FALSE(result.is_closed());
    b.close();
    EXPECT_EQ(subject.tick(), TickResult::kFinished);
    EXPECT_TRUE(result.is_closed());
}

TEST(ExecutorTest, AcceptsMoveOnlyFunctions) {
    channel::BroadcastChannel<int> in(1);
    int seen = 0;
    auto subject = make_sink([&seen, offset = std::make_unique<int>(5)](const int& x) { seen = x + *offset; },
                             in.make_reader());
    in.write(1);
    EXPECT_EQ(subject.tick(), TickResult::kRan);
    EXPECT_EQ(seen, 6);
}
