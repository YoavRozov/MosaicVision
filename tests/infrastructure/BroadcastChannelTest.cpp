#include "infrastructure/BroadcastChannel.hpp"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <latch>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace std::chrono_literals;
using namespace mosaic;

// ---------------------------------------------------------------------------------------------------------
// Basic read semantics
// ---------------------------------------------------------------------------------------------------------

TEST(BroadcastChannelTest, NewReaderHasNoDataUntilFirstWrite) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();

    EXPECT_FALSE(reader.has_new_data());
    EXPECT_EQ(reader.try_read(), nullptr);
    EXPECT_FALSE(reader.is_closed());
}

TEST(BroadcastChannelTest, TryReadConsumesEachPublishedValueOnce) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    subject.write(42);

    ASSERT_TRUE(reader.has_new_data());
    {
        auto result = reader.try_read();
        ASSERT_NE(result, nullptr);
        EXPECT_EQ(*result, 42);
    }
    EXPECT_FALSE(reader.has_new_data());
    EXPECT_EQ(reader.try_read(), nullptr);
}

TEST(BroadcastChannelTest, LateReaderGetsLatestValueImmediately) {
    channel::BroadcastChannel<int> subject(2);
    auto early = subject.make_reader();
    subject.write(7);

    auto late = subject.make_reader();
    ASSERT_TRUE(late.has_new_data());
    auto result = late.try_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, 7);
    EXPECT_FALSE(late.has_new_data());
}

TEST(BroadcastChannelTest, EveryReaderSeesEachValueIndependently) {
    channel::BroadcastChannel<int> subject(3);
    auto a = subject.make_reader();
    auto b = subject.make_reader();
    auto c = subject.make_reader();
    subject.write(5);

    for (auto* reader : {&a, &b, &c}) {
        auto result = reader->try_read();
        ASSERT_NE(result, nullptr);
        EXPECT_EQ(*result, 5);
        EXPECT_EQ(reader->try_read(), nullptr);
    }
}

TEST(BroadcastChannelTest, IsLatestValueNotAQueue) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    for (int i = 1; i <= 10; ++i) subject.write(i);

    auto result = reader.try_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, 10);
    EXPECT_EQ(reader.try_read(), nullptr);
}

TEST(BroadcastChannelTest, HeldPointerStaysIntactWhileWriterKeepsPublishing) {
    channel::BroadcastChannel<int> subject(2);
    auto reader = subject.make_reader();
    subject.write(1);
    const int* held = reader.wait_and_read();
    ASSERT_NE(held, nullptr);
    ASSERT_EQ(*held, 1);

    for (int i = 2; i < 1000; ++i) ASSERT_TRUE(subject.write(i));
    EXPECT_EQ(*held, 1);  // its slot is pinned, so the writer never recycled it
}

TEST(BroadcastChannelTest, ReleaseDropsHeldSlotButReaderStillWorks) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    subject.write(1);
    ASSERT_NE(reader.try_read(), nullptr);
    reader.release();
    reader.release();  // idempotent

    subject.write(2);
    auto result = reader.try_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, 2);
}

// ---------------------------------------------------------------------------------------------------------
// Blocking reads and close()
// ---------------------------------------------------------------------------------------------------------

TEST(BroadcastChannelTest, WaitForReadTimesOutWhenNothingIsPublished) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();

    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(reader.wait_for_read(30ms), nullptr);
    EXPECT_GE(std::chrono::steady_clock::now() - start, 25ms);
    EXPECT_FALSE(reader.is_closed());
}

TEST(BroadcastChannelTest, WaitAndReadBlocksUntilWrite) {
    channel::BroadcastChannel<int> subject(1);
    std::latch started(1);
    auto result = std::async(std::launch::async, [&, reader = subject.make_reader()]() mutable {
        started.count_down();
        const int* p = reader.wait_and_read();
        return p ? *p : -1;
    });

    started.wait();
    EXPECT_EQ(result.wait_for(50ms), std::future_status::timeout);
    subject.write(99);
    ASSERT_EQ(result.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(result.get(), 99);
}

TEST(BroadcastChannelTest, CloseWakesBlockedReader) {
    channel::BroadcastChannel<int> subject(1);
    std::latch started(1);
    auto result = std::async(std::launch::async, [&, reader = subject.make_reader()]() mutable {
        started.count_down();
        return reader.wait_and_read() == nullptr;
    });

    started.wait();
    EXPECT_EQ(result.wait_for(50ms), std::future_status::timeout);
    subject.close();
    ASSERT_EQ(result.wait_for(2s), std::future_status::ready);
    EXPECT_TRUE(result.get());
}

TEST(BroadcastChannelTest, UnseenFinalValueIsStillDeliveredAfterClose) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    subject.write(41);
    subject.close();

    auto result = reader.wait_and_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, 41);
    EXPECT_EQ(reader.wait_and_read(), nullptr);
    EXPECT_TRUE(reader.is_closed());
}

TEST(BroadcastChannelTest, WritesAfterCloseAreIgnored) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    subject.close();

    EXPECT_FALSE(subject.write(1));
    EXPECT_FALSE(reader.has_new_data());
    EXPECT_EQ(reader.try_read(), nullptr);
}

TEST(BroadcastChannelTest, ReaderMayOutliveChannelAndItsPointerStaysValid) {
    std::optional<channel::BroadcastChannel<int>> subject(std::in_place, 1);
    auto reader = subject->make_reader();
    subject->write(5);
    const int* held = reader.wait_and_read();
    ASSERT_NE(held, nullptr);

    subject.reset();  // destructor closes the channel

    EXPECT_EQ(*held, 5);
    EXPECT_TRUE(reader.is_closed());
    EXPECT_EQ(reader.wait_and_read(), nullptr);
}

// ---------------------------------------------------------------------------------------------------------
// Reader registration
// ---------------------------------------------------------------------------------------------------------

TEST(BroadcastChannelTest, MakeReaderBeyondMaxReadersThrows) {
    channel::BroadcastChannel<int> subject(2);
    auto a = subject.make_reader();
    auto b = subject.make_reader();

    EXPECT_THROW((void)subject.make_reader(), std::logic_error);
}

TEST(BroadcastChannelTest, DestroyedReaderFreesItsSeat) {
    channel::BroadcastChannel<int> subject(1);
    {
        auto reader = subject.make_reader();
        EXPECT_THROW((void)subject.make_reader(), std::logic_error);
    }
    EXPECT_NO_THROW((void)subject.make_reader());
}

TEST(BroadcastChannelTest, MovedReaderKeepsOneSeatAndItsPosition) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    subject.write(1);
    ASSERT_NE(reader.try_read(), nullptr);

    auto moved = std::move(reader);
    EXPECT_THROW((void)subject.make_reader(), std::logic_error);  // still one live reader
    EXPECT_FALSE(moved.has_new_data());                      // remembers it already saw value 1
}

// ---------------------------------------------------------------------------------------------------------
// Writer side
// ---------------------------------------------------------------------------------------------------------

TEST(BroadcastChannelTest, AbortedWriteDoesNotPublish) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    {
        auto guard = subject.begin_write();
        *guard = 99;
    }  // destroyed without commit()

    EXPECT_FALSE(reader.has_new_data());
    EXPECT_EQ(reader.try_read(), nullptr);
    EXPECT_TRUE(subject.write(1));  // writer is usable again
}

TEST(BroadcastChannelTest, SecondConcurrentWriteGuardThrows) {
    channel::BroadcastChannel<int> subject(1);
    auto guard = subject.begin_write();

    EXPECT_THROW((void)subject.begin_write(), std::logic_error);
    EXPECT_TRUE(guard.commit());
}

TEST(BroadcastChannelTest, CommitFillsSlotInPlace) {
    channel::BroadcastChannel<std::vector<int>> subject(1, [] { return std::vector<int>(1000); });
    auto reader = subject.make_reader();

    auto guard = subject.begin_write();
    EXPECT_EQ(guard->size(), 1000u);  // slot arrives preallocated by the factory
    (*guard)[0] = 123;
    const int* buffer = guard->data();
    ASSERT_TRUE(guard.commit());

    auto result = reader.try_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ((*result)[0], 123);
    EXPECT_EQ(result->data(), buffer);  // same storage, nothing was reallocated or copied
}

TEST(BroadcastChannelTest, WriteWithPublishesAfterCallbackReturns) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();

    EXPECT_TRUE(subject.write_with([&](int& slot) {
        slot = 8;
        EXPECT_FALSE(reader.has_new_data());
    }));
    auto result = reader.try_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, 8);
}

TEST(BroadcastChannelTest, WriteWithThatThrowsPublishesNothing) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();

    EXPECT_THROW(subject.write_with([](int&) { throw std::runtime_error("boom"); }), std::runtime_error);
    EXPECT_FALSE(reader.has_new_data());
    EXPECT_TRUE(subject.write(1));  // writing flag was cleared
}

TEST(BroadcastChannelTest, FactoryBuildsMaxReadersPlusTwoSlotsUpFront) {
    static std::atomic<int> constructed{0};
    constructed = 0;
    struct NonMovable {
        std::atomic<int> value{0};
        NonMovable() { ++constructed; }
    };

    channel::BroadcastChannel<NonMovable> subject(3, [] { return NonMovable(); });
    EXPECT_EQ(constructed.load(), 5);

    subject.write_with([](NonMovable& n) { n.value = 3; });
    auto reader = subject.make_reader();
    auto result = reader.try_read();
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->value.load(), 3);
    EXPECT_EQ(constructed.load(), 5);  // writing and reading never construct anything
}

TEST(BroadcastChannelTest, WriterNeverStarvesWhenEveryReaderIsParkedOnAnOldValue) {
    constexpr int kReaders = 4;
    channel::BroadcastChannel<int> subject(kReaders);
    std::vector<channel::Reader<int>> readers;
    for (int i = 0; i < kReaders; ++i) readers.push_back(subject.make_reader());

    // Each reader ends up pinning a different, no-longer-latest slot.
    for (int i = 0; i < kReaders; ++i) {
        ASSERT_TRUE(subject.write(i));
        ASSERT_NE(readers[i].try_read(), nullptr);
    }
    // All readers pinned + latest + one free slot: the writer must still make progress.
    for (int i = 0; i < 1000; ++i) ASSERT_TRUE(subject.write(100 + i));
}

// ---------------------------------------------------------------------------------------------------------
// read_latest(), shared signals and edge cases
// ---------------------------------------------------------------------------------------------------------

TEST(BroadcastChannelTest, ReadLatestReturnsAlreadySeenValues) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    EXPECT_EQ(reader.read_latest(), nullptr);  // nothing published yet

    subject.write(1);
    for (int i = 0; i < 3; ++i) {
        const int* p = reader.read_latest();
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(*p, 1);
    }
    EXPECT_FALSE(reader.has_new_data());
    EXPECT_EQ(reader.try_read(), nullptr);  // counts as consumed, and drops the held slot

    const int* again = reader.read_latest();  // has to pin the slot anew
    ASSERT_NE(again, nullptr);
    EXPECT_EQ(*again, 1);

    subject.write(2);
    const int* newer = reader.read_latest();
    ASSERT_NE(newer, nullptr);
    EXPECT_EQ(*newer, 2);

    subject.close();
    const int* final_value = reader.read_latest();
    ASSERT_NE(final_value, nullptr);
    EXPECT_EQ(*final_value, 2);
}

TEST(BroadcastChannelTest, IsDrainedOnlyAfterCloseAndFinalRead) {
    channel::BroadcastChannel<int> subject(1);
    auto reader = subject.make_reader();
    EXPECT_FALSE(reader.is_drained());
    subject.write(1);
    subject.close();
    EXPECT_FALSE(reader.is_drained());
    ASSERT_NE(reader.try_read(), nullptr);
    EXPECT_TRUE(reader.is_drained());
}

TEST(BroadcastChannelTest, HugeTimeoutWaitsInsteadOfOverflowing) {
    channel::BroadcastChannel<int> subject(1);
    auto result = std::async(std::launch::async, [reader = subject.make_reader()]() mutable {
        const int* p = reader.wait_for_read(std::chrono::hours::max());
        return p ? *p : -1;
    });

    EXPECT_EQ(result.wait_for(50ms), std::future_status::timeout);
    subject.write(5);
    EXPECT_EQ(result.get(), 5);
}

TEST(BroadcastChannelTest, WaitForReadWakesOnWriteBeforeTheTimeout) {
    channel::BroadcastChannel<int> subject(1);
    const auto start = std::chrono::steady_clock::now();
    auto result = std::async(std::launch::async, [reader = subject.make_reader()]() mutable {
        const int* p = reader.wait_for_read(10s);
        return p ? *p : -1;
    });

    std::this_thread::sleep_for(30ms);
    subject.write(6);
    EXPECT_EQ(result.get(), 6);
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}

template <typename T>
concept WritableByCopy = requires(channel::BroadcastChannel<T>& c, const T& v) { c.write(v); };
// Copying types that own (or share) memory into a slot is a compile error: fill the slot in place instead.
static_assert(WritableByCopy<int>);
static_assert(!WritableByCopy<std::vector<int>>);
static_assert(!WritableByCopy<std::shared_ptr<int>>);

TEST(BroadcastChannelTest, SharedSignalWakesForEveryAttachedChannel) {
    channel::BroadcastChannel<int> a(1);
    channel::BroadcastChannel<int> b(1);
    auto reader_a = a.make_reader();
    auto reader_b = b.make_reader();
    auto signal = std::make_shared<channel::Signal>();
    reader_a.set_signal(signal);
    reader_b.set_signal(signal);

    auto sum = std::async(std::launch::async, [&] {
        int total = 0;
        while (!(reader_a.is_drained() && reader_b.is_drained())) {
            bool any = false;
            if (const int* p = reader_a.try_read()) total += *p, any = true;
            if (const int* p = reader_b.try_read()) total += *p, any = true;
            if (!any) signal->wait();
        }
        return total;
    });
    std::this_thread::sleep_for(20ms);
    b.write(10);
    std::this_thread::sleep_for(20ms);
    a.write(1);
    a.close();
    b.close();
    ASSERT_EQ(sum.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(sum.get(), 11);
}

// ---------------------------------------------------------------------------------------------------------
// Concurrency stress (run these under -fsanitize=thread as well)
// ---------------------------------------------------------------------------------------------------------

namespace {
    // Big self-checking payload: every word must equal `id`. A torn read (writer overwrote a slot a reader
    // was still using) shows up as a mismatch.
    struct Payload {
        std::uint64_t id = 0;
        std::array<std::uint64_t, 2048> words{};
    };

    void fill(Payload& p, std::uint64_t id) {
        p.id = id;
        p.words.fill(id);
    }

    bool consistent(const Payload& p) {
        for (auto w : p.words)
            if (w != p.id) return false;
        return true;
    }

    struct StressResult {
        std::uint64_t writes = 0;
        std::uint64_t reads = 0;
        int torn = 0;
        int out_of_order = 0;
    };

    StressResult run_stress(int readers, std::chrono::milliseconds duration, bool with_slow_reader) {
        channel::BroadcastChannel<Payload> subject(static_cast<std::uint32_t>(readers));
        std::atomic<std::uint64_t> reads{0};
        std::atomic<int> torn{0};
        std::atomic<int> out_of_order{0};

        std::vector<std::thread> threads;
        for (int r = 0; r < readers; ++r) {
            threads.emplace_back([&, r, reader = subject.make_reader()]() mutable {
                std::uint64_t last = 0;
                const bool slow = with_slow_reader && r == 0;
                while (const Payload* p = reader.wait_and_read()) {
                    if (!consistent(*p)) ++torn;
                    if (p->id <= last) ++out_of_order;  // same value twice, or went backwards
                    last = p->id;
                    ++reads;
                    if (slow) std::this_thread::sleep_for(2ms);
                    else if (r % 2) std::this_thread::yield();
                    if (!consistent(*p)) ++torn;  // must also be intact after processing
                }
            });
        }

        StressResult result;
        const auto end = std::chrono::steady_clock::now() + duration;
        while (std::chrono::steady_clock::now() < end) {
            auto guard = subject.begin_write();
            fill(*guard, ++result.writes);
            (void)guard.commit();
        }
        subject.close();
        for (auto& t : threads) t.join();

        result.reads = reads;
        result.torn = torn;
        result.out_of_order = out_of_order;
        return result;
    }
}  // namespace

TEST(BroadcastChannelStressTest, SingleReaderNeverSeesTornOrRepeatedValues) {
    const auto r = run_stress(1, 300ms, false);
    EXPECT_EQ(r.torn, 0);
    EXPECT_EQ(r.out_of_order, 0);
    EXPECT_GT(r.reads, 0u);
}

TEST(BroadcastChannelStressTest, ThreeReadersNeverSeeTornOrRepeatedValues) {
    const auto r = run_stress(3, 500ms, false);
    EXPECT_EQ(r.torn, 0);
    EXPECT_EQ(r.out_of_order, 0);
    EXPECT_GT(r.reads, 0u);
}

TEST(BroadcastChannelStressTest, SlowReaderDoesNotCorruptOrBlockOthers) {
    const auto r = run_stress(3, 500ms, true);
    EXPECT_EQ(r.torn, 0);
    EXPECT_EQ(r.out_of_order, 0);
    EXPECT_GT(r.reads, 0u);
    EXPECT_GT(r.writes, 100u);  // writer ran freely despite a reader sleeping 2 ms per value
}

TEST(BroadcastChannelStressTest, ManyReadersWithSlowReaderStayConsistent) {
    const auto r = run_stress(6, 500ms, true);
    EXPECT_EQ(r.torn, 0);
    EXPECT_EQ(r.out_of_order, 0);
    EXPECT_GT(r.reads, 0u);
}

// close() from another thread: a commit() that reports success must be delivered, and nothing after it.
TEST(BroadcastChannelStressTest, CommitRacingWithCloseIsEitherDeliveredOrRefused) {
    for (int round = 0; round < 500; ++round) {
        channel::BroadcastChannel<int> subject(1);
        int last_read = 0;
        std::thread consumer([&, reader = subject.make_reader()]() mutable {
            while (const int* p = reader.wait_and_read()) last_read = *p;
        });
        std::thread closer([&] { subject.close(); });
        int last_published = 0;
        while (subject.write(last_published + 1)) ++last_published;
        closer.join();
        consumer.join();
        ASSERT_EQ(last_read, last_published);
    }
}

// Readers coming and going must never leave the writer notifying a destroyed signal.
TEST(BroadcastChannelStressTest, ReadersMayComeAndGoWhileWriting) {
    channel::BroadcastChannel<int> subject(3);
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int i = 0; i < 3; ++i) {
        threads.emplace_back([&] {
            while (!stop) {
                auto reader = subject.make_reader();
                (void)reader.wait_for_read(1ms);
            }
        });
    }
    const auto end = std::chrono::steady_clock::now() + 300ms;
    for (int i = 0; std::chrono::steady_clock::now() < end; ++i) ASSERT_TRUE(subject.write(i));
    stop = true;
    for (auto& t : threads) t.join();
}
