#pragma once

#include "infrastructure/Signal.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

// Preallocated-ring BroadcastChannel.
//
//   * All memory is allocated ONCE, in the constructor: (max_readers + 2) slots, each holding one T.
//     Nothing is allocated, copied or locked on the hot path (waking a sleeping Reader is one sem_post).
//   * The writer produces its data IN PLACE inside a free slot (begin_write() -> fill -> commit()).
//   * Readers get a `const T*` straight into the slot. While a Reader uses a slot it "pins" it
//     (an atomic counter on the slot); the writer never touches a pinned slot.
//   * Latest-value semantics (not a queue): a Reader only ever sees the newest value, never the same
//     published value twice (unless it asks to, with read_latest()), and a slow Reader never delays the
//     writer or other Readers.
//
// Why (max_readers + 2) slots is always enough: every Reader pins at most ONE slot at a time, one slot
// is the "latest" published value (new readers need it), and one slot is the one being written.
// Therefore the writer can always find a free slot - there is no "reader too slow -> exception" case.
//
// Memory-ordering summary (the part that is easy to get wrong):
//   Reader: pins.fetch_add(seq_cst);  then re-load `latest` (seq_cst) and confirm it is unchanged.
//   Writer: latest CAS (seq_cst);     (later, in the next begin_write) pins.load(seq_cst) == 0.
//   These two sequences are a Dekker handshake: either the reader sees that the slot is no longer
//   latest (and backs off without touching the data), or the writer sees the pin (and skips the slot).
//   Both can never miss each other. Unpinning is a release; the writer's pin check is an acquire, so
//   a reader's reads of a slot happen-before the writer's next overwrite of it.

namespace mosaic::channel {
    template <typename T>
    class BroadcastChannel;
    template <typename T>
    class Reader;

    namespace detail {
        inline constexpr std::size_t kCacheLine = 64;  // Cortex-A72 (Pi 4) and Cortex-A76 (Pi 5)
        inline constexpr unsigned kIndexBits = 16;
        inline constexpr std::uint64_t kIndexMask = (std::uint64_t{1} << kIndexBits) - 1;

        // `latest` packs {sequence number, closed flag, slot index} into one word, so readers see all three
        // atomically and close() can never race with a commit() (a value is either published or refused).
        inline constexpr std::uint64_t kClosedBit = std::uint64_t{1} << kIndexBits;
        constexpr std::uint64_t pack(std::uint64_t seq, std::uint32_t idx) { return (seq << (kIndexBits + 1)) | idx; }
        constexpr std::uint64_t seq_of(std::uint64_t p) { return p >> (kIndexBits + 1); }
        constexpr std::uint32_t idx_of(std::uint64_t p) { return static_cast<std::uint32_t>(p & kIndexMask); }
        constexpr bool is_closed(std::uint64_t p) { return (p & kClosedBit) != 0; }

        // A Reader's registration: tells the writer whom to wake.
        struct alignas(kCacheLine) Seat {
            std::atomic<bool> taken{false};
            std::atomic<Signal*> signal{nullptr};
            std::atomic<std::uint32_t> notifying{0};  // notifiers currently using `signal`

            void notify() noexcept {
                notifying.fetch_add(1, std::memory_order_seq_cst);
                if (Signal* s = signal.load(std::memory_order_seq_cst)) s->notify();
                notifying.fetch_sub(1, std::memory_order_release);
            }

            // On return no notifier uses the previous signal any more, so it may be destroyed.
            // Sleeps rather than yields: yielding never lets a lower-priority SCHED_FIFO notifier finish.
            void set_signal(Signal* s) noexcept {
                signal.store(s, std::memory_order_seq_cst);
                while (notifying.load(std::memory_order_seq_cst) != 0)
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        };

        template <typename T>
        struct Slot {
            // Own cache line: reader pin traffic must not false-share with the payload (or other slots).
            alignas(kCacheLine) std::atomic<std::uint32_t> pins{0};
            alignas(kCacheLine) T value;

            template <typename Factory>
            explicit Slot(Factory& make) : value(make()) {}  // prvalue -> constructed in place, T needn't be movable
        };

        // Shared by the channel and every Reader (shared_ptr), so a Reader - and any pointer it handed out -
        // stays valid even if the BroadcastChannel object is destroyed first.
        template <typename T>
        struct State {
            using SlotT = Slot<T>;

            const std::uint32_t max_readers;
            const std::uint32_t slot_count;
            SlotT* slots = nullptr;

            std::unique_ptr<Seat[]> seats;  // max_readers of them

            alignas(kCacheLine) std::atomic<std::uint64_t> latest{0};  // see pack(); seq 0 == nothing yet

            template <typename Factory>
            State(std::uint32_t reader_limit, Factory& factory)
                : max_readers(reader_limit), slot_count(reader_limit + 2) {
                if (reader_limit > kIndexMask - 2) throw std::length_error("BroadcastChannel: too many readers");
                seats = std::make_unique<Seat[]>(reader_limit);
                std::allocator<SlotT> alloc;
                slots = alloc.allocate(slot_count);  // honours alignas(64)
                std::uint32_t built = 0;
                try {
                    for (; built < slot_count; ++built) std::construct_at(slots + built, factory);
                } catch (...) {
                    while (built) std::destroy_at(slots + --built);
                    alloc.deallocate(slots, slot_count);
                    throw;
                }
            }

            ~State() {
                for (std::uint32_t i = slot_count; i-- > 0;) std::destroy_at(slots + i);
                std::allocator<SlotT>().deallocate(slots, slot_count);
            }

            State(const State&) = delete;
            State& operator=(const State&) = delete;

            // ---- reader side -------------------------------------------------------------------------

            // Pins and returns the newest slot, or nullptr if nothing was published yet or - unless
            // `allow_seen` - this reader has already consumed it.
            SlotT* try_pin(std::uint64_t& last_seen, bool allow_seen = false) {
                for (;;) {
                    const std::uint64_t l = latest.load(std::memory_order_seq_cst);
                    const std::uint64_t seq = seq_of(l);
                    if (seq == 0 || (seq == last_seen && !allow_seen)) return nullptr;
                    SlotT& s = slots[idx_of(l)];
                    s.pins.fetch_add(1, std::memory_order_seq_cst);
                    // Still the latest? Then the writer cannot be (and will not start) writing it.
                    if (latest.load(std::memory_order_seq_cst) == l) {
                        last_seen = seq;
                        return &s;
                    }
                    // Published again (or closed) in between: back off without having read anything, retry.
                    s.pins.fetch_sub(1, std::memory_order_release);
                }
            }

            static void unpin(SlotT* s) noexcept { s->pins.fetch_sub(1, std::memory_order_release); }

            // Closed, and `last_seen` was the final value. One atomic load, so the answer is definitive.
            bool drained(std::uint64_t last_seen) const {
                const std::uint64_t l = latest.load(std::memory_order_seq_cst);
                return is_closed(l) && seq_of(l) == last_seen;
            }

            // Without a deadline, waits until there is a value or the channel is closed.
            SlotT* wait_pin(std::uint64_t& last_seen, Signal& signal,
                            std::optional<std::chrono::steady_clock::time_point> deadline = std::nullopt) {
                for (;;) {
                    // Sampled before try_pin, so a value published just before the deadline isn't missed.
                    const bool expired = deadline && std::chrono::steady_clock::now() >= *deadline;
                    if (SlotT* s = try_pin(last_seen)) return s;
                    if (expired || drained(last_seen)) return nullptr;
                    if (deadline) signal.wait_until(*deadline);
                    else signal.wait();
                }
            }

            // ---- shared ------------------------------------------------------------------------------

            // Called AFTER `latest` changed.
            void notify() noexcept {
                for (std::uint32_t i = 0; i < max_readers; ++i) seats[i].notify();
            }
        };
    }  // namespace detail

    // One Reader per consumer thread. Movable (so it can be handed to std::thread), not copyable,
    // not shareable between threads.
    //
    // POINTER LIFETIME: a `const T*` returned by any read call stays valid until the NEXT read call on the
    // same Reader (whether or not that call returns data), release(), or the Reader's destruction.
    // Copy what you need to keep. The pointer pins one slot; it never blocks the writer or other readers.
    //
    // Copying a cv::Mat (`cv::Mat m = frame->image;`) does NOT keep it: the copy shares the slot's pixels,
    // which the writer will overwrite. Use clone() or copyTo(), and never draw into such a copy either -
    // other readers are looking at the same pixels.
    //
    // A moved-from Reader may only be destroyed or assigned to.
    template <typename T>
    class Reader {
        using StateT = detail::State<T>;
        using SlotT = detail::Slot<T>;

    public:
        Reader(Reader&& o) noexcept
            : state_(std::move(o.state_)), signal_(std::move(o.signal_)), seat_(std::exchange(o.seat_, nullptr)),
              last_seen_(o.last_seen_), held_(std::exchange(o.held_, nullptr)) {}

        Reader& operator=(Reader&& o) noexcept {
            if (this != &o) {
                reset();
                state_ = std::move(o.state_);
                signal_ = std::move(o.signal_);
                seat_ = std::exchange(o.seat_, nullptr);
                last_seen_ = o.last_seen_;
                held_ = std::exchange(o.held_, nullptr);
            }
            return *this;
        }

        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;
        ~Reader() { reset(); }

        // Blocks until a value this Reader hasn't consumed yet is available.
        // Returns nullptr only once the channel is closed AND nothing unseen is left
        // (an unseen final value is still delivered after close()).
        [[nodiscard]] const T* wait_and_read() {
            release();
            return take(state_->wait_pin(last_seen_, *signal_));
        }

        // Like wait_and_read(), but gives up after `timeout`. nullptr means timeout or closed;
        // use is_closed() to tell them apart.
        template <typename Rep, typename Period>
        [[nodiscard]] const T* wait_for_read(std::chrono::duration<Rep, Period> timeout) {
            using Clock = std::chrono::steady_clock;
            using Seconds = std::chrono::duration<double>;
            release();
            const auto now = Clock::now();
            // A timeout too long for the clock to represent means "forever" (now + timeout would overflow).
            if (Seconds(timeout) >= Seconds(Clock::time_point::max() - now))
                return take(state_->wait_pin(last_seen_, *signal_));
            return take(state_->wait_pin(last_seen_, *signal_, now + std::chrono::ceil<Clock::duration>(timeout)));
        }

        // Non-blocking: nullptr if there's nothing unseen right now.
        [[nodiscard]] const T* try_read() {
            release();
            return take(state_->try_pin(last_seen_));
        }

        // Non-blocking: the newest value, even if this Reader has already consumed it (it then counts as
        // consumed). nullptr only if nothing was ever published. For secondary inputs, where an older value
        // is better than none - check its timestamp.
        [[nodiscard]] const T* read_latest() {
            if (held_ && !has_new_data()) return &held_->value;
            release();
            return take(state_->try_pin(last_seen_, true));
        }

        // Drop the currently held slot early (e.g. before a long idle period). Invalidates the last pointer.
        void release() noexcept {
            if (held_) {
                StateT::unpin(held_);
                held_ = nullptr;
            }
        }

        // True if there's a published value this Reader hasn't consumed yet. Lock-free.
        [[nodiscard]] bool has_new_data() const { return detail::seq_of(state_->latest.load()) != last_seen_; }

        [[nodiscard]] bool is_closed() const { return detail::is_closed(state_->latest.load()); }

        // True once the channel is closed AND this Reader has consumed its final value.
        [[nodiscard]] bool is_drained() const { return state_->drained(last_seen_); }

        // Makes the channel wake `signal` on every publish and on close(), instead of this Reader's own one.
        // Give several Readers the same signal to let one thread wait for all of them. `signal` is notified
        // once right away, so values published earlier aren't missed.
        void set_signal(std::shared_ptr<Signal> signal) {
            assert(signal);
            seat_->set_signal(signal.get());
            signal_ = std::move(signal);
            signal_->notify();
        }

    private:
        friend class BroadcastChannel<T>;
        Reader(std::shared_ptr<StateT> state, std::shared_ptr<Signal> signal, detail::Seat* seat) noexcept
            : state_(std::move(state)), signal_(std::move(signal)), seat_(seat) {}

        const T* take(SlotT* s) noexcept {
            held_ = s;
            return s ? &s->value : nullptr;
        }

        void reset() noexcept {
            release();
            if (seat_) {
                seat_->set_signal(nullptr);
                seat_->taken.store(false, std::memory_order_release);
                seat_ = nullptr;
            }
            signal_.reset();
            state_.reset();
        }

        std::shared_ptr<StateT> state_;
        std::shared_ptr<Signal> signal_;
        detail::Seat* seat_ = nullptr;  // owned by *state_
        std::uint64_t last_seen_ = 0;
        SlotT* held_ = nullptr;
    };

    // Single-writer, multi-reader "latest value" broadcast over a preallocated slot ring.
    //
    //  * Construction allocates and constructs every slot (max_readers + 2 of them). Pass a factory to
    //    pre-size/pre-touch buffers there, e.g.  [] { return Frame{cv::Mat::zeros(720, 1280, CV_8UC3)}; }
    //    (zeros() writes every page, so no page faults happen later on the capture path).
    //  * begin_write() hands out a free slot; fill it in place; commit() publishes it. Slots are REUSED:
    //    a fresh slot still contains an old value, so overwrite everything you care about.
    //  * Exactly one thread may write at a time (misuse throws std::logic_error).
    //  * write(const T&) copies a whole value, and only exists for trivially copyable T. Types that own
    //    memory must be filled in place with write_with() or begin_write(): assigning a cv::Mat would make
    //    slots share pixels, so a later write could change a value that a Reader is still using.
    //    Inside the slot the same rule applies: cap.read(slot.image) or mat.copyTo(slot.image), not `=`.
    //  * At most `max_readers` Readers may exist at once (a destroyed Reader frees its seat).
    //  * close() (also called by the destructor) wakes all waiters; Readers may safely outlive the channel.
    //    A WriteGuard may not: finish or drop it before destroying the channel.
    template <typename T>
    class BroadcastChannel {
        using StateT = detail::State<T>;

    public:
        // Exclusive access to one free slot until commit() or destruction (destruction == abort, nothing
        // is published).
        class WriteGuard {
        public:
            WriteGuard(WriteGuard&& o) noexcept : ch_(std::exchange(o.ch_, nullptr)), idx_(o.idx_) {}
            WriteGuard(const WriteGuard&) = delete;
            WriteGuard& operator=(const WriteGuard&) = delete;
            WriteGuard& operator=(WriteGuard&&) = delete;
            ~WriteGuard() {
                if (ch_) ch_->end_write();
            }

            T& operator*() noexcept {
                assert(ch_ && "WriteGuard already committed");
                return ch_->state_->slots[idx_].value;
            }
            T* operator->() noexcept { return &**this; }

            // Publishes the slot to all readers. Returns false (and publishes nothing) if the channel is
            // closed. The guard is spent afterwards.
            [[nodiscard]] bool commit() {
                assert(ch_ && "WriteGuard already committed");
                BroadcastChannel* ch = std::exchange(ch_, nullptr);
                return ch ? ch->commit_write(idx_) : false;
            }

        private:
            friend class BroadcastChannel;
            WriteGuard(BroadcastChannel* ch, std::uint32_t idx) noexcept : ch_(ch), idx_(idx) {}

            BroadcastChannel* ch_;
            std::uint32_t idx_;
        };

        explicit BroadcastChannel(std::uint32_t max_readers)
            : BroadcastChannel(max_readers, [] { return T(); }) {}

        // `factory` is called once per slot and must return a T by value (prvalue).
        template <typename Factory>
            requires std::invocable<Factory&> && std::same_as<std::invoke_result_t<Factory&>, T>
        BroadcastChannel(std::uint32_t max_readers, Factory factory)
            : state_(std::make_shared<StateT>(max_readers, factory)) {}

        ~BroadcastChannel() {
            assert(!writing_.load() && "WriteGuard outlives its BroadcastChannel");
            close();
        }

        BroadcastChannel(BroadcastChannel&&) = delete;
        BroadcastChannel& operator=(BroadcastChannel&&) = delete;
        BroadcastChannel(const BroadcastChannel&) = delete;
        BroadcastChannel& operator=(const BroadcastChannel&) = delete;

        // If a value has already been published, this reader's first read returns it immediately.
        // Throws std::logic_error if `max_readers` Readers already exist.
        [[nodiscard]] Reader<T> make_reader() {
            auto signal = std::make_shared<Signal>();
            for (std::uint32_t i = 0; i < state_->max_readers; ++i) {
                detail::Seat& seat = state_->seats[i];
                if (seat.taken.exchange(true, std::memory_order_acquire)) continue;
                seat.set_signal(signal.get());
                return Reader<T>(state_, std::move(signal), &seat);
            }
            throw std::logic_error("BroadcastChannel: more readers than max_readers");
        }

        [[nodiscard]] WriteGuard begin_write() {
            if (writing_.exchange(true, std::memory_order_acquire))
                throw std::logic_error("BroadcastChannel: concurrent/nested write (single writer only)");
            try {
                return WriteGuard(this, find_free_slot());
            } catch (...) {
                writing_.store(false, std::memory_order_release);
                throw;
            }
        }

        bool write(const T& v)
            requires std::is_trivially_copyable_v<T>
        {
            auto g = begin_write();
            *g = v;
            return g.commit();
        }

        // fn(T&) fills the slot in place; published afterwards (not published if fn throws).
        template <typename F>
        bool write_with(F&& fn) {
            auto g = begin_write();
            std::invoke(std::forward<F>(fn), *g);
            return g.commit();
        }

        // After close(), writes are ignored and blocked readers wake up.
        void close() {
            state_->latest.fetch_or(detail::kClosedBit, std::memory_order_seq_cst);
            state_->notify();
        }

    private:
        // Safety net only: with max_readers + 2 slots a free slot always exists (see header comment), and a
        // transiently pinned slot is released within microseconds. Reaching this means a bug/UB elsewhere.
        static constexpr std::uint64_t kMaxScanRounds = 2'000'000;

        std::uint32_t find_free_slot() {
            const std::uint32_t n = state_->slot_count;
            for (std::uint64_t round = 0;; ++round) {
                // Start right after the last written slot: slots are recycled oldest-first (ring order).
                for (std::uint32_t i = 1; i <= n; ++i) {
                    const std::uint32_t j = (cursor_ + i) % n;
                    if (j == latest_idx_) continue;  // readers need the latest value
                    if (state_->slots[j].pins.load(std::memory_order_seq_cst) == 0) return j;
                }
                if (round >= kMaxScanRounds)
                    throw std::runtime_error("BroadcastChannel: no free slot (leaked reader / invariant broken)");
                std::this_thread::yield();
            }
        }

        bool commit_write(std::uint32_t idx) {
            // Only close() can change `latest` behind the writer's back, so a failed exchange means "closed".
            std::uint64_t expected = seq_ == 0 ? 0 : detail::pack(seq_, latest_idx_);
            const bool published = state_->latest.compare_exchange_strong(expected, detail::pack(seq_ + 1, idx),
                                                                          std::memory_order_seq_cst);
            if (published) {
                ++seq_;
                latest_idx_ = idx;
                cursor_ = idx;
                state_->notify();
            }
            end_write();
            return published;
        }

        void end_write() noexcept { writing_.store(false, std::memory_order_release); }

        std::shared_ptr<StateT> state_;

        // Writer-private (guarded by the single-writer rule / writing_ flag).
        std::uint64_t seq_ = 0;
        std::uint32_t latest_idx_ = 0;
        std::uint32_t cursor_ = 0;
        std::atomic<bool> writing_{false};
    };
}  // namespace mosaic::channel
