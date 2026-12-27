#pragma once

#include <semaphore.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <system_error>

namespace mosaic::channel {

    // Wakes ONE sleeping thread. Any number of threads may call notify(); only one thread may wait.
    //
    // A notification is sticky: if it arrives while nobody is waiting, the next wait returns immediately.
    // Repeated notifications collapse into one. So this loop can never miss an event:
    //
    //   for (;;) { if (check_state()) break; signal.wait(); }
    //
    // Waits may also return early, so always re-check the state afterwards.
    //
    // Built on a POSIX semaphore because sem_post() takes no lock on Linux: a low-priority reader that gets
    // preempted can't hold up a high-priority writer, which a mutex + condition_variable would allow.
    class Signal {
    public:
        Signal() {
            if (sem_init(&sem_, 0, 0) != 0)
                throw std::system_error(errno, std::generic_category(), "Signal: sem_init");
        }
        ~Signal() { sem_destroy(&sem_); }

        Signal(const Signal&) = delete;
        Signal& operator=(const Signal&) = delete;

        // Change the state the waiter checks BEFORE calling this.
        void notify() noexcept {
            // Only the false -> true transition posts, so the semaphore count never exceeds 1.
            if (!pending_.exchange(true, std::memory_order_seq_cst)) sem_post(&sem_);
        }

        void wait() noexcept {
            while (sem_wait(&sem_) != 0) {
                if (errno != EINTR) return;
            }
            consume();
        }

        void wait_until(std::chrono::steady_clock::time_point deadline) noexcept {
            using namespace std::chrono;
            // Sleep an hour at most, so that far-away deadlines can't overflow a timespec. Callers loop anyway.
            const auto now = steady_clock::now();
            const auto wake_at = std::min(deadline, now + hours(1));
#ifdef __linux__  // sem_clockwait needs glibc 2.30+ (Raspberry Pi OS Bullseye or newer)
            // steady_clock is CLOCK_MONOTONIC here, so wall-clock corrections don't affect the timeout.
            const timespec ts = to_timespec(wake_at.time_since_epoch());
            const int rc = sem_clockwait(&sem_, CLOCK_MONOTONIC, &ts);
#else
            const auto remaining = std::max(wake_at - now, steady_clock::duration::zero());
            const timespec ts = to_timespec(system_clock::now().time_since_epoch() + remaining);
            const int rc = sem_timedwait(&sem_, &ts);
#endif
            if (rc == 0) consume();
        }

    private:
        // Must read the notifier's `true` (hence exchange, not store): that is what makes the state written
        // before a collapsed notify() visible to the re-check that follows.
        void consume() noexcept { pending_.exchange(false, std::memory_order_seq_cst); }

        template <typename Rep, typename Period>
        static timespec to_timespec(std::chrono::duration<Rep, Period> since_epoch) noexcept {
            const auto s = std::chrono::duration_cast<std::chrono::seconds>(since_epoch);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(since_epoch - s);
            timespec ts{};
            ts.tv_sec = static_cast<decltype(ts.tv_sec)>(s.count());
            ts.tv_nsec = static_cast<decltype(ts.tv_nsec)>(ns.count());
            return ts;
        }

        sem_t sem_{};
        std::atomic<bool> pending_{false};
    };

}  // namespace mosaic::channel
