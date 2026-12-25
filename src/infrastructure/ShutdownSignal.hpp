#pragma once

#include <pthread.h>
#include <signal.h>

namespace mosaic {

    // Lets main() wait for Ctrl+C or `systemctl stop`, so the pipeline can shut down in order.
    // Create it before any thread is started: new threads inherit the blocked signals, which leaves wait() as the
    // only place that receives them.
    class ShutdownSignal {
    public:
        ShutdownSignal() {
            sigemptyset(&signals_);
            sigaddset(&signals_, SIGINT);
            sigaddset(&signals_, SIGTERM);
            pthread_sigmask(SIG_BLOCK, &signals_, nullptr);
        }

        void wait() const {
            int received = 0;
            sigwait(&signals_, &received);
        }

    private:
        sigset_t signals_{};
    };

}  // namespace mosaic
