#pragma once

#include <pthread.h>

#ifdef __linux__
#include <sched.h>
#endif

#include <iostream>
#include <string>

namespace mosaic {

    // Names the calling thread and pins it to `cpu` (-1 = don't pin). Failures are reported, never fatal.
    // Pinning is Linux-only; elsewhere (development machines) the request is reported and ignored.
    inline void setup_current_thread(const std::string& name, int cpu) {
        pthread_setname_np(pthread_self(), name.substr(0, 15).c_str());  // Linux rejects names over 15 chars
        if (cpu < 0) return;
#ifdef __linux__
        if (cpu >= CPU_SETSIZE) {
            std::cerr << "[" << name << "] CPU " << cpu << " is out of range, not pinning\n";
            return;
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (const int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set); rc != 0)
            std::cerr << "[" << name << "] could not pin to CPU " << cpu << " (error " << rc << ")\n";
#else
        std::cerr << "[" << name << "] CPU pinning is only supported on Linux, ignoring cpu " << cpu << "\n";
#endif
    }

}  // namespace mosaic
