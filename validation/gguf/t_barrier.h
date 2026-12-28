// A barrier for CPU tests in which many threads stand in for a few GPU cores. Waiting threads sleep.
// Programs with std::barrier did not finish on a Mac with few cores.
#pragma once
#include <condition_variable>
#include <mutex>
class Barrier {
    std::mutex lock; std::condition_variable wake; const int size; int missing; unsigned round = 0;
public:
    explicit Barrier(int n) : size(n), missing(n) {}
    void arrive_and_wait() {
        std::unique_lock hold(lock);
        if (--missing == 0) { missing = size; ++round; hold.unlock(); wake.notify_all(); return; }
        wake.wait(hold, [&, mine = round] { return round != mine; });
    }
};
