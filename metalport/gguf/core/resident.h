// Keeps memory ready for the GPU while there is work, and gives it free for others some time after the last. Without it the system gets a layer's weights ready when the GPU first uses
// them, 15 to 20 ms for each of Muse's (M4 Max). From macOS 15 on, before that it does nothing.
#pragma once
#import <Metal/Metal.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace core {

class Resident {
public:
    explicit Resident(id<MTLDevice> device);
    ~Resident();
    Resident(const Resident &) = delete;
    // What is used together, in the order of its use: a layer's weights.
    void add(const std::vector<id<MTLBuffer>> & together);
    // Called whenever work is sent, so it has to cost nothing. After a rest it gets everything ready in the background, the first parts first, and the GPU may start at once.
    // Everything may go again after `keep` seconds without such a call.
    void touch();
    void wait();            // for tests: until what touch() asked for is done
    // The system drops what is ready 1 to 2 s after the last work, so it is asked for again twice a second until `keep` seconds have passed. Muse's prompt after 5 s of rest: 190 tokens 903 ms without,
    // 700 with it, and 645 right behind another prompt (M4 Max, all units). 180 tokens 1,384, 1,258 and 1,258 (M5, the GPU alone). One call: 0.07 ms of the processor. False: asked for once, for trials (CORE_RENEW=0)
    void renew(bool on);
    struct Cost { uint64_t times, processor, whole; };       // of asking again: how often, ns of processor time and ns until it was done, all together
    Cost cost() const;
    static double keep();   // 180 s as today's engine has it. CORE_KEEP=seconds, 0: never ready beforehand
private:
    struct State;
    std::shared_ptr<State> state;
};

}  // namespace core
