// Keeps memory ready for the GPU while there is work, and gives it free for others some time after the last. Without it the system gets a layer's weights ready when the GPU first uses
// them, 15 to 20 ms for each of Muse's (M4 Max). From macOS 15 on, before that it does nothing.
#pragma once
#import <Metal/Metal.h>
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
    static double keep();   // 180 s as today's engine has it. CORE_KEEP=seconds, 0: never ready beforehand
private:
    struct State;
    std::shared_ptr<State> state;
};

}  // namespace core
