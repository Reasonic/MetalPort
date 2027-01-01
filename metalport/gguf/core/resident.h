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
    // Work begins: get everything ready in the background, the first parts first. Returns at once, the GPU may start.
    void use();
    // Work ended: everything may go after `keep` seconds without use.
    void rest();
    void wait();            // for tests: until what use() asked for is done
    static double keep();   // 180 s as today's engine has it. CORE_KEEP=seconds, 0: never ready beforehand
private:
    struct State;
    std::shared_ptr<State> state;
};

}  // namespace core
