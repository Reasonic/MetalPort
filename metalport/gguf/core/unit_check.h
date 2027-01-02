// The matrix unit (M5) checked at the engine's start: products of known whole numbers, whose sums must be exactly right.
//
// Apple leaves it open which lane holds which number of the unit's matrices. Most of our kernels load four neighbours at once (q4_unit.metalh), and the INT8 kernels take two products of a tile to have the same
// places (q4_unit8.metalh). Both were measured on an M5. On an M4 Max, macOS 26, the places are others: every sum is wrong there and no error shows it, so a later system or chip could do the same to us.
//
// unit_check.metal has every matmul2d_descriptor that a kernel of ours uses. Whoever writes one with another descriptor adds it there: validation/gguf/core/t_unit_check.mm looks for forgotten ones.
#pragma once
#include <string>
#include <vector>

namespace core {
struct Engine;
struct UnitSums { std::string name; int wrong = 0, of = 0; };       // one combination of number types and shapes
// How FP16 times FP16 is loaded: as our kernels do it, each number where the unit says (right on every chip), or in a wrong order. OTHER: as our kernels do it, and one number of each matrix is not the one that the sums
// were calculated with. The last three are for tests
enum class UnitLoad { ours, each, turned, other };
// Empty, and `error` says why, if it couldn't run. On any thread
std::vector<UnitSums> unit_sums(const Engine & engine, UnitLoad load, std::string & error);
// Empty: everything is right. Otherwise a few words for the log. If it couldn't run, it is tried once more. failing, for tests: so many tries don't run
std::string unit_check(const Engine & engine, UnitLoad load = UnitLoad::ours, int failing = 0);
}  // namespace core
