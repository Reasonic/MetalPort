// In front of every kernel file. The rules are in core.h.
#include <metal_stdlib>
using namespace metal;
struct Check { uint rows, stored, first, kept, turn, open, row, spare; };
constant int rows [[function_constant(0)]];
