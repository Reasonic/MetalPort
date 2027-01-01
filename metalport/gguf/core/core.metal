// In front of every kernel file.
#include <metal_stdlib>
using namespace metal;
struct Check { uint rows, stored, first, kept, turn, open, spare[2]; };
constant int rows [[function_constant(0)]];
