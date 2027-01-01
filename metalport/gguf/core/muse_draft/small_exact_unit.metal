// The output table's own scores for a few words of each row, with its weights in the order q4.rows32. For the draft's small table, which finds those words.
struct Small { int columns, numbers, eight, words, room; };
#define SE_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant int SE_WIDTH = 6656, SE_PLACE = 4224;       // bytes of 32 words x 256 inputs

// A thread makes one score: exact[row][k] = factor*(weights of word list[row][k]) times x, -INFINITY if there is no word (0xffffffff).
// It reads 104 pieces of 32 bytes, and 26 pairs (scale, rest): a weight is scale*(code - 7.5) + rest. sums: x added up for every 256 inputs.
// Groups of 256: room/256 x rows
kernel void small_exact_unit(device const uchar * weights [[buffer(1)]], device const half * inputs [[buffer(2)]], device const float * factor [[buffer(3)]], device const float * sums [[buffer(4)]],
        device const uint * list [[buffer(5)]], device float * exact [[buffer(6)]], constant Small & s [[buffer(30)]], uint2 at [[thread_position_in_grid]]) {
    if (int(at.y) >= rows || int(at.x) >= s.room) return;
    const uint place = at.y*uint(s.room) + at.x, word = list[place];
    if (word == 0xffffffffu) { exact[place] = -INFINITY; return; }
    device const uchar * w = weights + ulong(word/32)*(SE_WIDTH/256*SE_PLACE);
    device const half4 * x = (device const half4 *) (inputs + at.y*SE_WIDTH);
    const uint out = word%32;
    float v = 0;
    for (int b = 0; b < SE_WIDTH/256; ++b, w += SE_PLACE, x += 64) {
        float part = 0;
        SE_UNROLL (short c = 0; c < 4; ++c) {
            device const uchar4 * codes = (device const uchar4 *) (w + c*1024 + out*32);
            SE_UNROLL (short i = 0; i < 8; ++i) { const uchar4 two = codes[i]; part += dot(float4(two & 15), float4(x[16*c + i])) + dot(float4(two >> 4), float4(x[16*c + 8 + i])); }
        }
        const float2 pair = float2(((device const half2 *) (w + 4096))[out]);
        v += pair.x*part + (pair.y - 7.5f*pair.x)*sums[at.y*(SE_WIDTH/256) + b];
    }
    exact[place] = v*factor[at.y];
}
