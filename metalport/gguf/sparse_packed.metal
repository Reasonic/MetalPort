// The index pass preserves the exact half bits in the high word.
// Negative finite biases set the sign bit, so only -1 marks padding.
const int entry = pidx[block + tiisg];
const bool live = entry != -1;
const int count = simd_sum(int(live));
if (count == 0) break;
const uint row = args.mp_packed ? uint(entry) & 0xffffu : uint(entry);
const float bias = !live ? -MAXHALF : (args.mp_packed
    ? float(as_type<half>(ushort(uint(entry) >> 16)))
    : float(pm_base[row]));
if (simd_max(bias) <= -MAXHALF) continue;

// One lane computes both offsets for a selected key. For wider caches
// shuffle the full row instead and multiply by the 64-bit stride later.
const uint kpos = args.mp_packed ? row*uint(args.nb11) : row;
const uint vpos = args.mp_packed ? row*uint(args.nb21) : row;
