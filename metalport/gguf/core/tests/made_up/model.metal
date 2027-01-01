// A made-up model for tests/rounds.mm. What a row sees are the last three tokens of its text, read through the lines and the stored blocks, so a
// wrong position, a wrong parent or a row left at the wrong place changes its scores. hash() and likely() are also in the test, in C++.
#define LAYERS 2
#define PARTS 2
#define BLOCK 256
#define BYTES 32
struct Blocks { device uchar * at; };
static uint hash(uint a, uint b) { a ^= b*0x9E3779B1u; a ^= a >> 15; a *= 0x85EBCA77u; a ^= a >> 13; a *= 0xC2B2AE3Du; return a ^ a >> 16; }
static uint seen(uint token, uint before, uint first, uint place) { return hash(hash(hash(token, before), first), place); }
static uint likely(uint h, uint words) { return hash(h, 12345)%words; }
static device uint * stored_at(device const Blocks * table, uint stretch, uint place) { return (device uint *) (table[place/BLOCK].at + (stretch*BLOCK + place%BLOCK)*BYTES); }
// What a row behind `row` rows of lines sees. place: of its token
static uint look(device const Line * lines, device const Blocks * table, uint stored, uint row) {
    uint t[3] = {0, 0, 0}, n = 0, at = row;
    for (;;) { t[n++] = lines[at].token; if (n == 3 || !lines[at].depth) break; at = lines[at].parent; }
    for (uint i = 1; n < 3; ++n, ++i) t[n] = stored >= i ? *stored_at(table, (stored + i)%(LAYERS*PARTS), stored - i) : 0;
    return seen(t[0], t[1], t[2], stored + lines[row].depth);
}

kernel void made_store(constant Check & check [[buffer(0)]], device const Line * lines [[buffer(1)]], device const Blocks * table [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    device uint * to = stored_at(table, at.y, check.stored + at.x);
    for (uint i = 0; i < BYTES/4; ++i) to[i] = lines[check.row + at.x].token;
}
kernel void made_scores(constant Check & check [[buffer(0)]], device const Line * lines [[buffer(1)]], device const Blocks * table [[buffer(2)]], device float * scores [[buffer(3)]],
        constant uint & words [[buffer(30)]], uint2 at [[thread_position_in_grid]]) {
    const uint h = look(lines + check.row, table, check.stored, at.y);
    scores[(check.row + at.y)*words + at.x] = float(hash(h, at.x) >> 20)*(6.0f/4096) + (at.x == likely(h, words) ? 6 : 0);
}
// Guesses for the next check: mostly the likely token, sometimes nonsense, in a tree. One thread
kernel void made_guess(device Check & next [[buffer(1)]], device Line * all [[buffer(2)]], device const Blocks * table [[buffer(3)]], constant uint2 & a [[buffer(30)]]) {
    if (!next.rows) return;
    const uint words = a.x, each = a.y;
    device Line * lines = all + next.row;
    for (uint i = 1; i < each; ++i) {
        const uint luck = hash(next.stored, i), parent = luck%4 ? i - 1 : luck/4%i;
        const uint h = look(lines, table, next.stored, parent);
        uint token = luck/64%5 ? likely(h, words) : luck%words;
        for (uint j = 1; j < i; ++j) if (lines[j].parent == parent && lines[j].token == token) token = luck/7%words;
        lines[i] = Line{token, lines[parent].depth + 1, parent, lines[parent].sees | 1u << i};
    }
    next.rows = each - hash(next.stored, 99)%2*(each > 1);      // not always all of them
}
