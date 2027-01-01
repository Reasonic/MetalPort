// A GGUF file's list of tensors, and reading them.
#include "engine.h"
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace core {

struct Type { const char * name; int values, bytes; };
static const std::map<uint32_t, Type> types = {{0, {"F32", 1, 4}}, {1, {"F16", 1, 2}}, {8, {"Q8_0", 32, 34}}, {12, {"Q4_K", 256, 144}}, {13, {"Q5_K", 256, 176}},
    {14, {"Q6_K", 256, 210}}, {20, {"IQ4_NL", 32, 18}}, {23, {"IQ4_XS", 256, 136}}, {30, {"BF16", 1, 2}}};

size_t row_bytes(const std::string & type, int64_t values) {
    for (const auto & [id, t] : types) if (type == t.name) { need(values % t.values == 0, "row length"); return size_t(values/t.values*t.bytes); }
    fail("unknown type %s", type.c_str());
}

namespace {
struct Reader {
    FILE * f;
    void bytes(void * to, size_t n) { need(fread(to, 1, n, f) == n, "the file ends too early"); }
    template<class T> T get() { T v; bytes(&v, sizeof v); return v; }
    std::string text() { const auto n = get<uint64_t>(); need(n < 1 << 28, "not a GGUF file"); std::string s(n, 0); bytes(s.data(), n); return s; }
    double value(uint32_t kind) {                   // lists are skipped
        switch (kind) {
            case 0: return get<uint8_t>();   case 1: return get<int8_t>();   case 2: return get<uint16_t>(); case 3: return get<int16_t>();
            case 4: return get<uint32_t>();  case 5: return get<int32_t>();  case 6: return get<float>();    case 7: return get<uint8_t>();
            case 8: text(); return 0;
            case 9: { const auto inner = get<uint32_t>(); const auto n = get<uint64_t>(); for (uint64_t i = 0; i < n; ++i) value(inner); return 0; }
            case 10: return double(get<uint64_t>()); case 11: return double(get<int64_t>()); case 12: return get<double>();
        }
        fail("unknown kind of value %u", kind);
    }
};
}

// A split model: name-00001-of-00002.gguf and so on. The first part is the one to open, and has the keys
File::File(const std::string & path) {
    open(path);
    const int parts = numbers.count("split.count") ? int(numbers["split.count"]) : 1;
    if (parts < 2) return;
    char first[32], next[32];
    snprintf(first, sizeof first, "-00001-of-%05d", parts);
    const auto at = path.rfind(first);
    need(at != std::string::npos, "a model in several files is opened by its first one");
    for (int i = 2; i <= parts; ++i) { snprintf(next, sizeof next, "-%05d-of-%05d", i, parts); open(std::string(path).replace(at, strlen(first), next)); }
}
void File::open(const std::string & path) {
    const int part = int(direct.size());
    std::vector<std::string> own;
    Reader r{fopen(path.c_str(), "rb")};
    if (!r.f) fail("cannot open %s", path.c_str());
    const auto magic = r.get<uint32_t>(), version = r.get<uint32_t>();
    need(magic == 0x46554747 && version == 3, "need a GGUF file of version 3");
    const auto count = r.get<uint64_t>();
    const auto keys = r.get<uint64_t>();
    for (uint64_t i = 0; i < keys; ++i) {
        const auto name = r.text();
        const auto kind = r.get<uint32_t>();
        if (kind == 8) { texts[name] = r.text(); continue; }
        if (kind != 9) { const double v = r.value(kind); if (!part) numbers[name] = v; continue; }
        const auto inner = r.get<uint32_t>();
        const auto n = r.get<uint64_t>();
        const bool few = n <= 4096 && inner != 8 && inner != 9;
        for (uint64_t k = 0; k < n; ++k) { const double v = r.value(inner); if (few) lists[name].push_back(v); }
    }
    for (uint64_t i = 0; i < count; ++i) {
        const auto name = r.text();
        Place p{"", {1, 1, 1}, 0, 0, part};
        const auto n = r.get<uint32_t>();
        need(n >= 1 && n <= 3, "a tensor with more than three sizes");
        for (uint32_t d = 0; d < n; ++d) p.ne[d] = r.get<int64_t>();
        const auto kind = types.find(r.get<uint32_t>());
        if (kind == types.end()) fail("%s has a type this engine doesn't know", name.c_str());
        p.type = kind->second.name;
        p.at = r.get<uint64_t>();
        p.bytes = row_bytes(p.type, p.ne[0])*size_t(p.ne[1]*p.ne[2]);
        tensors[name] = p;
        own.push_back(name);
    }
    const size_t start = (size_t(ftello(r.f)) + 31)/32*32;
    fclose(r.f);
    direct.push_back(::open(path.c_str(), O_RDONLY));
    cached.push_back(::open(path.c_str(), O_RDONLY));
    struct stat s;
    need(direct.back() >= 0 && cached.back() >= 0 && !fstat(direct.back(), &s), "cannot open the file again");
    fcntl(direct.back(), F_NOCACHE, 1);
    for (const auto & name : own) { auto & p = tensors[name]; p.at += start; if (p.at + p.bytes > size_t(s.st_size)) fail("%s is cut off", name.c_str()); }
}
File::~File() { for (const auto * list : {&direct, &cached}) for (int f : *list) ::close(f); }

void File::read(const Place & place, void * to) const {
    for (size_t done = 0; done < place.bytes;) {
        const ssize_t n = pread(direct[size_t(place.part)], (char *) to + done, std::min<size_t>(place.bytes - done, 32 << 20), off_t(place.at + done));
        need(n > 0, "reading the model failed");
        done += size_t(n);
    }
}

void File::row(const Place & place, int64_t number, float * to) const {
    need(number >= 0 && number < place.ne[1], "row number");
    const size_t bytes = row_bytes(place.type, place.ne[0]), blocks = size_t(place.ne[0]/256);
    std::vector<uint8_t> all(bytes);
    need(pread(cached[size_t(place.part)], all.data(), bytes, off_t(place.at + size_t(number)*bytes)) == ssize_t(bytes), "reading a row failed");
    const bool five = place.type == "Q5_K";
    need(five || place.type == "Q4_K", "rows are read from Q4_K and Q5_K only");
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t * q = all.data() + b*(five ? 176 : 144), * s = q + 4, * high = q + 16, * low = q + (five ? 48 : 16);
        __fp16 d, least;
        memcpy(&d, q, 2); memcpy(&least, q + 2, 2);
        for (int j = 0; j < 8; ++j) {
            const int scale = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4, shift = j < 4 ? s[j + 4] & 63 : s[j + 4] >> 4 | (s[j] >> 6) << 4;
            for (int i = 0; i < 32; ++i) *to++ = float(d)*float(scale)*float((low[j/2*32 + i] >> 4*(j & 1) & 15) + (five ? (high[i] >> j & 1)*16 : 0)) - float(least)*float(shift);
        }
    }
}

}  // namespace core
