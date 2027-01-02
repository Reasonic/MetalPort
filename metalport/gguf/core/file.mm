// A GGUF file's list of tensors, and reading them.
#include "engine.h"
#include <cstring>
#include <memory>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace core {

struct Type { const char * name; int values, bytes; };
static const std::map<uint32_t, Type> types = {{0, {"F32", 1, 4}}, {1, {"F16", 1, 2}}, {8, {"Q8_0", 32, 34}}, {12, {"Q4_K", 256, 144}}, {13, {"Q5_K", 256, 176}},
    {14, {"Q6_K", 256, 210}}, {20, {"IQ4_NL", 32, 18}}, {23, {"IQ4_XS", 256, 136}}, {30, {"BF16", 1, 2}}};

size_t row_bytes(const std::string & type, int64_t values) {
    for (const auto & [id, t] : types) if (type == t.name) { need(values % t.values == 0, "The model file is damaged: a weight's rows have an impossible length"); return size_t(values/t.values*t.bytes); }
    fail("unknown type %s", type.c_str());
}

namespace {
// Every size is held against what is left of the file before anything is read, so a damaged file is refused at once
struct Reader {
    std::unique_ptr<FILE, int (*)(FILE *)> f;
    uint64_t left;
    void bytes(void * to, uint64_t n) { need(n <= left && fread(to, 1, n, f.get()) == n, "The model file is damaged or incomplete: it ends too early"); left -= n; }
    template<class T> T get() { T v; bytes(&v, sizeof v); return v; }
    std::string text() { const auto n = get<uint64_t>(); need(n <= left && n < 1 << 28, "The model file is damaged: a text in it is too long"); std::string s(n, 0); bytes(s.data(), n); return s; }
    static uint64_t size(uint32_t kind) { switch (kind) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; } return 0; }
    double value(uint32_t kind) {
        switch (kind) {
            case 0: return get<uint8_t>();   case 1: return get<int8_t>();   case 2: return get<uint16_t>(); case 3: return get<int16_t>();
            case 4: return get<uint32_t>();  case 5: return get<int32_t>();  case 6: return get<float>();    case 7: return get<uint8_t>();
            case 10: return double(get<uint64_t>()); case 11: return double(get<int64_t>()); case 12: return get<double>();
        }
        fail("The model file is damaged, or newer than this engine: it has a value of kind %u", kind);
    }
    std::vector<double> list() {                    // empty for texts and for long lists
        const auto kind = get<uint32_t>();
        const auto n = get<uint64_t>();
        std::vector<double> v;
        if (kind == 8) { need(n <= left/8, "The model file is damaged: a list in it is too long"); for (uint64_t i = 0; i < n; ++i) text(); return v; }
        const uint64_t each = size(kind);
        if (!each) fail("The model file is damaged, or newer than this engine: it has a list of kind %u", kind);
        need(n <= left/each, "The model file is damaged: a list in it is too long");
        if (n <= 4096) for (uint64_t i = 0; i < n; ++i) v.push_back(value(kind));
        else { need(!fseeko(f.get(), off_t(n*each), SEEK_CUR), "reading the model failed"); left -= n*each; }
        return v;
    }
};
}

// A split model: name-00001-of-00002.gguf and so on. The first part is the one to open, and has the keys
File::File(const std::string & path) {
    open(path);
    const double said = numbers.count("split.count") ? numbers["split.count"] : 1;
    need(said >= 0 && said <= 1000, "The model file is damaged: its number of parts");
    const int parts = int(said);
    if (parts < 2) return;
    char first[32], next[32];
    snprintf(first, sizeof first, "-00001-of-%05d", parts);
    const auto at = path.rfind(first);
    need(at != std::string::npos, "This model is in several files. Choose the first one, its name ends in -00001-of-...");
    for (int i = 2; i <= parts; ++i) { snprintf(next, sizeof next, "-%05d-of-%05d", i, parts); open(std::string(path).replace(at, strlen(first), next)); }
}
void File::open(const std::string & path) {
    const int part = int(direct.size());
    std::vector<std::string> own;
    Reader r{{fopen(path.c_str(), "rb"), fclose}, 0};
    struct stat s;
    if (!r.f || fstat(fileno(r.f.get()), &s) || !S_ISREG(s.st_mode)) fail("The model file can't be opened (%s)", r.f ? "it is no file" : strerror(errno));
    const uint64_t size = r.left = uint64_t(s.st_size);
    need(size >= 24 && r.get<uint32_t>() == 0x46554747, "This is not a GGUF model file");
    need(r.get<uint32_t>() == 3, "This engine reads GGUF files of version 3 only");
    const auto count = r.get<uint64_t>(), keys = r.get<uint64_t>();
    need(count <= r.left/24 && keys <= r.left/12, "The model file is damaged: its list of contents is too long");
    for (uint64_t i = 0; i < keys; ++i) {
        const auto name = r.text();
        const auto kind = r.get<uint32_t>();
        if (kind == 8) texts[name] = r.text();
        else if (kind == 9) { auto v = r.list(); if (!v.empty()) lists[name] = std::move(v); }
        else { const double v = r.value(kind); if (!part) numbers[name] = v; }
    }
    for (uint64_t i = 0; i < count; ++i) {
        const auto name = r.text();
        Place p{"", {1, 1, 1}, 0, 0, part};
        const auto n = r.get<uint32_t>();
        need(n >= 1 && n <= 3, "The model file is damaged, or for another engine: a weight has no or more than three sizes");
        for (uint32_t d = 0; d < n; ++d) { p.ne[d] = r.get<int64_t>(); need(p.ne[d] > 0 && uint64_t(p.ne[d]) <= size, "The model file is damaged: a weight has an impossible size"); }
        const auto type = r.get<uint32_t>();
        const auto kind = types.find(type);
        if (kind == types.end()) fail("This engine doesn't know the number format of %s in this model file (%u)", name.c_str(), type);
        p.type = kind->second.name;
        p.at = r.get<uint64_t>();
        const uint64_t row = row_bytes(p.type, p.ne[0]), rows = uint64_t(p.ne[1]);
        if (row > size || rows > size/row || uint64_t(p.ne[2]) > size/row/rows) fail("The model file is damaged or incomplete: %s doesn't fit into it", name.c_str());
        p.bytes = row*rows*uint64_t(p.ne[2]);
        if (!tensors.emplace(name, p).second) fail("The model file is damaged: it has %s twice", name.c_str());
        own.push_back(name);
    }
    uint64_t line = 32;
    if (const auto a = numbers.find("general.alignment"); a != numbers.end()) { need(a->second >= 8 && a->second <= 65536 && a->second == double(uint64_t(a->second)) && !(uint64_t(a->second) & (uint64_t(a->second) - 1)), "The model file is damaged: general.alignment"); line = uint64_t(a->second); }
    const uint64_t start = (size - r.left + line - 1)/line*line;
    r.f.reset();
    direct.push_back(::open(path.c_str(), O_RDONLY));
    cached.push_back(::open(path.c_str(), O_RDONLY));
    need(direct.back() >= 0 && cached.back() >= 0, "The model file can't be opened a second time");
    fcntl(direct.back(), F_NOCACHE, 1);
    for (const auto & name : own) {
        auto & p = tensors[name];
        if (start > size || p.bytes > size - start || p.at > size - start - p.bytes || p.at%line) fail("The model file is incomplete or damaged: %s is cut off", name.c_str());
        p.at += start;
    }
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
