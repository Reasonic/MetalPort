// t_file_damage FOLDER MODEL.gguf [TIMES]: the reader of model files with damaged ones. Processor only, no Metal.
// It makes a file with the beginning of MODEL and nothing but zeros behind it (sparse, so it needs no room), and damages that: cut off at many places, and TIMES times (2,000) with one to
// four changed bytes among its first keys, its last keys or its list of weights. Each has to be read with all weights inside the file, or refused with a message, within a second.
// A crash ends the program, so build it with -fsanitize=address,undefined:
//   clang++ -std=c++20 -fobjc-arc -g -O1 -fsanitize=address,undefined -mmacosx-version-min=13.0 -I../../../metalport/gguf/core t_file_damage.mm ../../../metalport/gguf/core/file.mm -framework Foundation -framework Metal -o OUT
#include "../../../metalport/gguf/core/engine.h"
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

namespace core { void fail(const char * format, ...) { char text[1024]; va_list l; va_start(l, format); vsnprintf(text, sizeof text, format, l); va_end(l); throw Failure(text); } }
using namespace core;

static std::map<std::string, int> said;
static double slowest = 0;
static int bad = 0;
// 1: read, 0: refused
static int look(const std::string & path, uint64_t size, const char * what) {
    const auto from = std::chrono::steady_clock::now();
    int good = 0;
    try {
        const File f(path);
        for (const auto & [name, p] : f.tensors) if (!p.bytes || p.at > size || p.bytes > size - p.at) { printf("NOT GOOD: %s: %s lies outside the file\n", what, name.c_str()); ++bad; break; }
        good = 1;
    } catch (const Failure & x) {
        std::string text = x.what();
        if (text.empty()) { printf("NOT GOOD: %s: refused without a reason\n", what); ++bad; }
        ++said[text.substr(0, 62)];
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    slowest = std::max(slowest, ms);
    if (ms > 1000) { printf("NOT GOOD: %s took %.0f ms\n", what, ms); ++bad; }
    return good;
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    const std::string model = argv[2], path = std::string(argv[1]) + "/damaged.gguf";
    uint64_t start = ~0ull;
    { const File f(model); for (const auto & [name, p] : f.tensors) if (!p.part) start = std::min<uint64_t>(start, p.at); }
    struct stat s;
    stat(model.c_str(), &s);
    const uint64_t size = uint64_t(s.st_size);
    std::vector<char> head(start);
    const int from = open(model.c_str(), O_RDONLY), to = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (from < 0 || to < 0 || pread(from, head.data(), start, 0) != ssize_t(start) || pwrite(to, head.data(), start, 0) != ssize_t(start) || ftruncate(to, off_t(size))) { perror("the file for the test"); return 2; }
    printf("%.1f MB in front of the weights, the file has %.2f GB\n", double(start)/1e6, double(size)/1e9);
    if (!look(path, size, "the whole file")) { printf("NOT GOOD: the whole file is refused: %s\n", said.begin()->first.c_str()); return 1; }

    std::mt19937_64 random(7);
    int cut = 0;
    for (int i = 0; i < 400; ++i) {
        const uint64_t n = i < 40 ? uint64_t(i) : i < 200 ? random()%start : i < 260 ? start - 1 - random()%4096 : i < 399 ? start + random()%(size - start) : size - 1;
        if (ftruncate(to, off_t(n))) return 2;
        if (look(path, n, ("cut to " + std::to_string(n)).c_str())) { printf("NOT GOOD: read although it was cut to %llu\n", n); ++bad; }
        ++cut;
        if (n < start && pwrite(to, head.data(), start, 0) != ssize_t(start)) return 2;
    }
    if (ftruncate(to, off_t(size))) return 2;
    const int times = argc > 3 ? atoi(argv[3]) : 2000;
    int read = 0;
    for (int i = 0; i < times; ++i) {
        const int n = 1 + int(random()%4);
        std::vector<uint64_t> places;
        for (int k = 0; k < n; ++k) {
            const uint64_t at = i%3 == 0 ? random()%std::min<uint64_t>(4096, start) : i%3 == 1 ? start - 1 - random()%std::min<uint64_t>(65536, start) : random()%start;
            const char c = random()%3 ? char(random()) : char(random()%2 ? 0xff : 0x7f);
            places.push_back(at);
            if (pwrite(to, &c, 1, off_t(at)) != 1) return 2;
        }
        read += look(path, size, ("change " + std::to_string(i)).c_str());
        for (const uint64_t at : places) if (pwrite(to, head.data() + at, 1, off_t(at)) != 1) return 2;
    }
    if (!look(path, size, "the whole file again")) { printf("NOT GOOD: the whole file is refused at the end\n"); ++bad; }
    close(to); unlink(path.c_str());
    for (const auto & [text, count] : said) printf("%5d  %s\n", count, text.c_str());
    printf("%s: %d files cut off, %d changed (%d of them could still be read, with all weights inside). The slowest took %.0f ms\n", bad ? "FAILED" : "good", cut, times, read, slowest);
    return bad != 0;
}
