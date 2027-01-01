// Linked into every test program, so that none of them tests another way than it was asked for. Programs that build_core.sh doesn't build: add this file to their sources.
//  - A kernel file that doesn't compile ends the program with an error, instead of a fall back to other ways.
//  - At its end the program says which ways it really used, and with how many rows. That is also true if one way hands over to another by itself, which Model::list can't know.
//  - A way that CORE_ONLY asks for and that was never used is an error. The plain way may stand behind another one of its part as the fall back.
#include "../../../metalport/gguf/core/engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unistd.h>

using namespace core;
static std::vector<std::string> names(const char * variable) {
    std::vector<std::string> list;
    for (std::string all = getenv(variable) ? getenv(variable) : ""; !all.empty();) { const auto at = all.find(','); if (at) list.push_back(all.substr(0, at)); all = at == std::string::npos ? "" : all.substr(at + 1); }
    return list;
}
static void report() {
    std::map<std::string, const Way *> by_name;
    std::string line;
    for (const auto & w : ways()) {
        by_name[w.name] = &w;
        const uint64_t bits = *w.used;
        if (!bits) continue;
        line += std::string(line.empty() ? "" : ", ") + w.name + " with ";
        bool more = false;
        for (int n = 1; n < 64; ++n) if (bits >> n & 1) {
            int to = n;
            while (to < 63 && bits >> (to + 1) & 1) ++to;
            line += (more ? "+" : "") + std::to_string(n) + (to > n ? "-" + std::to_string(to) : "");
            more = true; n = to;
        }
        if (bits & 1) line += more ? "+64 and more" : "64 and more";
    }
    if (line.empty()) return;                       // nothing was calculated
    bool bad = false;
    fflush(stdout);
    fprintf(stderr, "really used, with these numbers of rows: %s\n", line.c_str());
    const auto asked = names("CORE_ONLY");
    for (const auto & name : asked) {
        const auto it = by_name.find(name);
        if (it == by_name.end()) { fprintf(stderr, "NOT GOOD: CORE_ONLY asks for %s, and there is no such way\n", name.c_str()); bad = true; continue; }
        if (*it->second->used) continue;
        bool behind = false;                        // the plain way, and another one that was asked for did it all
        if (name.size() > 6 && name.substr(name.size() - 6) == ".plain") for (const auto & other : asked) if (const auto o = by_name.find(other); o != by_name.end()) behind |= !strcmp(o->second->part, it->second->part) && *o->second->used;
        if (!behind) { fprintf(stderr, "NOT GOOD: CORE_ONLY asks for %s, but it was never used\n", name.c_str()); bad = true; }
    }
    for (const auto & name : names("CORE_NO")) if (name != "none" && !by_name.count(name)) fprintf(stderr, "CORE_NO names %s, and there is no such way\n", name.c_str());
    if (bad) { fflush(nullptr); _exit(1); }
}
// The list of ways exists before `report` is put on the list of what happens at the end, so it's still there then
static struct Strict { Strict() { ways(); strict = true; atexit(report); } } on;
