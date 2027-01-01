// Chats with several turns for the accuracy of long Muse prompts: what the places of a chat are, and how far scores are from stock's. For muse_chats.cpp and t_muse_chats.mm.
// A chats file has lines "NAME q id id ..." (a question with everything around it, the first one with the system's text) and "NAME a id id ..." (its answer, without the end token), in turns.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace chats {

constexpr int END = 200008, TURN = 200022, USER = 1556, TEXT = 200023, MODEL = 140680;      // Muse's tokens around a turn
constexpr int DOCUMENT = 900, BEFORE = 1000, TOP = 512;     // tokens of the text in the first question. Counted are turns behind at least so many tokens. Scores of stock that are kept for each place

struct Place { int at; char group; int turn, inside; };     // the scores of token `at` say the next one. a: in an answer, u: in the user's words, d: in the first question's text. inside: tokens of it before the next one
struct Chat { std::string name; std::vector<int32_t> ids; std::vector<int> cuts; std::vector<Place> places; };       // cuts: the ends of the questions, where a chat goes on behind what is stored

inline void need(bool ok, const std::string & what) { if (!ok) { printf("%s\n", what.c_str()); exit(1); } }
inline std::vector<Chat> read(const char * name) {
    std::ifstream f(name);
    std::vector<Chat> all;
    bool question = false;
    int turn = 0;
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line);
        std::string who, what;
        s >> who >> what;
        std::vector<int32_t> ids;
        for (int id; s >> id;) ids.push_back(id);
        need((what == "q" || what == "a") && !ids.empty(), "a line of the chats: " + line.substr(0, 60));
        if (all.empty() || all.back().name != who) { need(what == "q" && !question, "a chat begins with a question"); all.push_back({who, {}, {}, {}}); turn = 0; }
        else need((what == "a") == question, "questions and answers in turns");
        auto & c = all.back();
        question = what == "q";
        if (question && turn) c.ids.push_back(END);
        const int from = int(c.ids.size()), to = from + int(ids.size());
        c.ids.insert(c.ids.end(), ids.begin(), ids.end());
        if (question) {
            need(ids.size() > 6 && ids.back() == MODEL, "the end of a question");
            if (!turn) { need(to > BEFORE, c.name + ": a longer first question"); for (int i = to - 3 - DOCUMENT; i < to - 3; i += 4) c.places.push_back({i - 1, 'd', 0, i - (to - 3 - DOCUMENT)}); }
            else for (int i = from + 3; i < to - 3; ++i) c.places.push_back({i - 1, 'u', turn, i - from - 3});
            c.cuts.push_back(to);
        } else {
            if (turn) for (int i = from; i < to; ++i) c.places.push_back({i - 1, 'a', turn, i - from});
            ++turn;
        }
    }
    need(!all.empty() && !question, "the chats end with an answer");
    return all;
}

struct Stock { float next, rest; int best; struct { int id; float value; } top[TOP]; };     // log probabilities: of the next token, of all behind the first TOP together, and of those
struct Far { double nats, kl, behind; bool same; };     // nats: how much less likely the next token is than with stock. behind: stock's best token behind ours, in scores

inline double whole(const float * l, int n, float & most) { most = *std::max_element(l, l + n); double sum = 0; for (int i = 0; i < n; ++i) sum += std::exp(double(l[i]) - most); return std::log(sum); }
inline Stock stock(const float * l, int n, int next) {
    Stock s;
    float most; const double all = whole(l, n, most);
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[size_t(i)] = i;
    std::partial_sort(order.begin(), order.begin() + TOP, order.end(), [&](int a, int b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    double rest = 0;
    for (int i = TOP; i < n; ++i) rest += std::exp(double(l[order[size_t(i)]]) - most);
    for (int i = 0; i < TOP; ++i) s.top[i] = {order[size_t(i)], float(double(l[order[size_t(i)]]) - most - all)};
    s.next = float(double(l[next]) - most - all); s.best = order[0]; s.rest = float(std::log(std::max(rest, 1e-300)) - all);
    return s;
}
// KL of ours from stock, with all tokens behind stock's first TOP taken as one: a little too small at most.
inline Far far(const Stock & s, const float * l, int n, int next) {
    float most; const double all = whole(l, n, most);
    std::vector<bool> taken(static_cast<size_t>(n));
    double kl = 0, rest = 0;
    for (const auto & t : s.top) { taken[size_t(t.id)] = true; kl += std::exp(double(t.value))*(double(t.value) - (double(l[t.id]) - most - all)); }
    for (int i = 0; i < n; ++i) if (!taken[size_t(i)]) rest += std::exp(double(l[i]) - most);
    kl += std::exp(double(s.rest))*(double(s.rest) - (std::log(std::max(rest, 1e-300)) - all));
    const int best = int(std::max_element(l, l + n) - l);
    return {double(s.next) - (double(l[next]) - most - all), kl, double(most) - double(l[s.best]), best == s.best};
}
template<class F> void each(size_t n, F f) { dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { f(i); }); }

// One line for each place: chat, way, group, turn, tokens before, place, nats, KL, behind, same best token
inline void write(FILE * o, const Chat & c, const char * way, const std::vector<Far> & all) {
    for (size_t i = 0; i < all.size(); ++i) { const auto & p = c.places[i]; fprintf(o, "%s\t%s\t%c\t%d\t%d\t%d\t%.9g\t%.9g\t%.6g\t%d\n", c.name.c_str(), way, p.group, p.turn, p.inside, p.at, all[i].nats, all[i].kl, all[i].behind, all[i].same); }
}

}  // namespace chats
