// The places and distances of muse_chats.h with made-up scores. No model, no graphics chip.
#include "muse_chats.h"
#include <random>

int main() {
    const int n = 20000;
    std::mt19937 dice(7);
    std::normal_distribution<float> noise(0, 1);
    bool good = true;
    const auto check = [&](bool ok, const char * what) { if (!ok) printf("WRONG: %s\n", what); good = good && ok; };
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) { a[size_t(i)] = 4*noise(dice); b[size_t(i)] = a[size_t(i)] + 0.1f*noise(dice); }
    a[11] = 25; b[11] = 24; b[12] = 24.5f;
    const auto s = chats::stock(a.data(), n, 5);
    const auto same = chats::far(s, a.data(), n, 5), other = chats::far(s, b.data(), n, 5);
    check(std::abs(same.nats) < 1e-5 && std::abs(same.kl) < 1e-6 && same.same && same.behind == 0, "the same scores have no distance");
    double za = 0, zb = 0, kl = 0;
    for (int i = 0; i < n; ++i) { za += std::exp(double(a[size_t(i)])); zb += std::exp(double(b[size_t(i)])); }
    for (int i = 0; i < n; ++i) { const double p = std::exp(double(a[size_t(i)]))/za; kl += p*(std::log(p) - (b[size_t(i)] - std::log(zb))); }
    printf("KL %.6e with all tokens, %.6e with the first %d\n", kl, other.kl, chats::TOP);
    check(other.kl <= kl + 1e-6 && other.kl > 0.99*kl, "KL is a little too small at most");
    check(std::abs(other.nats - ((a[5] - std::log(za)) - (b[5] - std::log(zb)))) < 1e-5, "the next token's log probability");
    check(!other.same && std::abs(other.behind - 0.5) < 1e-5, "another best token, 0.5 behind");

    const char * name = "t_chats.tmp";
    FILE * f = fopen(name, "w");
    fprintf(f, "one q"); for (int i = 0; i < 1100; ++i) fprintf(f, " %d", i); fprintf(f, " 200008 200022 140680\none a 7 8 9\none q 200022 1556 200023 50 51 200008 200022 140680\none a 60 61\n");
    fclose(f);
    const auto c = chats::read(name);
    remove(name);
    check(c.size() == 1 && c[0].ids.size() == 1103 + 3 + 1 + 8 + 2 && c[0].cuts == std::vector<int>({1103, 1115}), "length and cuts");
    int users = 0, answers = 0, text = 0;
    for (const auto & p : c[0].places) {
        const int next = c[0].ids[size_t(p.at + 1)];
        if (p.group == 'u') { ++users; check(next == 50 + p.inside && p.turn == 1, "the user's words"); }
        if (p.group == 'a') { ++answers; check(next == 60 + p.inside && p.turn == 1, "an answer"); }
        if (p.group == 'd') { ++text; check(next == 200 + p.inside, "the text"); }
    }
    check(users == 2 && answers == 2 && text == 225, "number of places");
    printf(good ? "passed\n" : "FAILED\n");
    return !good;
}
