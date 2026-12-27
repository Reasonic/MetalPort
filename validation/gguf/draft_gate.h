// Decide when a draft chain is no longer worth verifying. A proposal only
// changes how much work the target does. The target still scores every row
// and picks every token, so this cannot select an output.
struct DraftGate {
    float floor = 0;            // minimum chance that the whole prefix survives
    std::vector<float> chance;  // top probability of each evaluated draft step
    std::vector<int> tokens;    // includes a final rejected candidate
    std::vector<double> times;
    float prefix = 1;

    void begin() {
        chance.clear(); tokens.clear(); times.clear();
        prefix = 1;
    }
    bool admit(int token, float p, double elapsed) {
        tokens.push_back(token);
        chance.push_back(p);
        times.push_back(elapsed);
        prefix *= p;
        return prefix >= floor;
    }
};

// Return the first maximum, matching the ordinary greedy scan, and its
// softmax probability over the finite proposal scores.
inline int mp_choose_draft(const float * scores, int n, float & chance) {
    float top = -INFINITY;
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (scores[i] > top) { top = scores[i]; best = i; }
        else if (std::isnan(scores[i])) throw std::runtime_error("invalid score");
    }
    if (best < 0 || !std::isfinite(top)) throw std::runtime_error("no valid token");
    // Terms below e^-20 of the maximum cannot matter to a stopping decision.
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        const float d = scores[i] - top;
        if (d > -20.f) sum += std::exp(d);
    }
    chance = float(1.0 / sum);
    return best;
}
