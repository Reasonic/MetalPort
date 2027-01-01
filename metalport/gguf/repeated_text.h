// Guesses from the text itself, for answers that copy: a file with small changes, a list from the question.
//
// If the last MATCH or more tokens stood in the text before, the tokens that followed there are the guesses, and the draft model
// does not run. The target checks them like any others, so the answer cannot change. The rule was chosen on 24 recorded answers of
// Muse Glimmer: shorter matches are often wrong in text that does not copy. After a wrong copy the draft model has to show again
// that the text is easy to guess.
// No model code, so it can be tested alone.
#pragma once
#include <algorithm>
#include <vector>

struct RepeatedText {
    static constexpr int MATCH = 28;        // tokens that must be the same
    static constexpr int LONGEST = 128;     // looks no further back than this to compare two places
    static constexpr int EASY = 8;          // tokens the last drafted check has to keep before the first copy
    bool on = true;
    // Per request.
    bool easy = false;
    int offered = 0;                        // guesses of the last proposal, 0: it was not a copy
    int copies = 0, guesses = 0, kept = 0;

    void reset() { easy = false; offered = copies = guesses = kept = 0; }

    // Up to limit guesses for the tokens after history, or none.
    std::vector<int> propose(const std::vector<int> & history, int limit) {
        offered = 0;
        const int n = int(history.size());
        if (!on || !easy || limit<1) return {};
        int best = MATCH-1, at = 0;
        // Newer places first. Of equally good ones the newest wins.
        for (int i=n-2; i>=best && best<LONGEST; --i) {
            if (history[i]!=history[n-1] || history[i-best]!=history[n-1-best]) continue;
            int same = 1;
            while (same<LONGEST && same<=i && history[i-same]==history[n-1-same]) ++same;
            if (same>best) { best = same; at = i+1; }
        }
        if (!at || n-at<std::min(limit,EASY-1)) return {};
        offered = std::min(limit,n-at);
        ++copies; guesses += offered;
        return {history.begin()+at,history.begin()+at+offered};
    }
    // tokens: how many the last check kept, the target's own one included.
    void learn(int tokens) {
        if (offered) { kept += tokens-1; easy = 2*(tokens-1)>=offered; }
        else easy = tokens>=EASY;
        offered = 0;
    }
};
