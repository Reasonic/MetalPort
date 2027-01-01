// Guesses from the prompt itself, for answers that copy: a file with small changes, a list from the question.
//
// If the last MATCH or more tokens stand in the prompt, the tokens that follow there are the guesses, and the draft model does not
// run. The target checks them like any others, so the answer cannot change. The rule was chosen on recorded answers of Muse Glimmer:
// - Shorter matches are often wrong in text that does not copy.
// - What an answer repeats of itself goes on differently after a while, so that is left to the draft.
// - A first copy is short where a check of few rows is cheaper, and only the next ones are full. After a wrong copy the draft has to
//   show again that the text is easy to guess.
// - Muse often begins by quoting the request. Control tokens follow it in the prompt, never in an answer, so a copy ends there.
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
    bool easy = false, sure = false;        // the last check went well, and it was a copy that was right to its end
    int prompt = 0;                         // tokens before the answer, and its first one. 0: not known yet
    int offered = 0;                        // guesses of the last proposal, 0: it was not a copy
    int copies = 0, guesses = 0, kept = 0;

    void reset() { easy = sure = false; prompt = offered = copies = guesses = kept = 0; }

    // Up to limit guesses for the tokens after history, or none. Only up to first of them until a copy was right to its end.
    // ends(token): a control token.
    template<class F> std::vector<int> propose(const std::vector<int> & history, int limit, int first, const F & ends) {
        offered = 0;
        const int n = int(history.size());
        if (!prompt) prompt = n;
        if (!sure) limit = std::min(limit,first);
        if (!on || !easy || limit<1) return {};
        int best = MATCH-1, at = 0;
        // Newer places first. Of equally good ones the newest wins.
        for (int i=std::min(n-2,prompt-1); i>=best && best<LONGEST; --i) {
            if (history[i]!=history[n-1] || history[i-best]!=history[n-1-best]) continue;
            int same = 1;
            while (same<LONGEST && same<=i && history[i-same]==history[n-1-same]) ++same;
            if (same>best) { best = same; at = i+1; }
        }
        if (!at) return {};
        int count = 0;
        while (count<limit && at+count<prompt && !ends(history[at+count])) ++count;
        if (count<std::min(limit,EASY-1)) return {};        // the draft guesses at least as many
        offered = count;
        ++copies; guesses += offered;
        return {history.begin()+at,history.begin()+at+offered};
    }
    // tokens: how many the last check kept, the target's own one included.
    void learn(int tokens) {
        if (offered) { kept += tokens-1; easy = 2*(tokens-1)>=offered; sure = tokens-1==offered; }
        else { easy = tokens>=EASY; sure = false; }
        offered = 0;
    }
};
