// Chats with several turns on llama.cpp, for the accuracy of long Muse prompts. Stock writes the answers and gives the scores that the others are compared with.
// muse_chats write MODEL SYSTEM QUESTIONS OUT NUMBER...     SYSTEM: a file whose first line is "name id id ...", with the system's text up to the first end token. QUESTIONS: lines
//     "NAME<tab>text<tab>question<tab>question ...", \n and \\ as escapes: the first 900 tokens of the text come behind the first question. NUMBER: which lines, from 1. Greedy, up to 256 tokens
// muse_chats stock MODEL CHATS OUT              stock's scores at every place of the chats, each read in one go
// muse_chats far MODEL CHATS STOCK OUT          this build's distance from them, in one go ("go") and as a chat goes on: up to each question's end behind what is stored ("turns")
#include "ggml-backend.h"
#include "llama.h"
#include "muse_chats.h"
#include <cstring>
#include <dlfcn.h>

static std::vector<llama_token> tokens(const llama_vocab * words, const std::string & text) {
    std::vector<llama_token> ids(text.size() + 8);
    const int got = llama_tokenize(words, text.c_str(), int(text.size()), ids.data(), int(ids.size()), false, false);
    chats::need(got >= 0, "the tokenizer");
    ids.resize(size_t(got));
    return ids;
}
static std::string plain(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) if (s[i] == '\\' && i + 1 < s.size()) o += s[++i] == 'n' ? '\n' : s[i]; else o += s[i];
    return o;
}

int main(int c, char ** v) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string what = c > 1 ? v[1] : "";
    if (!(what == "write" && c > 6) && !(what == "stock" && c == 5) && !(what == "far" && c == 6)) return 2;
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    const auto names = (const char * (*)(const char *)) dlsym(RTLD_DEFAULT, "mp_compact_names");
    const auto type = (ggml_backend_buffer_type_t (*)()) dlsym(RTLD_DEFAULT, "mp_compact_type");
    const char * own = names && type ? names(v[2]) : nullptr;
    const llama_model_tensor_buft_override places[] = {{own, own ? type() : nullptr}, {nullptr, nullptr}};
    if (own) { mp.tensor_buft_overrides = places; mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO; mp.lazy_mode = LLAMA_LAZY_MODE_ON; }
    chats::need(what == "far" || !own, "only stock writes answers and gives the scores to compare with");
    auto * m = llama_model_load_from_file(v[2], mp);
    if (!m) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 4096; cp.swa_full = false; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (own) { cp.kv_unified = false; cp.n_threads = cp.n_threads_batch = 4; }
    if (const char * size = own ? getenv("CHATS_BATCH") : nullptr) cp.n_ubatch = uint32_t(atoi(size));       // the product reads 2,048 tokens at a time on an M5
    auto * x = llama_init_from_model(m, cp);
    if (!x) return 1;
    const auto * words = llama_model_get_vocab(m);
    const int all = llama_vocab_n_tokens(words);
    llama_batch b = llama_batch_init(4096, 0, 1);
    const auto finish = [&] { llama_batch_free(b); llama_free(x); llama_model_free(m); llama_backend_free(); };       // or the program ends with an abort
    printf("%s\n", own ? "our fast build" : "stock llama.cpp");

    if (what == "write") {
        std::ifstream f(v[3]), g(v[4]);
        std::string line, name;
        std::getline(f, line);
        std::istringstream s(line);
        s >> name;
        std::vector<llama_token> system;
        for (int id; s >> id && (system.empty() || system.back() != chats::END);) system.push_back(id);
        chats::need(!system.empty() && system.back() == chats::END, "the system's text");
        std::vector<std::string> lines;
        while (std::getline(g, line)) lines.push_back(line);
        FILE * o = fopen(v[5], "w");
        if (!o) return 1;
        const auto put = [&](const char * kind, const std::vector<llama_token> & ids) { fprintf(o, "%s %s", name.c_str(), kind); for (int id : ids) fprintf(o, " %d", id); fprintf(o, "\n"); };
        for (int a = 6; a < c; ++a) {
            const size_t which = size_t(atoi(v[a]));
            chats::need(which > 0 && which <= lines.size(), "no such line of the questions");
            std::istringstream parts(lines[which - 1]);
            std::string text, question;
            std::getline(parts, name, '\t'); std::getline(parts, text, '\t');
            llama_memory_clear(llama_get_memory(x), true);
            int stored = 0, turn = 0;
            std::vector<llama_token> open;                  // not decoded yet
            while (std::getline(parts, question, '\t')) {
                std::vector<llama_token> ask;
                if (!turn) ask = system;
                ask.insert(ask.end(), {chats::TURN, chats::USER, chats::TEXT});
                auto ids = tokens(words, plain(question) + (turn ? "" : "\n\n"));
                ask.insert(ask.end(), ids.begin(), ids.end());
                if (!turn) { ids = tokens(words, plain(text)); chats::need(ids.size() >= chats::DOCUMENT, name + ": the text is too short"); ask.insert(ask.end(), ids.begin(), ids.begin() + chats::DOCUMENT); }
                ask.insert(ask.end(), {chats::END, chats::TURN, chats::MODEL});
                put("q", ask);
                if (turn) open.push_back(chats::END);
                open.insert(open.end(), ask.begin(), ask.end());
                std::vector<llama_token> answer;
                bool ended = false;
                while (answer.size() < 256) {
                    chats::need(stored + int(open.size()) <= 4096, name + ": too long");
                    b.n_tokens = int(open.size());
                    for (int i = 0; i < b.n_tokens; ++i) { b.token[i] = open[size_t(i)]; b.pos[i] = stored + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == b.n_tokens; }
                    chats::need(!llama_decode(x, b), "decoding failed");
                    stored += b.n_tokens; open.clear();
                    const float * l = llama_get_logits_ith(x, b.n_tokens - 1);
                    const int next = int(std::max_element(l, l + all) - l);
                    if (llama_vocab_is_eog(words, next)) { ended = true; break; }
                    answer.push_back(next); open.push_back(next);
                }
                chats::need(!answer.empty(), name + ": an empty answer");
                put("a", answer);
                printf("%s, turn %d: %zu tokens%s\n", name.c_str(), ++turn, answer.size(), ended ? "" : ", cut off");
            }
        }
        const bool bad = ferror(o) | fclose(o);
        finish();
        return bad;
    }

    const auto texts = chats::read(v[3]);
    std::ifstream from;
    if (what == "far") from.open(v[4], std::ios::binary);
    FILE * o = fopen(v[what == "far" ? 5 : 4], "wb");
    if (!o) return 1;
    for (const auto & chat : texts) {
        const int n = int(chat.ids.size());
        chats::need(n <= 4096, chat.name + ": too long");
        std::vector<chats::Stock> stock(chat.places.size());
        if (what == "far") { from.read((char *) stock.data(), std::streamsize(stock.size()*sizeof stock[0])); chats::need(bool(from), "stock's scores are too short"); }
        for (const char * way : {"go", "turns"}) {
            if (what == "stock" && !strcmp(way, "turns")) break;
            std::vector<int> ends;
            if (!strcmp(way, "turns")) ends = chat.cuts;
            ends.push_back(n);
            std::vector<chats::Far> far(chat.places.size());
            llama_memory_clear(llama_get_memory(x), true);
            int at = 0;
            for (const int end : ends) {
                b.n_tokens = end - at;
                for (int i = 0; i < b.n_tokens; ++i) { b.token[i] = chat.ids[size_t(at + i)]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == b.n_tokens; }     // a prompt ends with a wanted row
                for (const auto & p : chat.places) if (p.at >= at && p.at < end) b.logits[p.at - at] = 1;
                chats::need(!llama_decode(x, b), "decoding failed");
                std::vector<const float *> l(chat.places.size());
                for (size_t i = 0; i < l.size(); ++i) if (const int k = chat.places[i].at; k >= at && k < end) l[i] = llama_get_logits_ith(x, k - at);
                chats::each(l.size(), [&](size_t i) {
                    if (!l[i]) return;
                    const int next = chat.ids[size_t(chat.places[i].at + 1)];
                    if (what == "stock") stock[i] = chats::stock(l[i], all, next); else far[i] = chats::far(stock[i], l[i], all, next);
                });
                at = end;
            }
            if (what == "far") chats::write(o, chat, way, far);
        }
        if (what == "stock") fwrite(stock.data(), sizeof stock[0], stock.size(), o);
        printf("%s: %d tokens, %zu places\n", chat.name.c_str(), n, chat.places.size());
    }
    const bool bad = ferror(o) | fclose(o);
    finish();
    return bad;
}
