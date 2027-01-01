// Our engine's long Muse prompts in chats with several turns, against stock's scores from muse_chats.cpp. t_muse_chats MODEL KERNELS CHATS STOCK OUT
// Each chat in one go ("go"), and as it goes on: up to each question's end behind what is stored ("turns"). OUT: one line for each place, for muse_chats.py. CORE_MODELS: folder of Core ML models
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include "muse_chats.h"
#include <cstring>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 6) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("CORE_LONG", "1", 1);
    const auto texts = chats::read(argv[3]);
    std::ifstream from(argv[4], std::ios::binary);
    core::Engine engine({argv[2]});
    const auto whole = core::open_model(engine, argv[1], 4096, false);
    auto * model = muse::long_of(*whole);
    if (!model) { printf("this model has no long prompts here\n"); return 1; }
    const auto talk = whole->chat();
    FILE * o = fopen(argv[5], "w");
    if (!o) return 1;
    int products = 0, repeated = 0, replaced = 0;
    for (const auto & chat : texts) {
        const int n = int(chat.ids.size());
        chats::need(n <= 4096, chat.name + ": too long");
        std::vector<chats::Stock> stock(chat.places.size());
        from.read((char *) stock.data(), std::streamsize(stock.size()*sizeof stock[0])); chats::need(bool(from), "stock's scores are too short");
        for (const char * way : {"go", "turns"}) @autoreleasepool {
            std::vector<int> ends;
            if (!strcmp(way, "turns")) ends = chat.cuts;
            ends.push_back(n);
            std::vector<chats::Far> far(chat.places.size());
            talk->forget();
            int at = 0;
            for (const int end : ends) {
                std::vector<size_t> mine;
                model->asked.clear();
                for (size_t i = 0; i < chat.places.size(); ++i) if (const int k = chat.places[i].at; k >= at && k < end) { mine.push_back(i); model->asked.push_back(k - at); }
                whole->read(*talk, chat.ids.data() + at, end - at);
                products += model->neural_products; repeated += model->repeated; replaced += model->replaced;
                const auto * l = mine.empty() ? nullptr : (const float *) ((const char *) model->answers.buffer.contents + model->answers.at);
                chats::each(mine.size(), [&](size_t i) { const size_t p = mine[i]; far[p] = chats::far(stock[p], l + i*muse::TOKENS, muse::TOKENS, chat.ids[size_t(chat.places[p].at + 1)]); });
                at = end;
            }
            chats::write(o, chat, way, far);
        }
        printf("%s: %d tokens, %zu places\n", chat.name.c_str(), n, chat.places.size());
    }
    printf("Neural Engine: %d products, %d tried again, %d done by the processor\n", products, repeated, replaced);
    return ferror(o) | fclose(o);
} }
