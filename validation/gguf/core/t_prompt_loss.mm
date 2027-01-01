// t_prompt_loss CORE_FOLDER MODEL.gguf OUT WHO TEXT ...: see prompt_loss.h. OUT/TEXT.ids has to be there, t_prompt_loss_stock writes it. CORE_PIECE: most rows of a piece. CORE_PIECE=16 reads the prompt in checks.
// SPOILED=1 with CORE_LONG: every product of the Neural Engine fails twice, so the processor calculates all of them.
// ODD and CUT: as in a chat that goes on behind some tokens. Two neighbouring rows look at their groups together, and behind an odd number other rows are neighbours.
#include "prompt_loss.h"
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/qwen4/neural.h"
#include <fstream>
#include <iterator>
using namespace core;

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 6, "usage: t_prompt_loss CORE_FOLDER MODEL.gguf OUT WHO TEXT ...");
    int room = 0;
    for (const auto & k : prompt_loss::KINDS) room = std::max(room, k.prompt + k.behind);
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], room + ROWS, false);
    model->list();
    // CORE_LONG=17 with CORE_MODELS: two pieces under way, and the Neural Engine (Exp::read_together). They have to be there from the first prompt on
    if (auto * neural = getenv("CORE_LONG") ? qwen4::neural_of(*model) : nullptr) { neural->settle(); need(neural->works(), "the Neural Engine's models don't work"); printf("with the Neural Engine, models up to %d tokens\n", neural->most()); if (getenv("SPOILED")) { neural->again = true; neural->spoil = [](int, int) { return true; }; } }
    printf("pieces of up to %d rows, 300 tokens cut behind %d\n", model->most, prompt_loss::cut(300));
    for (int a = 5; a < argc; ++a) {
        const std::string text = prompt_loss::name_of(argv[a]);
        std::ifstream f(std::string(argv[3]) + "/" + text + ".ids");
        const std::vector<int> ids((std::istream_iterator<int>(f)), {});
        need(!ids.empty(), "no tokens of this text: t_prompt_loss_stock comes first");
        std::unique_ptr<Chat> chat;
        prompt_loss::run(argv[3], text, argv[4], ids, model->vocabulary(), [&](const int * at, int n) { @autoreleasepool { chat = model->chat(); const int first = prompt_loss::cut(n); if (first) model->read(*chat, at, first); model->read(*chat, at + first, n - first); } },
            [&](const int * at, int n) { @autoreleasepool { return model->check({{chat.get(), at, n, true}}); } });
    }
    if (getenv("SPOILED")) {
        auto * neural = qwen4::neural_of(*model);
        need(neural && neural->products > 0 && neural->replaced == neural->products, "the processor didn't calculate all products");
        printf("the processor calculated all %d products of the last prompt\n", neural->products.load());
    }
    return 0;
} }
