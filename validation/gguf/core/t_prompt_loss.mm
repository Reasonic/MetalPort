// t_prompt_loss CORE_FOLDER MODEL.gguf OUT WHO TEXT ...: see prompt_loss.h. OUT/TEXT.ids has to be there, t_prompt_loss_stock writes it. CORE_PIECE: most rows of a piece. CORE_PIECE=16 reads the prompt in checks.
// ODD=1: as in a chat that goes on behind an odd number of tokens: two thirds of the prompt and one more first, then the rest. Two neighbouring rows look at their groups together, and here other rows are neighbours.
#include "prompt_loss.h"
#include "../../../metalport/gguf/core/model.h"
#include <fstream>
#include <iterator>
using namespace core;

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 6, "usage: t_prompt_loss CORE_FOLDER MODEL.gguf OUT WHO TEXT ...");
    const bool odd = getenv("ODD") && atoi(getenv("ODD"));
    int room = 0;
    for (const auto & k : prompt_loss::KINDS) room = std::max(room, k.prompt + k.behind);
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], room + ROWS, false);
    model->list();
    printf("pieces of up to %d rows%s\n", model->most, odd ? ", the prompt in two parts, the first one odd" : "");
    for (int a = 5; a < argc; ++a) {
        const std::string text = prompt_loss::name_of(argv[a]);
        std::ifstream f(std::string(argv[3]) + "/" + text + ".ids");
        const std::vector<int> ids((std::istream_iterator<int>(f)), {});
        need(!ids.empty(), "no tokens of this text: t_prompt_loss_stock comes first");
        std::unique_ptr<Chat> chat;
        prompt_loss::run(argv[3], text, argv[4], ids, model->vocabulary(), [&](const int * at, int n) { @autoreleasepool { chat = model->chat(); const int first = odd ? n*2/3 | 1 : 0; if (first) model->read(*chat, at, first); model->read(*chat, at + first, n - first); } },
            [&](const int * at, int n) { @autoreleasepool { return model->check({{chat.get(), at, n, true}}); } });
    }
    return 0;
} }
