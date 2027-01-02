// The worker's side that has nothing to do with calculating: lines in and out, words, chat templates, and reasoning and answer apart.
// Words and templates come from llama.cpp, which opens the model file without its weights for that.
//
// Answer, Input and send are those of engine.cpp, which keeps its own for now: it is patched by text for its builds.
#pragma once
#include "chat.h"
#include "sampling.h"
#include "unicode.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <list>
#include <memory>
#include <poll.h>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using Json = nlohmann::json;
using Ids = std::vector<llama_token>;
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point from) { return std::chrono::duration<double,std::milli>(Clock::now()-from).count(); }
inline void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }

inline Clock::time_point said_at = Clock::now();     // when the last line went out
inline void send(const Json & value) {
    said_at = Clock::now();
    std::cout << value.dump(-1,' ',false,Json::error_handler_t::replace) << std::endl;
}

// Reasoning and answer in the raw text of a chat model, cut by the parser that llama.cpp makes for the chat template.
// The raw text and tokens stay as they are. Text the parser cannot read counts as answer, so nothing gets lost. Like
// in llama.cpp, that includes a header whose message never came.
struct Answer {
    bool active = false, failed = false;
    common_chat_parser_params format;
    std::set<llama_token> markup;       // special tokens the parser has to see
    common_chat_input input;
    std::string reasoning, content, unread;
    Clock::time_point rested;           // no partial reading before this time

    void start(common_chat_params & made, const llama_vocab * vocab) {
        active = true;
        format = common_chat_parser_params(made);
        format.parser = std::move(made.parser);
        format.generation_prompt = common_chat_input_tokenize(vocab,made.generation_prompt);
        common_params_sampling known;
        common_sampling_add_preserved_tokens(known,vocab,made.preserved_tokens);
        markup = known.preserved_tokens;
    }
    void add(const llama_vocab * vocab, int id, const std::string & text) {
        input.append(common_token_to_piece(vocab,id,markup.count(id)>0),id);
        unread += text;
    }
    // Reads everything so far and returns what is new. The parser holds back what could still become markup.
    // It always starts at the beginning. So partial readings rest for 20 times as long as the last one took:
    // they cost 5% of the time at most, however long the answer is, and text comes some milliseconds later.
    Json read(bool complete) {
        const size_t r = reasoning.size(), c = content.size();
        const auto now = Clock::now();
        if (!complete && (now < rested || !common_utf8_is_complete(input.text))) return Json::object();
        if (!failed) try {
            const auto msg = common_chat_parse(input,!complete,format);
            for (auto [had, now] : {std::pair(&reasoning,&msg.reasoning_content),std::pair(&content,&msg.content)}) {
                if (now->size() <= had->size()) continue;       // it may drop spaces at the end again
                check(!now->compare(0,had->size(),*had),"changed answer");
                *had = *now;
            }
            if (!reasoning.empty() || !content.empty()) unread.clear();
        } catch (const std::exception &) { failed = true; }
        if (failed || complete) { content += unread; unread.clear(); }
        Json fresh = Json::object();
        if (reasoning.size()>r) fresh["reasoning_content"] = reasoning.substr(r);
        if (content.size()>c) fresh["content"] = content.substr(c);
        rested = Clock::now() + 20*(Clock::now()-now);
        return fresh;
    }
};

// Texts that end an answer. What could be the beginning of one is held back, so nobody ever sees a part of it.
struct StopTexts {
    std::vector<std::string> list;
    std::string held;
    bool found = false;
    // What may be shown now that `fresh` has come. complete: nothing comes behind it. The stop text that is whole first counts, in whatever pieces it came.
    std::string pass(const std::string & fresh, bool complete) {
        if (list.empty()) return fresh;
        if (found) return "";
        held += fresh;
        size_t from = 0, end = std::string::npos, keep = 0;
        for (const auto & s : list) {
            const size_t at = held.find(s);
            if (at != std::string::npos && (at+s.size() < end || (at+s.size() == end && at < from))) { from = at; end = at+s.size(); }
        }
        if (end != std::string::npos) { found = true; held.resize(from); return std::exchange(held,""); }
        if (!complete) for (const auto & s : list) for (size_t n = std::min(s.size()-1,held.size()); n > keep; --n) if (!held.compare(held.size()-n,n,s,0,n)) { keep = n; break; }
        const std::string shown = held.substr(0,held.size()-keep);
        held.erase(0,shown.size());
        return shown;
    }
};

// Lines from the caller. It can tell whether one is waiting, which std::cin cannot.
struct Input {
    std::string held;
    std::list<std::string> lines;       // that have come and are not used yet
    bool ended = false;
    bool waiting(int most_ms) {
        if (ended || !lines.empty()) return true;
        pollfd p{STDIN_FILENO,POLLIN,0};
        return poll(&p,1,most_ms) != 0;
    }
    void take() {
        char part[1<<16];
        const ssize_t n = read(STDIN_FILENO,part,sizeof(part));
        if (n > 0) held.append(part,n);
        else if (n == 0 || errno != EINTR) {
            ended = true;
            if (!held.empty()) held += '\n';
        }
        for (size_t end; (end = held.find('\n')) != std::string::npos; held.erase(0,end+1)) lines.push_back(held.substr(0,end));
    }
    bool next(std::string & line) {
        while (lines.empty() && !ended) take();
        if (lines.empty()) return false;
        line = std::move(lines.front());
        lines.pop_front();
        return true;
    }
    // {"cancel": id} ends the request with this id, also one that has not begun. Lines for other requests stay.
    bool cancelled(const Json & id) {
        for (pollfd p{STDIN_FILENO,POLLIN,0}; !ended && poll(&p,1,0) > 0;) take();
        for (auto i = lines.begin(); i != lines.end(); ++i) {
            if (i->compare(0,9,"{\"cancel\"") || Json::parse(*i).at("cancel") != id) continue;
            lines.erase(i);
            return true;
        }
        return false;
    }
};

struct Words {
    llama_model_ptr model;
    const llama_vocab * vocab = nullptr;
    common_chat_templates_ptr chat;

    explicit Words(const char * path) {
        auto params = llama_model_default_params();
        params.vocab_only = true;
        model.reset(llama_model_load_from_file(path,params));
        check(bool(model),"failed to load model");
        vocab = llama_model_get_vocab(model.get());
    }
    int size() const { return llama_vocab_n_tokens(vocab); }
    // Tokens that end an answer, as many as the engine takes. The worker looks at every token itself anyway.
    std::vector<int> enders(size_t most) const {
        std::vector<int> all;
        for (int id = 0; id < size() && all.size() < most; ++id) if (ends(id)) all.push_back(id);
        return all;
    }
    std::string piece(int id) const { return common_token_to_piece(vocab,id,false); }
    bool ends(int id) const { return llama_vocab_is_eog(vocab,id); }

    // What the template writes between the end of a prompt and an answer's reasoning: most likely the silent tokens that the model begins with.
    Ids silent() {
        Ids all[3];
        for (int i = 0; i < 3; ++i) {
            Json req = {{"reasoning","auto"},{"messages",{{{"role","user"},{"content","x"}}}}};
            if (i) req["messages"].push_back({{"role","assistant"},{"reasoning_content",i == 1 ? "We" : "1. x"},{"content","x"}});
            Answer answer;
            int opening = 0;
            try { all[i] = tokenize(req,answer,opening,!i); } catch (const std::exception &) { return {}; }     // no template, or one that wants other messages
        }
        const auto same = std::mismatch(all[1].begin(),all[1].end(),all[2].begin(),all[2].end()).first;
        const auto end = std::mismatch(all[0].begin(),all[0].end(),all[1].begin(),same);
        return end.first == all[0].end() ? Ids(end.second,same) : Ids();
    }
    // opening: how many tokens come before the first message of the user, 0 if unknown.
    Ids tokenize(const Json & req, Answer & answer, int & opening, bool asks = true) {
        opening = req.value("opening",0);
        if (req.contains("ids")) return req.at("ids").get<Ids>();
        if (!chat) chat = common_chat_templates_init(model.get(),"");
        check(bool(chat),"no chat template");
        common_chat_templates_inputs inputs;
        inputs.add_generation_prompt = asks;
        for (const auto & entry : req.at("messages")) {
            common_chat_msg msg;
            msg.role = entry.at("role").get<std::string>();
            msg.content = entry.at("content").get<std::string>();
            msg.reasoning_content = entry.value("reasoning_content","");
            inputs.messages.push_back(std::move(msg));
        }
        const std::string wish = req.value("reasoning","raw");
        check(wish == "raw" || wish == "auto" || wish == "split","invalid reasoning option");
        if (wish != "raw") inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        auto made = common_chat_templates_apply(chat.get(),inputs);
        if (wish == "split" || (wish == "auto" && made.supports_thinking)) answer.start(made,vocab);
        Ids ids = common_tokenize(vocab,made.prompt.str(),true,true);
        opening = 0;
        made.message_delimiters.tokenize(vocab);
        for (const auto & span : made.message_delimiters.split(ids).spans)
            if (span.role == COMMON_CHAT_ROLE_USER) { opening = int(span.pos); break; }
        return ids;
    }
};
