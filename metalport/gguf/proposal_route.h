// Included inside the worker namespace. The index is request-local and
// includes only the prompt and target-committed output.
struct ProposalRoute {
    int minimum=0, cap=0;
    bool consensus=false;
    int calls=0, hits=0, reused=0, accepted=0;
    explicit ProposalRoute(const Json & req) {
        if (!req.contains("proposal_route")) return;
        const auto & route=req.at("proposal_route");
        check(route.is_object(),"invalid proposal route");
        minimum=route.at("minimum").get<int>();
        cap=route.value("fallback_depth",3);
        consensus=route.value("consensus",false);
        check(minimum>=3 && minimum<=32 && cap>=1 && cap<=7,"invalid proposal bounds");
    }

    Ids select(Lookup & index, const Ids & history, int pos, int width) {
        ++calls;
        Ids guess=index.propose(history,pos,width);
        if (index.matched<minimum || int(guess.size())!=width) return {};
        if (consensus && !index.corroborated(history,guess,minimum)) return {};
        ++hits;
        reused+=width;
        return guess;
    }
    Json stats() const {
        return {{"attempts",calls},{"hits",hits},{"proposed",reused},{"accepted",accepted}};
    }
};
