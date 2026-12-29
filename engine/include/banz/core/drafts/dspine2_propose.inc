// SPDX-License-Identifier: Apache-2.0
// Included in DSpine2StageRunner. No target snapshot, verify or publication.
    [[nodiscard]] bool propose(std::span<const Chat> chats, std::vector<Tokens>& proposals,
                               std::string& err) {
        proposals.clear();
        err.clear();
        if (!backend) return (err="sidecar not bound",false);
        if (chats.empty() || chats.size()>settings.capacity) return (err="invalid batch size",false);
        const unsigned c=unsigned(chats.size());
        for (unsigned i=0;i<c;++i) {
            const auto& x=chats[i];
            if (x.position<0 || x.position>INT32_MAX-8 || x.anchor<0 || x.anchor>=settings.vocab ||
                x.anchor==settings.eos) return (err="invalid anchor or position",false);
            for (unsigned j=0;j<i;++j)
                if (chats[j].slot==x.slot) return (err="duplicate live slot",false);
        }
        if (!compile(c,err)) return false;
        std::vector<Tokens> pending(c);
        for (auto& y:pending) y.fill(-1);
        {
            BatchViews frozen{};
            struct Lease {
                LaunchPort& port;
                ~Lease() { port.release(); }
            } lease{*backend};
            if (!backend->pin(chats,settings.mask,frozen,err)) return false;
            for (const auto& f:frozen)
                if (!f.complete()) return (err="missing frozen target views",false);
            for (const auto& q:graphs[c])
                if (!backend->launch(q,frozen,err)) {
                    if (err.empty()) err="sidecar dispatch failed";
                    return false;
                }
            std::array<View,4> outputs;
            for (unsigned i=0;i<4;++i) outputs[i]=graphs[c].back()[i].outputs.at(0);
            if (!backend->collect(outputs,pending,err)) return false;
        }
        for (const auto& y:pending)
            for (auto id:y) if (id<0 || id>=settings.vocab) return (err="invalid draft token",false);
        proposals.swap(pending);
        return true;
    }
