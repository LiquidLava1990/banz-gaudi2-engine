// SPDX-License-Identifier: Apache-2.0
#include "dspine2_stage_runner.hpp"
#include "w36b_dspine2_pack_and_wire_plan.hpp"

#include <iostream>
#include <map>
#include <set>
#include <sstream>

using namespace banz::core::drafts::spine;
namespace dc=banz::core::drafts::direct_chain;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("line ")+std::to_string(__LINE__)+": "+#x); } while (0)

namespace {
// This fixture is derived independently from the staged pack contract.
// It also lets the test run against the unpatched Wave 38 loader.
template<class Base> struct FixtureState : Base {
    std::vector<sc::TocTensor> storage;
    auto& table() {
        if constexpr (requires(Base& s){ s.tensors; }) return this->tensors;
        else return storage;
    }
};
using State=FixtureState<sc::DSpine2SidecarState>;
constexpr Bytes payload=0x100000000ULL, arena=0x200000000ULL;
constexpr Bytes savings=57409024;
constexpr Settings config{129280,128799,1,16,2,16};

struct Fixture {
    std::array<State,4> states;
    std::array<Rank,4> ranks;
    std::set<std::string> index;
    explicit Fixture(const char* file) {
        std::ifstream stream(file);
        CHECK(stream.good());
        std::ostringstream data;
        data<<stream.rdbuf();
        auto json=sc::JsonReader(data.str()).read();
        CHECK(json && json->get("weight_map"));
        const auto& keys=json->get("weight_map")->keys;
        index.insert(keys.begin(),keys.end());
        CHECK(keys.size()==2456 && index.size()==2456);
        std::map<std::string,unsigned> fresh;
        std::set<std::string> names;
        unsigned shared=0;
        constexpr const char* types[]={"I8","F8_E4M3","F8_E8M0","BF16","F32","I64"};
        for (unsigned id=0;id<4;++id) {
            auto& s=states[id];
            s.config=sc::DSpine2Config::from("1","fixture");
            s.rank=s.header.rank=id;
            s.header.world=s.manifest.world_size=4;
            s.loaded=true;
            s.manifest.replaces_card_bytes=w36b::dspark.card;
            s.manifest.replaces_aligned_bytes=w36b::dspark.aligned;
            auto& table=s.table();
            Bytes offset=0;
            for (auto t:w36b::draft) for (unsigned stage=0;stage<3;stage++) {
                if (!t.line[stage]) continue;
                for (unsigned e=0;e<t.copies();++e) {
                    if (t.copies()>1 && e%4!=id) continue;
                    std::string key(t.key);
                    if (auto p=key.find("{s}");p!=key.npos) key.replace(p,3,std::to_string(stage));
                    if (auto p=key.find("{e}");p!=key.npos) key.replace(p,3,std::to_string(e));
                    CHECK(index.contains(key));
                    auto dtype=types[unsigned(t.dtype)];
                    if (names.insert(key).second) {
                        if (w36b::shared_schema(key)) ++shared;
                        else ++fresh[dtype];
                    }
                    auto bytes=t.bytes()/t.divisor();
                    table.push_back({key,dtype,offset,bytes});
                    offset+=w36b::align256(bytes);
                }
            }
            CHECK(table.size()==728 && offset==w36b::spine.aligned);
            std::reverse(table.begin(),table.end());
            s.header.count=unsigned(table.size());
            s.header.data_bytes=offset;
            std::string err;
            CHECK(sc::summarize(table,s.summary,&err));
            s.hbm=sc::hbm_ledger(s.summary,s.manifest,true);
            CHECK(s.hbm.freed_bytes==57410012 && s.hbm.freed_aligned_bytes==int64_t(savings));
            ranks[id]={&s,table,payload,arena,savings,{0,w36b::dspark.aligned,offset,0,0}};
        }
        CHECK(names==index && shared==2392);
        CHECK(fresh.size()==3 && fresh["BF16"]==58 && fresh["F32"]==5 && fresh["I64"]==1);
    }
};

struct Expected { Op op; int stage,hop,slot,tag,mode,arg; };
std::vector<Expected> schedule() {
    using enum Op;
    int st=-1,h=-1,s=-1;
    std::vector<Expected> v;
    auto add=[&](Op op,int tag=0,int mode=0,int arg=0) { v.push_back({op,st,h,s,tag,mode,arg}); };
    auto norm=[&](){add(aux,DS_AUX_TAG,4);};
    add(gather);
    for (int i=0;i<5;++i) norm();
    add(aux_mme); add(aux,DS_AUX_TAG,0,256); add(aux_reduce); add(aux,DS_AUX_TAG,1);
    norm(); norm(); add(context); norm(); norm(); add(fusion);
    add(aux,DS_AUX_TAG,2); add(aux,DS_AUX_TAG,3); add(sparse_union,DS_UNION_TAG); add(expand);
    for (st=0;st<3;++st) {
        add(decode_window); add(swa,DS_SWA_TAG,0,st); add(swa_mme_gather); add(swa,DS_SWA_TAG,1,st);
        add(ring_update); add(mla);
        if (st) {
            h=st-1;
            add(bridge,DS_SPINE_TAG,3,h); add(translate); add(prefix_top16); add(expectation);
            add(bridge,DS_SPINE_TAG,3,h); add(bridge,DS_SPINE_TAG,3,h); add(qkv);
            add(bridge,DS_SPINE_TAG,h,-1); add(write_reduce); add(bridge,DS_SPINE_TAG,2,h); add(lift);
            h=-1;
        }
        add(moe);
    }
    st=2;
    add(collapse); norm(); add(head_top1024); s=0; add(first); s=-1;
    add(bridge,DS_SPINE_TAG,3); add(tail_hidden);
    for (s=1;s<8;++s) {
        add(predecessor); add(tail,DS_TAIL_TAG,0,1280); add(tail_reduce); add(tail,DS_TAIL_TAG,2,s); add(rescore);
    }
    return v;
}

Token proposal(unsigned i,unsigned j) { return Token(1000+20*i+j); }
struct Device final : LaunchPort {
    const Fixture& fixture;
    std::vector<Expected> expected=schedule();
    std::set<std::string> used;
    std::array<std::set<const sc::TocTensor*>,4> seen;
    std::array<Bytes,4> recurrence{};
    std::vector<Tokens> y;
    int missing=-1, fail=-1;
    bool bad_id=false, bad_view=false;
    unsigned pc=0,tpc=0,pins=0,releases=0;
    Bytes extra=0;
    Bytes additional_bytes() const noexcept override { return extra; }
    explicit Device(const Fixture& f):fixture(f) {}
    bool prepare(const Quad& q,std::string& err) override {
        if (int(q[0].op)==missing) return (err="missing ELF or graph",false);
        return true;
    }
    bool pin(std::span<const Chat> chats,Token mask,BatchViews& views,std::string&) override {
        CHECK(mask==128799);
        pc=tpc=0;
        ++pins;
        y.assign(chats.size(),Tokens{});
        for (auto& row:y) row.fill(-1);
        for (auto& v:views) v={1,2,3,4,5,{21,37,38,39},{37,38,39},{36,32},6,7,8};
        if (bad_view) views[2].pages=0;
        return true;
    }
    void check(const Call& a,const Expected& e,unsigned r) {
        CHECK(a.rank==r && a.chats==y.size() && a.op==e.op && a.stage==e.stage && a.hop==e.hop && a.slot==e.slot);
        CHECK(std::equal(a.taps.begin(),a.taps.end(),w36b::target_layer_ids.begin(),[](int x,unsigned z){return unsigned(x)==z;}));
        CHECK(a.global_kv==20 && a.windows[unsigned(std::max(0,e.stage))]==37+std::max(0,e.stage));
        CHECK(a.indices[0]==36 && a.indices[1]==32 && a.topk==768 && a.rms_eps==1e-20f);
        CHECK(a.spine_dim==512 && a.heads==8 && a.slopes==w36b::slopes && a.bridge_eps==1e-6f);
        CHECK(a.zero_draft_kv && a.causal && a.protect_slot0 && a.tail_width==5120);
        CHECK(a.core_k==8192 && a.top_m==16 && a.candidates==1024);
        for (auto x:a.inputs) if (auto t=x.weight) {
            CHECK(x.address==payload+t->offset && x.name==t->name);
            CHECK(Bytes(x.shape.width)*x.shape.height*x.shape.element_bytes==t->nbytes);
            CHECK(t>=fixture.ranks[r].tensors.data() && t<fixture.ranks[r].tensors.data()+728);
            used.insert(t->name);
            seen[r].insert(t);
        }
        if (!e.tag) { CHECK(!a.kernel()); return; }
        auto k=a.kernel();
        CHECK(k && a.outputs.size()==1 && a.inputs.size()+1==k->arity);
        const std::map<int,Name> symbols{
            {DS_AUX_TAG,"core_dspine2_aux_fuse_slot_bf16"},
            {DS_UNION_TAG,"core_dspine2_union_topk_i32"},
            {DS_SWA_TAG,"core_dspine2_swa_residual_bf16"},
            {DS_SPINE_TAG,"core_dspine2_spine_bridge_bf16"},
            {DS_TAIL_TAG,"core_dspine2_tail_proj_bf16"}};
        CHECK(k->symbol==symbols.at(e.tag));
        auto p=a.params;
        int c=int(y.size());
        int rows=(e.op==Op::bridge || (e.op==Op::aux && (e.mode==3 || e.stage==2))) ? 8*c : c;
        CHECK(p.magic==e.tag && p.mode==e.mode && p.rows==rows && p.arg==(e.arg<0 ? int(r):e.arg));
        const bool msg=e.op==Op::bridge && e.mode<2;
        CHECK(a.grid==unsigned(rows)*(msg ? 2:1));
        auto out=a.outputs[0];
        CHECK(out.shape.height==unsigned(rows));
        unsigned width=5120,bytes=2;
        if (e.op==Op::aux && !e.mode) width=256;
        if (e.op==Op::aux && e.mode==3) {
            CHECK(a.inputs[1].name=="slot0" && a.inputs[2].shape.width==7 && a.inputs[2].shape.height==5120);
            CHECK(a.inputs[3].shape.height==7*y.size() && a.inputs[4].name=="mask");
        }
        if (e.op==Op::sparse_union) {
            CHECK(a.inputs[0].name=="l36" && a.inputs[1].name=="l32" && a.inputs[2].name=="limit");
            width=768; bytes=4;
        }
        if (e.op==Op::swa && e.mode) {
            width=512;
            CHECK(a.inputs[4].shape.width==64 && a.inputs[4].shape.element_bytes==4);
        }
        if (msg) {
            width=128; bytes=4;
            CHECK(a.inputs[4].shape.width==512 && a.inputs[4].shape.element_bytes==4);
            if (!e.hop) recurrence[r]=out.address;
            else CHECK(a.inputs[3].address==recurrence[r] && out.address!=recurrence[r]);
        }
        if (e.op==Op::bridge && e.mode==2) CHECK(a.inputs[0].name=="state" && a.inputs[2].shape.width==2);
        if (e.op==Op::tail && !e.mode) width=1280;
        if (e.op==Op::tail && e.mode==2) CHECK(p.arg>=1 && p.arg<8 && a.inputs[2].shape.width==3);
        CHECK(out.shape.width==width && out.shape.element_bytes==bytes);
    }
    bool launch(const Quad& q,const BatchViews&,std::string& err) override {
        if (int(pc)==fail) return (err="device failure",false);
        auto e=expected.at(pc++);
        for (unsigned r=0;r<4;++r) check(q[r],e,r);
        if (e.tag) ++tpc;
        if (e.op==Op::first || e.op==Op::rescore) for (unsigned i=0;i<y.size();++i) {
            CHECK(y[i][e.slot]==-1);
            if (e.slot) CHECK(y[i][e.slot-1]==proposal(i,e.slot-1));
            y[i][e.slot]=proposal(i,e.slot);
        }
        return true;
    }
    bool collect(const std::array<View,4>& out,std::span<Tokens> dest,std::string&) override {
        CHECK(pc==expected.size() && dest.size()==y.size() && used==fixture.index);
        for (unsigned i=0;i<4;++i) CHECK(out[i].name=="tokens" && seen[i].size()==728);
        std::copy(y.begin(),y.end(),dest.begin());
        if (bad_id) dest.back()[7]=-1;
        return true;
    }
    void release() noexcept override { ++releases; }
};


struct Image final : Snapshot {
    unsigned lane{};
    int32_t first{};
    std::vector<Token> kv;
    std::array<Token,128> ring{};
    std::vector<int> compressed;
    void append(Token t,int32_t pos) {
        kv.push_back(t);
        ring[unsigned(pos)%128]=t;
        if (pos%2) compressed.push_back(t+ring[unsigned(pos-1)%128]);
    }
};
struct Target final : TargetPort {
    std::vector<Handle> live;
    std::vector<unsigned> keep;
    int veto=-1,abort=-1;
    unsigned published=0,rows=0;
    explicit Target(std::span<const Chat> chats) {
        for (auto x:chats) {
            auto v=std::make_unique<Image>();
            v->lane=x.slot;
            v->first=x.position;
            v->ring.fill(-1);
            v->append(x.anchor-1,x.position-1);
            live.push_back(std::move(v));
            keep.push_back(x.slot%9);
        }
    }
    const Image& image(unsigned i) const {return static_cast<const Image&>(*live[i]);}
    Handle snapshot(const Chat& x,std::string&) override {
        return std::make_unique<Image>(image(x.slot));
    }
    Handle fork(const Snapshot& parent,std::string&) override {
        return std::make_unique<Image>(static_cast<const Image&>(parent));
    }
    bool append_direct(Snapshot& s,dc::Row row,Token& next,std::vector<float>* logits,std::string&) override {
        Image& x=static_cast<Image&>(s);
        ++rows;
        CHECK(row.position==x.first+int(row.node) && row.node<9 && row.mask==(1u<<(row.node+1))-1);
        CHECK(row.group_begin==unsigned(row.position)/2*2 && row.block_begin==unsigned(row.position)/16*16);
        CHECK(x.kv.size()==1+row.node);
        CHECK(row.token==(row.node ? proposal(x.lane,row.node-1):Token(300+x.lane)));
        x.append(row.token,row.position);
        if (int(x.lane)==abort && row.node==6) return false;
        next=row.node<keep[x.lane] ? proposal(x.lane,row.node):Token(500+x.lane);
        if (logits) { logits->assign(129280,0); (*logits)[next]=1; }
        return true;
    }
    bool ready(const Snapshot& s,const dc::Result& path,std::string&) override {
        auto& x=static_cast<const Image&>(s);
        CHECK(path.count==keep[x.lane]+1);
        return int(x.lane)!=veto;
    }
    void publish(std::span<const Chat> chats,std::span<Handle> winners) noexcept override {
        ++published;
        for (size_t i=0;i<chats.size();++i) live[chats[i].slot].swap(winners[i]);
    }
};
void test_runner(Fixture& f,unsigned c) {
    auto p=Scratch::plan(c);
    constexpr Bytes sizes[]={2456320,9820416,19639552,39278592};
    CHECK(p.bytes==sizes[c==1 ? 0 : c==4 ? 1 : c==8 ? 2 : 3]);
    Bytes end=0;
    std::set<Name> names;
    for (auto& b:p.buffers) {
        CHECK(b.offset==w36b::align256(end) && b.bytes() && names.insert(b.name).second);
        end=b.offset+b.bytes();
    }
    CHECK(p.bytes==w36b::align256(end) && p.bytes<savings);
    Settings cfg=config;
    cfg.capacity=c;
    std::vector<Chat> chats;
    for (unsigned i=0;i<c;++i) chats.push_back({i,127+int(i),Token(300+i),77+i});
    Device d(f);
    DSpine2StageRunner runner;
    std::string err;
    if (!runner.bind(f.ranks,cfg,d,err)) throw std::runtime_error(err);
    CHECK(runner.scratch().bytes==p.bytes);
    for (unsigned k=0;k<9;++k) {
        Target target(chats);
        for (unsigned i=0;i<c;++i) target.keep[i]=(i+k)%9;
        std::vector<Result> result;
        bool logits=c==1 && k==8;
        if (!runner.step(chats,target,result,err,logits)) throw std::runtime_error(err);
        CHECK(result.size()==c && target.published==1 && target.rows==9*c && d.releases==d.pins);
        for (unsigned i=0;i<c;++i) {
            const auto& o=result[i].outcome;
            CHECK(o.accepted==target.keep[i] && o.kv_rows==o.accepted+1 && o.emitted_count==o.kv_rows);
            CHECK(!o.stopped && o.next_anchor==Token(500+i) && o.emitted[o.accepted]==o.next_anchor);
            if (logits) CHECK(result[i].logits.size()==9 && result[i].logits[8][o.next_anchor]==1);
            Image replay;
            replay.ring.fill(-1);
            replay.append(chats[i].anchor-1,chats[i].position-1);
            replay.append(chats[i].anchor,chats[i].position);
            for (unsigned j=0;j<o.accepted;++j) {
                CHECK(o.emitted[j]==proposal(i,j));
                replay.append(proposal(i,j),chats[i].position+1+int(j));
            }
            const auto& actual=target.image(i);
            CHECK(actual.kv==replay.kv && actual.ring==replay.ring && actual.compressed==replay.compressed);
        }
    }
    CHECK(d.pc==104 && d.tpc==46);
    std::cout<<"C="<<c<<" bytes="<<p.bytes<<" margin="<<savings-p.bytes<<" calls="<<d.pc
             <<" TPC="<<d.tpc<<" verify="<<9*c<<" accepts=0..8 PASS\n";
    for (int fault=0;fault<5;++fault) {
        Target t(chats);
        if (fault==0) t.veto=int(c)-1;
        if (fault==1) t.abort=int(c)-1;
        d.fail=fault==2 ? 40:-1;
        d.bad_id=fault==3;
        d.bad_view=fault==4;
        std::vector<Result> result;
        CHECK(!runner.step(chats,t,result,err) && !err.empty() && result.empty());
        CHECK(t.published==0 && d.releases==d.pins);
        for (unsigned i=0;i<c;++i) CHECK(t.image(i).kv.size()==1);
    }
}

void negatives(Fixture& f) {
    Device d(f);
    DSpine2StageRunner runner;
    std::string err;
    auto refuse=[&](auto ranks) {
        CHECK(!runner.bind(ranks,config,d,err) && !runner.bound() && !err.empty() && !d.pins);
    };
    for (auto k:kernels) {
        d.missing=int(k.op);
        refuse(f.ranks);
        CHECK(err.find(k.symbol)!=err.npos);
    }
    d.missing=int(Op::moe);
    refuse(f.ranks);
    d.missing=-1;
    for (unsigned i=0;i<4;++i) {
        auto r=f.ranks;
        r[i].tensors=r[i].tensors.subspan(1);
        refuse(r);
        r=f.ranks;
        r[i].memory.reserve=savings-Scratch::plan(16).bytes;
        refuse(r);
        r=f.ranks;
        r[i].arena=r[i].payload;
        refuse(r);
    }
    d.extra=savings-Scratch::plan(16).bytes;
    refuse(f.ranks);
    d.extra=0;
    auto& t=f.states[1].table();
    auto old=t[0];
    t[0].dtype="F64"; refuse(f.ranks); t[0]=old;
    t[0].offset=t[1].offset; refuse(f.ranks); t[0]=old;
    f.states[0].config.zero_draft_kv=false; refuse(f.ranks); f.states[0].config.zero_draft_kv=true;
    for (auto flag:{"","0","true","01","1 "}) {
        f.states[0].config.enabled=sc::switch_on(flag);
        refuse(f.ranks);
    }
    f.states[0].config.enabled=true;
    auto cfg=config;
    cfg.capacity=17;
    CHECK(!runner.bind(f.ranks,cfg,d,err));
    CHECK(runner.bind(f.ranks,config,d,err));
    std::array<Chat,2> dup{{{0,127,300,1},{0,127,300,1}}};
    Target target(dup);
    std::vector<Result> results;
    CHECK(!runner.step(dup,target,results,err) && !d.pins);
    CHECK(runner.step(std::span(dup).first(1),target,results,err));
    CHECK(results.size()==1 && target.rows==9);
    cfg=config;
    cfg.eos=proposal(0,2);
    Target terminal(dup);
    terminal.keep[0]=3;
    CHECK(runner.bind(f.ranks,cfg,d,err));
    CHECK(runner.step(std::span(dup).first(1),terminal,results,err));
    auto& out=results.front().outcome;
    CHECK(out.stopped && out.next_anchor==-1 && out.accepted==3 && out.emitted_count==3);
    CHECK(terminal.rows==4 && terminal.image(0).kv.back()==cfg.eos);
}
} // namespace

int main(int argc,char** argv) try {
    Fixture f(argc>1 ? argv[1]:"refs/model.safetensors.index.json");
    for (unsigned c:{1,4,8,16}) test_runner(f,c);
    negatives(f);
    std::cout<<"TP4 keys=2456 shared=2392 BF16=58 F32=5 I64=1 missing=0 unused=0\n"
             <<"Failure isolation, ABI and exact replay PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<'\n';
    return 1;
}

