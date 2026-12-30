// SPDX-License-Identifier: Apache-2.0
#pragma clang fp contract(off)
#define LOCAL __local__
#define ROLL _Pragma("clang loop unroll(disable)")
#define AT(t,x,y) gen_addr((int5){x,y,0,0,0},t)
#define B(t,x,y) s_convert_bf16_to_f32(s_bf16_ld_g(AT(t,x,y)))
#define F(t,x,y) s_f32_ld_g(AT(t,x,y))
#define I(t,x,y) s_i32_ld_g(AT(t,x,y))
#define PB(t,x,y,v) s_bf16_st_g(AT(t,x,y),s_convert_f32_to_bf16((v),SW_RHNE))
#define PI(t,x,y,v) s_i32_st_g(AT(t,x,y),v)
#define PF(t,x,y,v) s_f32_st_g(AT(t,x,y),v)
#define RN(x) s_convert_bf16_to_f32(s_convert_f32_to_bf16((x),SW_RHNE))
#define W44_MAIN main
#define BEGIN get_index_space_offset()[0]
#define COUNT get_index_space_size()[0]
typedef unsigned int U;
typedef union { float f; U u; } Bits;
static inline float real32(U u){ Bits z; z.u=u; return z.f; }
static inline U raw32(float x){ Bits z; z.f=x; return z.u; }
static inline int valid(float x){ return (raw32(x)&0x7fffffffU)<0x7f800000U; }
static inline float inv(float x){
    float y=real32(0x7ef127eaU-raw32(x));
    ROLL for(int l=0;l<4;l++) y+=y*(1.0f-x*y);
    return y;
}
static inline float rsq(float x){
    float y=real32(0x5f3759dfU-(raw32(x)>>1));
    ROLL for(int l=0;l<4;l++) y*=1.5f-0.5f*x*y*y;
    return y;
}
// Only nonpositive arguments are required by the stable softmax and sigmoid.
static inline float ex(float x){
    if(x<=-87.0f) return 0;
    // Match the oracle's truncating C cast and the vector exp64 path.
    // Nearest rounding picks -1 instead of 0 even for x near zero.
    int n=s_convert_f32_to_i32(x*1.44269504089f-0.5f,SW_RZ);
    float z=(x-(float)n*0.693145752f)-(float)n*1.42860676533e-6f;
    return real32((U)(n+127)<<23)*(1+z*(1+z*(.5f+z*(.166666667f+z*(.041666667f+
        z*(.0083333333f+z*(.001388889f+z*.0001984127f)))))));
}
static inline float sig(float x){
    float e=ex(x>0?-x:x);
    return (x<0?e:1.0f)*inv(1+e);
}
typedef struct { U lo,hi; } VA;
// A fresh MMIO read ties each scalar GEN_ADDR to the current descriptor.
// All word arrays accessed here are at least four-byte aligned.
static inline int rebased_word(tensor tab,int col){
    col+=(int)(get_tensor_base_addr_low(0)&3u);
    return I(tab,col,0);
}
static inline VA indirect_va(tensor tab){
    VA result={(U)rebased_word(tab,0),(U)rebased_word(tab,1)};
    return result;
}
static inline VA addr(tensor tab,int word){
    VA v={(U)I(tab,word*2,0),(U)I(tab,word*2+1,0)};
    return v;
}
static inline VA plus_bytes(VA v,U n){
    U lo=v.lo+n; v.hi+=lo<v.lo; v.lo=lo; return v;
}
static inline VA table_base(void){
    VA v={get_tensor_base_addr_low(0),get_tensor_base_addr_high(0)};return v;
}
// GEN_ADDR clamps out-of-shape coordinates. Rebase the local descriptor and
// restore it for the next row. No changes to the memory containing the VAs.
static inline void point(VA v, U words){
    set_tensor_base_addr_low(0,v.lo);set_tensor_base_addr_high(0,v.hi);
    set_dim_size(0,0,words);
}
static inline float ext_b(tensor t,int x){
    return real32(((U)I(t,x>>1,0)<<((1-(x&1))*16))&0xffff0000U);
}
static inline void copy_b(tensor src,int from,tensor dst,int to,int width){
    ROLL for(int j=0;j<width;j+=128)
        v_bf16_st_tnsr((int5){j,to},dst,v_bf16_ld_tnsr_b((int5){j,from},src));
}
static inline void frozen_copy(tensor tab,VA v,tensor dst,int row,int width){
    point(v,width>>1);
    ROLL for(int j=0;j<width;j+=128)
        v_bf16_st_tnsr((int5){j,row},dst,(bfloat128)v_i32_ld_tnsr_b((int5){j>>1},tab));
}
static inline int byte_at(tensor t,int x,int y){
    return (int)(((U)I(t,x>>2,y)>>((x&3)*8))&255u);
}
static inline float scale_at(tensor t,int x,int y,int cols){
    if(cols==576){x+=18*(y&1);y>>=1;}
    int e=byte_at(t,x,y);
    return e==0?real32(0x00400000u):real32((U)e<<23);
}
#define H 5120
#define M 0x44534231
#define EMPTY real32(0xff800000U)
#define LOOP(j,n) ROLL for(int j=0;j<(n);++j)
#define ROWARGS tensor a,tensor b,tensor c,tensor d,tensor e,tensor f,tensor g,tensor h,tensor i,tensor j,tensor k,tensor l,tensor m,tensor n,tensor o,tensor p
#define SRFS int magic,int phase,int rank,int chats,int stage,int hop,int slot,int extra,int vocab
#define PART(x) (GROUP==x)

#define LD(t,x,y) convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){x,y},t),SW_LINEAR)
#define PACK(x) convert_float128_to_bfloat128((x),SW_LINEAR|SW_RHNE)
#if GROUP!=3 && GROUP!=4
static inline float64 exp64(float64 a){
    float64 safe=v_f32_max_b(a,-87.0f);
    int64 n=v_convert_f32_to_i32_b(safe*1.44269504089f-0.5f,SW_RZ);
    float64 k=v_convert_i32_to_f32_b(n);
    float64 z=(safe-k*0.693145752f)-k*1.42860676533e-6f;
    float64 u=as_float64(as_uint64(n+127)<<23)*(1+z*(1+z*(.5f+z*(.166666667f+z*(.041666667f+
        z*(.0083333333f+z*(.001388889f+z*.0001984127f)))))));
    return v_f32_sel_grt_f32_b(a,-87.0f,u,(float64)0);
}
static inline float64 inv64(float64 d){
    float64 y=as_float64((uint64)0x7ef127eaU-as_uint64(d));
    LOOP(v,4) y+=y*(1.0f-d*y);
    return y;
}
#endif
#if PART(0)
static inline float64 silu64(float64 x){
    float64 u=exp64(v_f32_sel_grt_f32_b(x,0.0f,-x,x));
    return x*v_f32_sel_less_f32_b(x,0.0f,u,(float64)1.0f)*inv64(1.0f+u);
}
#endif
#if GROUP!=4
// The scalar oracle accumulates in K order. Tree reductions can change the
// last FP32 word and hence the winner. Shuffle one dual group at a time
// through lane zero, retaining the running value across all 64 products.
#define SWAP_PAIR (SW_GROUP0_EN|SW_GROUP1_EN|SW_DUAL_GROUP0_EN|SW_DUAL_GROUP1_EN|SW_DUAL_GROUP2_EN|SW_DUAL_GROUP3_EN)
static inline float64 ordered(float64 sum,float64 x){
    LOOP(dg,4){
        LOOP(gr,2){
            // Constant controls remove the inner loop and its scalar broadcasts.
            // Keep the eight FP32 additions dependent in oracle order.
            #pragma clang loop unroll(full)
            for(int v=0;v<8;++v) sum+=v_f32_shuffle_b(x,(uchar256)(128+v),0,x);
            x=v_f32_mov_group_b(x,0xffffffffu,SWAP_PAIR,x);
        }
        x=v_f32_mov_dual_group_all_b(x,0xffffffffu,1,2,3,0,MkWrA(3,3,3,3),x);
    }
    return sum;
}
#if GROUP!=3
static inline float64 splat_first(float64 x){
    float64 a=v_f32_mov_dual_group_all_b(x,0xffffffffu,0,0,0,0,MkWrA(3,3,3,3),x);
    float64 b=v_f32_mov_group_b(a,0xffffffffu,SWAP_PAIR,a);
    float64 even=v_f32_sel_less_u32_b(read_lane_id_4b_b()&15u,8u,a,b);
    return v_f32_shuffle_b(even,(uchar256)128,0,even);
}
static inline float64 rsq64(float64 x){
    float64 y=as_float64((uint64)0x5f3759dfU-(as_uint64(x)>>1));
    LOOP(step,4) y*=1.5f-0.5f*x*y*y;
    return y;
}
#endif
#endif
#if PART(1) || PART(2)
static LOCAL float coeff[24];
#if PART(2)
static inline float64 router_score64(float64 x){
    float64 u=exp64(v_f32_sel_grt_f32_b(x,0.0f,-x,x));
    float64 t=u*inv64(2.0f+u),z=t*t;
    float64 s=v_f32_sel_grt_f32_b(x,0.0f,x,(float64)0)+
         2.0f*t*(1+z*(.333333333f+z*(.2f+z*(.142857143f+z*(.111111111f+z*.09090909f)))));
    // A NaN dot must stay invalid even if the exponential clamp selects zero.
    return v_f32_sel_less_u32_b(as_uint64(x)&0x7fffffffu,0x7f800001u,s*rsq64(s+1.e-30f),x);
}
#endif
// Each of the 25 independent HC outputs owns a box. Accumulate across
// K in 64 FP32 lanes before one final lane fold. No BF16 cast of F32 fn.
static inline void dot_box(tensor src,tensor mat,tensor dst,int box){
    int r=0,z=box;
    while(z>=25){z-=25;++r;}
    float64 lo=0,hi=0;
    ROLL for(int u=0;u<4*H;u+=128){
        float128 val=LD(src,u,r),w;
        if(z==24) w=val;
        else {
            w.v1=v_f32_ld_tnsr_b((int5){u,z},mat);
            w.v2=v_f32_ld_tnsr_b((int5){u+64,z},mat);
        }
        lo+=val.v1*w.v1;
        hi+=val.v2*w.v2;
    }
    float64 acc=ordered((float64)0,lo+hi);
    v_f32_st_tnsr_partial((int5){z,r},dst,acc,0,0);
}
// A sublayer reads the streams through the mix of the sublayer before it (`carried`) and leaves its own mix in `own`
// for the next one. Its own mix only shapes the state handed to the bridge, in hc_post.
static inline void hc_pre(tensor x,tensor base,tensor dots,tensor scale,tensor out,tensor hc,tensor carried,tensor own,int r){
    float ms=F(dots,24,r);
    float rms=rsq(ms*(1.0f/20480.0f)+1.e-20f);
    LOOP(z,24){
        float val=F(dots,z,r)*rms*F(scale,z<4?0:z<8?1:2,0)+F(base,z,0);
        coeff[z]=z<4?sig(val)+1.e-6f:z<8?2*sig(val):val;
    }
    LOOP(u,4){
        int q=8+4*u;
        float mx=coeff[q];
        LOOP(z,4) if(coeff[q+z]>mx) mx=coeff[q+z];
        float total=0;
        LOOP(z,4){coeff[q+z]=ex(coeff[q+z]-mx);total+=coeff[q+z];}
        float div=inv(total);
        LOOP(z,4) coeff[q+z]=coeff[q+z]*div+1.e-6f;
    }
    LOOP(t,39) LOOP(u,4){
        int q=8+((t&1)?u*4:u),step=(t&1)?1:4;
        float sum=1.e-6f;
        LOOP(z,4) sum+=coeff[q+z*step];
        float div=inv(sum);
        LOOP(z,4) coeff[q+z*step]*=div;
    }
    LOOP(z,24) PI(hc,z,r,(int)raw32(coeff[z]));
    LOOP(z,4){PF(own,z,r,coeff[z]);coeff[z]=F(carried,z,r);}
    // Cache the rounded mix once. The next launch consumes it only after
    // this row's ordered norm is complete. Reuse the dead first HC dot.
    float64 sum=0;
    ROLL for(int u=0;u<H;u+=128){
        float128 v;
        v.v1=0;v.v2=0;
        LOOP(z,4){
            float128 tile=LD(x,z*H+u,r);
            v.v1+=coeff[z]*tile.v1;v.v2+=coeff[z]*tile.v2;
        }
        bfloat128 rounded=PACK(v);
        v_bf16_st_tnsr((int5){u,r},out,rounded);
        v=convert_bfloat128_to_float128(rounded,SW_LINEAR);
        sum=ordered(sum,v.v1*v.v1);
        sum=ordered(sum,v.v2*v.v2);
    }
    float64 gain=rsq64(splat_first(sum)*(1.0f/5120.0f)+1.e-20f);
    v_f32_st_tnsr_partial((int5){0,r},dots,gain,0,0);
}
static inline void hc_scale(tensor mix,tensor norm,tensor dots,int box){
    int row=0;
    while(box>=3){box-=3;++row;}
    float gain=F(dots,0,row);
    ROLL for(int u=128*box;u<H;u+=384){
        float128 v=LD(mix,u,row),weight=LD(norm,u,0);
        v.v1=v.v1*gain*weight.v1;v.v2=v.v2*gain*weight.v2;
        v_bf16_st_tnsr((int5){u,row},mix,PACK(v));
    }
}

static inline void hc_post(tensor x,tensor hc,tensor part,tensor out,tensor state,tensor mix,int box,int attn){
    int r=0;
    while(box>=40){box-=40;++r;}
    int u=box<<7;
    LOOP(z,24) coeff[z]=real32((U)I(hc,z,r));
    if(attn && !box){LOOP(z,4) PF(mix,z,r,coeff[z]);}
    float128 p=LD(part,u,r),v;
    v.v1=0;v.v2=0;
    LOOP(z,4){
        float128 y;
        y.v1=p.v1*coeff[4+z];y.v2=p.v2*coeff[4+z];
        LOOP(t,4){
            float128 a=LD(x,t*H+u,r);
            float k=coeff[8+4*t+z];
            y.v1+=a.v1*k;y.v2+=a.v2*k;
        }
        bfloat128 rounded=PACK(y);
        v_bf16_st_tnsr((int5){z*H+u,r},out,rounded);
        if(attn){
            float128 h=convert_bfloat128_to_float128(rounded,SW_LINEAR);
            v.v1+=h.v1*coeff[z];v.v2+=h.v2*coeff[z];
        }
    }
    if(attn) v_bf16_st_tnsr((int5){u,r},state,PACK(v));
}
#endif
#if GROUP==5 || PART(1)
static LOCAL float scratch[512];
// Angle reduction by doubling avoids a loss of precision at long positions.
static inline void rotate(int pos,int inverse,int offset){
    float freq=1;
    LOOP(u,32){
        // YaRN with original context 65536, beta fast/slow 32/1, factor 16.
        // floor/ceil of the two correction dimensions are 15 and 25.
        float ramp=u<16?0.0f:u>=25?1.0f:(float)(u-15)*.1f;
        float angle=0,step=freq*(1.0f-.9375f*ramp);
        for(int bits=pos;bits>0;bits>>=1){
            if(bits&1) angle+=step;
            if(angle>3.141592654f) angle-=6.283185307f;
            if(angle< -3.141592654f) angle+=6.283185307f;
            step+=step;
            if(step>3.141592654f) step-=6.283185307f;
            if(step< -3.141592654f) step+=6.283185307f;
        }
        float sign=1;
        if(angle>1.570796327f){angle=3.141592654f-angle;sign=-1;}
        if(angle< -1.570796327f){angle=-3.141592654f-angle;sign=-1;}
        float z=angle*angle;
        float cs=sign*(1+z*(-.5f+z*(.041666667f+z*(-.001388889f+z*(.00002480159f-z*.000000275573f)))));
        float sn=angle*(1+z*(-.166666667f+z*(.008333333f+z*(-.0001984127f+z*(.00000275573f-z*.000000025052f)))));
        if(inverse) sn=-sn;
        float re=scratch[offset+448+2*u],im=scratch[offset+449+2*u];
        scratch[offset+448+2*u]=re*cs-im*sn;scratch[offset+449+2*u]=im*cs+re*sn;
        freq*=0.6876560219f;
    }
}
#endif
#if PART(3)
static LOCAL int ids[1024];
static LOCAL float scores[1024];
static inline int better(float x,int id,float y,int prev){
    return x>y || (x==y && id<prev);
}
static inline void insert_score(int id,float score,int cap){
    if(!valid(score)||id<0||!better(score,id,scores[cap-1],ids[cap-1])) return;
    int at=cap-1;
    while(at>0 && better(score,id,scores[at-1],ids[at-1])){
        scores[at]=scores[at-1];ids[at]=ids[at-1];--at;
    }
    scores[at]=score;ids[at]=id;
}
// The best scores of a row of matrix engine logits, in two launches. Phase 45 finds the cut, the highest score that at
// least `want` ids reach, and marks every id that reaches it. Phase 46 writes the marked ids, lowest id first, and at the
// cut itself only as many as still fit: an exact tie goes to the smaller id, as in insert_score. The TP merge sorts.
//
// Marks: 16 ids a word. A store covers 1024 ids, word 16*q+v holding quarter q of its vector v. Two words follow
// the last store of a row: the cut, and how many ids may be taken at the cut.
#define MARKS(span) ((((span)+1023)>>10)<<6)

// Order of the finite scores as unsigned words from 1 up, both zeros equal. Everything else is 0.
static inline uint64 score_key(float64 x){
    uint64 bits=as_uint64(x+(float64)0.0f);
    uint64 flip=as_uint64(as_int64(bits)>>31)|0x80000000u;
    return v_u32_sel_less_u32_b(bits&0x7fffffffu,0x7f800000u,bits^flip,(uint64)0u);
}
// Ids outside the prefix list hold all ones in `keep`: their score becomes a NaN, which has no order.
static inline uint64 key_at(tensor logits,tensor keep,int prefix,int u,int source){
    float64 x=v_f32_ld_tnsr_b((int5){u,source},logits);
    if(prefix) x=as_float64(as_uint64(x)|as_uint64(v_i32_ld_tnsr_b((int5){u,0},keep)));
    return score_key(x);
}
// Each lane gets the sum of its 16 lanes. Without index bit 5 a shuffle gives both groups of 8 lanes the picks of the
// first, so the two are added before it.
static inline float64 sum_quarter(float64 x){
    x+=v_f32_mov_group_b(x,0xffffffffu,SWAP_PAIR,x);
    float64 part[4];
    #pragma clang loop unroll(full)
    for(int v=0;v<4;++v)
        part[v]=v_f32_shuffle_b(x,(uchar256)(128+2*v),0,x)+v_f32_shuffle_b(x,(uchar256)(129+2*v),0,x);
    return (part[0]+part[1])+(part[2]+part[3]);
}
// Each lane gets the sum of all 64. Exact for the counts here, which stay below 2^24.
static inline uint64 total(uint64 count){
    float64 sum=sum_quarter(v_convert_i32_to_f32_b(as_int64(count)));
    sum+=v_f32_mov_dual_group_all_b(sum,0xffffffffu,1,0,3,2,MkWrA(3,3,3,3),sum);
    sum+=v_f32_mov_dual_group_all_b(sum,0xffffffffu,2,3,0,1,MkWrA(3,3,3,3),sum);
    return as_uint64(v_convert_f32_to_i32_b(sum,SW_RZ));
}
// The highest key that at least `want` ids reach, two bits a pass, or 1 where the row has fewer finite scores.
static inline uint64 find_cut(tensor logits,tensor keep,int prefix,int source,int want,int span){
    uint64 cut=0u,one=1u,none=0u,need=(U)want;
    ROLL for(int shift=30;shift>=0;shift-=2){
        uint64 c1=cut+(1u<<shift),c2=cut+(2u<<shift),c3=cut+(3u<<shift);
        uint64 n1=0u,n2=0u,n3=0u;
        // Four vectors an iteration fill the latency gaps of one another.
        #pragma clang loop unroll_count(4)
        for(int u=0;u<span;u+=64){
            uint64 key=key_at(logits,keep,prefix,u,source);
            n1+=v_u32_sel_less_u32_b(key,c1,none,one);
            n2+=v_u32_sel_less_u32_b(key,c2,none,one);
            n3+=v_u32_sel_less_u32_b(key,c3,none,one);
        }
        cut=v_u32_sel_less_u32_b(total(n1),need,cut,c1);
        cut=v_u32_sel_less_u32_b(total(n2),need,cut,c2);
        cut=v_u32_sel_less_u32_b(total(n3),need,cut,c3);
    }
    return v_u32_sel_less_u32_b(cut,one,one,cut);
}
static inline void head_scan(tensor logits,tensor marks,tensor keep,int prefix,int source,int row,int want,int span){
    // A constant flag in each copy keeps the branch out of the counting loop.
    uint64 cut=prefix?find_cut(logits,keep,1,source,want,span):find_cut(logits,keep,0,source,want,span);
    uint64 lane=read_lane_id_4b_b(),above=0u,one=1u,none=0u;
    int64 slot=as_int64(lane&15u);
    float64 bit=as_float64(((lane&15u)+127u)<<23);
    ROLL for(int base=0;base<span;base+=1024){
        int64 words=0;
        ROLL for(int v=0;v<16;++v){
            int u=base+64*v;
            if(u>=span) break;
            uint64 key=key_at(logits,keep,prefix,u,source);
            above+=v_u32_sel_less_u32_b(cut,key,one,none);
            int64 marked=v_convert_f32_to_i32_b(sum_quarter(v_f32_sel_geq_u32_b(key,cut,bit,(float64)0.0f)),SW_RZ);
            words=v_i32_sel_eq_i32_b(slot,(int64)v,marked,words);
        }
        v_i32_st_tnsr((int5){base>>4,row},marks,words);
    }
    uint64 tail=v_u32_sel_eq_u32_b(lane,none,cut,(uint64)(U)want-total(above));
    v_i32_st_tnsr_partial((int5){MARKS(span),row},marks,as_int64(tail),1,0);
}
static inline U scalar_key(float x){
    U bits=raw32(x);
    if((bits&0x7fffffffU)==0) bits=0;
    return !valid(x)?0U:(bits>>31)?~bits:bits|0x80000000U;
}
static inline void head_pick(tensor logits,tensor marks,tensor out,int source,int row,int want,int span,int first){
    U cut=(U)I(marks,MARKS(span),row);
    int ties=I(marks,MARKS(span)+1,row),used=0;
    ROLL for(int base=0;base<span;base+=16){
        U left=(U)I(marks,((base>>10)<<6)+(((base>>4)&3)<<4)+((base>>6)&15),row);
        while(left && used<want){
            U low=left&(0U-left);
            int z=base+(int)(raw32((float)(int)low)>>23)-127;
            left^=low;
            float score=F(logits,z,source);
            if(scalar_key(score)==cut){
                if(ties<=0) continue;
                --ties;
            }
            PI(out,2*used,row,first+z);PI(out,2*used+1,row,(int)raw32(score));
            ++used;
        }
    }
    ROLL for(int z=used;z<want;++z){PI(out,2*z,row,-1);PI(out,2*z+1,row,(int)raw32(EMPTY));}
}
#endif
#if GROUP<=3
void W44_MAIN(ROWARGS,SRFS){
    if(magic!=M||rank<0||rank>=4||chats<1||chats>16||vocab<=0||(vocab&3)) return;
    if((phase==4||phase==5||phase==8||phase==38)&&(stage<0||stage>2)) return;
    if((phase==12||phase==14)&&(hop<0||hop>1)) return;
    if((phase==25||phase==26)&&(slot<1||slot>7)) return;
    ROLL for(int r=BEGIN,end=BEGIN+COUNT;r<end;r++){
#if GROUP!=2
        int chat=r>>3,s=r&7;
#endif
#if PART(0)
        if(phase==1){
            VA save=table_base();
            int id=I(a,44+8*r,0),pos=I(a,42+8*r,0),mask=I(a,34,0);
            if(id<0||id>=vocab||mask<0||mask>=vocab||pos<0) return;
            LOOP(u,8){PI(b,u,r,u?mask:id);PI(c,u,r,pos+u);}
            VA emb=addr(a,0),fin=addr(a,4),t0=addr(a,5),t1=addr(a,6),t2=addr(a,7),t3=addr(a,8);
            VA idx0=addr(a,12),idx1=addr(a,13),lim=addr(a,14),ph=addr(a,15);
            LOOP(z,3){
                VA win=plus_bytes(addr(a,9+z),r*131072u);
                point(win,32768);
                LOOP(q,128){
                    ROLL for(int u=0;u<512;u+=128)
                        v_bf16_st_tnsr((int5){u,(r*3+z)*128+q},n,(bfloat128)v_i32_ld_tnsr_b((int5){q*256+(u>>1)},a));
                }
                point(save,256);
            }
            frozen_copy(a,plus_bytes(t0,r*10240u),d,r,H);
            frozen_copy(a,plus_bytes(t1,r*10240u),e,r,H);
            frozen_copy(a,plus_bytes(t2,r*10240u),f,r,H);
            frozen_copy(a,plus_bytes(t3,r*10240u),g,r,H);
            frozen_copy(a,plus_bytes(fin,r*10240u),h,r,H);
            frozen_copy(a,plus_bytes(emb,id*10240u),i,r,H);
            frozen_copy(a,plus_bytes(emb,mask*10240u),j,r,H);
            point(plus_bytes(idx0,r*2048u),512);LOOP(u,512) PI(k,u,r,I(a,u,0));
            point(plus_bytes(idx1,r*2048u),512);LOOP(u,512) PI(l,u,r,I(a,u,0));
            point(plus_bytes(lim,r*4u),1);PI(m,0,r,rebased_word(a,0));
            point(plus_bytes(ph,r*256u),64);LOOP(u,64) PI(o,u,r,I(a,u,0));
            PB(p,0,r,0.0f);point(save,256);
        }
        if(phase==2 && (extra==2||extra==4)){
            ROLL for(int u=0;u<H;u+=128){
                bfloat128 v=v_bf16_ld_tnsr_b((int5){u,r},a),w=v_bf16_ld_tnsr_b((int5){u,r},b);
                if(extra==2){
                    v_bf16_st_tnsr((int5){u,r},c,v);
                    v_bf16_st_tnsr((int5){H+u,r},c,w);
                }else{
                    v_bf16_st_tnsr((int5){u,r},e,v);
                    v_bf16_st_tnsr((int5){H+u,r},e,w);
                    v_bf16_st_tnsr((int5){2*H+u,r},e,v_bf16_ld_tnsr_b((int5){u,r},c));
                    v_bf16_st_tnsr((int5){3*H+u,r},e,v_bf16_ld_tnsr_b((int5){u,r},d));
                }
            }
        }
        if(phase==3){
            ROLL for(int u=0;u<H;u+=128){
                bfloat128 v=v_bf16_ld_tnsr_b((int5){u,r},a);
                LOOP(z,4) v_bf16_st_tnsr((int5){z*H+u,r},c,v);
            }
            // The first sublayer has none before it: it reads stream 0 as it is.
            LOOP(z,4) PF(d,z,r,z?0.0f:1.0f);
        }
        if(phase==4){
            int pos=I(b,0,r);
            if(pos>0){
                VA save=table_base();
                frozen_copy(a,plus_bytes(addr(a,9+stage),(r*128+((pos-1)&127))*1024u),c,r,512);
                point(save,256);
            }else {LOOP(u,512) PB(c,u,r,0.0f);}
        }
        if(phase==5 && I(b,0,r)>0) copy_b(a,r,c,(r*3+stage)*128+((I(b,0,r)-1)&127),512);
        if(phase==11){LOOP(u,128){float v=B(a,u,r);PB(b,u,r,v*sig(v)*B(b,u,r));}}
        if(phase==43){
            // The slot contexts' low rank half is 7 slots by 128 channels, activated in place.
            ROLL for(int u=0;u<896;u+=128){
                float128 v=LD(a,u,r);
                v.v1=silu64(v.v1);v.v2=silu64(v.v2);
                v_bf16_st_tnsr((int5){u,r},a,PACK(v));
            }
        }
        if(phase==12){
            float gain=F(b,hop,0);
            ROLL for(int u=0;u<H;u+=128){
                float128 x=LD(a,u,r),y=LD(c,u,r);
                x.v1+=gain*y.v1;x.v2+=gain*y.v2;
                v_bf16_st_tnsr((int5){u,r},c,PACK(x));
            }
        }
        if(phase==15){
            float128 v;
            v.v1=v_f32_ld_tnsr_b((int5){0,r},a);v.v2=v_f32_ld_tnsr_b((int5){64,r},a);
            v_bf16_st_tnsr((int5){0,r},b,PACK(v));
        }
        if(phase==16){
            float sum=0;LOOP(z,4) sum+=F(d,z,r);
            float gain=s?inv(sum>1.e-6f?sum:1.e-6f):0;
            ROLL for(int u=0;u<H;u+=128){
                float128 delta;
                delta.v1=0;delta.v2=0;
                if(s){
                    float128 x=LD(c,u,r),y=LD(b,u,r);
                    delta.v1=(x.v1-y.v1)*gain;delta.v2=(x.v2-y.v2)*gain;
                }
                LOOP(z,4){
                    float128 x=LD(a,z*H+u,r);
                    x.v1+=delta.v1;x.v2+=delta.v2;
                    v_bf16_st_tnsr((int5){z*H+u,r},e,PACK(x));
                }
            }
        }
        if(phase==21){
            float mix[4];
            LOOP(z,4) mix[z]=F(c,z,r);
            ROLL for(int u=0;u<H;u+=128){
                float128 v;v.v1=0;v.v2=0;
                LOOP(z,4){float128 x=LD(a,z*H+u,r);v.v1+=mix[z]*x.v1;v.v2+=mix[z]*x.v2;}
                v_bf16_st_tnsr((int5){u,r},b,PACK(v));
            }
        }
        if(phase==23){LOOP(u,8) PI(b,u,r,u?-1:I(a,0,r*8));}
        if(phase==24){
            copy_b(a,r,b,r,H);
            ROLL for(int u=0;u<H;u+=128) v_bf16_st_tnsr((int5){H+u,r},b,(bfloat128)0);
        }
        if(phase==25){
            int id=I(b,slot-1,r),row=r*8+slot;
            if(id<0||id>=vocab) return;
            VA save=table_base();point(plus_bytes(addr(a,0),id*10240u),H/2);
            copy_b(c,row,g,r,H);copy_b(d,row,h,r,1280);copy_b(e,row,i,r,1280);
            float64 ms=0;
            LOOP(pass,2){
                float64 gain=rsq64(splat_first(ms)*.0001953125f+1.e-6f);
                ROLL for(int u=0;u<H;u+=128){
                    bfloat128 raw=(bfloat128)v_i32_ld_tnsr_b((int5){u>>1},a);
                    float128 v=convert_bfloat128_to_float128(raw,SW_LINEAR);
                    if(!pass){
                        ms=ordered(ms,v.v1*v.v1);ms=ordered(ms,v.v2*v.v2);
                        v_bf16_st_tnsr((int5){u,r},j,(bfloat128)0);
                    }else{
                        float128 w=LD(f,u,0);
                        v.v1=v.v1*gain*w.v1;v.v2=v.v2*gain*w.v2;
                        v_bf16_st_tnsr((int5){H+u,r},j,PACK(v));
                    }
                }
            }
            point(save,256);
        }
#endif


#if PART(1) || PART(2)
        if(phase==29) dot_box(a,b,c,r);
        if(phase==30) hc_pre(a,b,c,d,e,f,g,h,r);
        if(phase==41) hc_scale(a,b,c,r);
#endif
#if PART(1)
        // One 32-key stripe per box. Compact valid global leaves within
        // their stripe only, so duplicates and online update order survive.
        if(phase==38){
            int stripe=r&31,owner=r>>5;
            if(stripe>=30) continue;
            int pos=I(d,0,owner),used=0,start=owner*extra+32*stripe;
            if(stripe>=4 && stripe<28){
                VA save=table_base(),roots=addr(a,2),limits=addr(a,14);
                point(plus_bytes(limits,owner*4u),1);int limit=rebased_word(a,0);
                point(plus_bytes(roots,owner*8u),2);VA root=indirect_va(a);
                if(pos!=0 && (root.lo|root.hi) && !(root.lo&7u) && !((root.hi^save.hi)&0xffff0000u)){
                    LOOP(t,32){
                        int id=I(b,32*(stripe-4)+t,owner);
                        if(id<0||id>=limit) continue;
                        point(plus_bytes(root,(U)id*8u),2);
                        VA leaf=indirect_va(a);
                        if(!(leaf.lo|leaf.hi)||(leaf.lo&1u)||((leaf.hi^save.hi)&0xffff0000u)) continue;
                        point(leaf,256);
                        int dep=(int)(get_tensor_base_addr_low(0)&1u);
                        LOOP(v,4){
                            bfloat128 raw=(bfloat128)v_i32_ld_tnsr_b((int5){dep+64*v},a);
                            v_bf16_st_tnsr((int5){128*v,start+used},c,raw);
                        }
                        ++used;
                    }
                }
                point(save,256);
                PI(g,stripe-4,owner,used);
            }else if(stripe<4){
                LOOP(t,32){
                    int wr=pos-128+32*stripe+t;
                    if(wr>=0) copy_b(e,(owner*3+stage)*128+(wr&127),c,start+t,512);
                    else LOOP(v,4) v_bf16_st_tnsr((int5){128*v,start+t},c,(bfloat128)0);
                }
                used=32;
            }else if(stripe==28){
                LOOP(t,8) copy_b(f,8*owner+t,c,start+t,512);
                used=8;
            }
            ROLL for(int t=used;t<32;++t)
                LOOP(v,4) v_bf16_st_tnsr((int5){128*v,start+t},c,(bfloat128)0);
        }
        if(phase==8){
            int q=r&15,row=r>>4;
            chat=row>>3;s=row&7;
            int pos=I(d,0,chat);
            float64 hi=F(e,q,0),den=1;
            float64 num[8];
            LOOP(v,8) num[v]=0;
            // QK is FP32 MME output. Skip all padding before softmax.
            // One exponent is always exp(0) for finite logits.
            ROLL for(int stripe=-1;stripe<=24;++stripe){
                int first=stripe<0?0:128+32*stripe;
                int count=stripe<0?128:stripe==24?s+1:I(c,stripe,chat);
                int begin=stripe<0&&pos<128?128-pos:0;
                ROLL for(int z=begin;z<count;++z){
                    int col=first+z;
                    float64 dot=F(a,col,r)*.044194173824f;
                    float64 mx=v_f32_sel_grt_f32_b(hi,dot,hi,dot);
                    float64 factor=exp64(v_f32_sel_grt_f32_b(hi,dot,dot-hi,hi-dot));
                    float64 old=v_f32_sel_grt_f32_b(hi,dot,(float64)1,factor);
                    float64 weight=v_f32_sel_grt_f32_b(hi,dot,factor,(float64)1);
                    #pragma clang loop unroll(full)
                    for(int v=0;v<4;++v){
                        float128 key=LD(b,128*v,chat*extra+col);
                        num[2*v]=num[2*v]*old+key.v1*weight;
                        num[2*v+1]=num[2*v+1]*old+key.v2*weight;
                    }
                    den=den*old+weight;hi=mx;
                }
            }
            float64 gain=inv64(den);
            LOOP(v,8) v_f32_st_tnsr((int5){512*q+64*v,row},f,num[v]*gain);
        }
        if(phase==10) hc_post(a,b,c,d,e,f,r,1);
        if(phase==44){
            // Positions for 16 query heads and the KV row. A query head keeps the scale its up projection gave it: the
            // published attention normalizes the low rank query and the KV, never the heads.
            int row=0,q=r;
            while(q>=17){q-=17;++row;}
            if(q<16){LOOP(u,64) scratch[448+u]=B(a,q*512+448+u,row);}
            else{
                float sum=0;
                LOOP(u,512){
                    float v=B(b,u,row);
                    if(u>=448) scratch[u]=v;
                    sum+=v*v;
                }
                float gain=rsq(sum*.001953125f+1.e-20f);
                ROLL for(int u=0;u<448;u+=128){
                    float128 v=LD(b,u,row),weight=LD(d,u,0);
                    v.v1=v.v1*gain*weight.v1;v.v2=v.v2*gain*weight.v2;
                    if(u==384) v_bf16_st_tnsr_partial((int5){u,row},b,PACK(v),63,0);
                    else v_bf16_st_tnsr((int5){u,row},b,PACK(v));
                }
                ROLL for(int u=448;u<512;++u) scratch[u]=RN(scratch[u]*gain*B(d,u,0));
            }
            rotate(I(c,row&7,row>>3),0,0);
            ROLL for(int u=448;u<512;++u){
                if(q<16) PB(a,q*512+u,row,scratch[u]);else PB(b,u,row,scratch[u]);
            }
        }
#endif
#if PART(2)
        if(phase==40){
            int col=(r&1)<<6,row=r>>1;
            float64 v=v_f32_ld_tnsr_b((int5){col,row},a);
            v_f32_st_tnsr((int5){col,row},a,router_score64(v));
        }
        if(phase==17){
            float best[3]={EMPTY,EMPTY,EMPTY};int who[3]={-1,-1,-1};
            LOOP(z,128){
                float key=F(a,z,r)+F(b,z,0);
                if(!valid(key)) continue;
                int idx=2;
                if(key<=best[idx]) continue;
                while(idx>0&&key>best[idx-1]){best[idx]=best[idx-1];who[idx]=who[idx-1];--idx;}
                best[idx]=key;who[idx]=z;
            }
            float sum=1.e-20f;
            LOOP(z,3) if(who[z]>=0) sum+=F(a,who[z],r);
            float gain=1.5f*inv(sum);
            LOOP(z,3){
                PI(c,2*z,r,who[z]);
                PI(c,2*z+1,r,(int)raw32(who[z]<0?0.0f:gain*F(a,who[z],r)));
            }
        }
        if(phase==20) hc_post(a,b,c,d,d,d,r,0);
#endif
#if PART(3)
        if(phase==39){
            int span=vocab>>2,first=rank*span,used=0;
            ROLL for(int z=r;z<8192;z+=24){
                int id=I(a,2*z,0);
                if(id>=first && id<first+span && !I(a,2*z+1,0)){
                    PI(b,used,r,id);++used;
                }
            }
            PI(b,342,r,used);
        }
        if(phase==13||phase==22||phase==26){
            int prefix=phase==13,tail=phase==26,span=vocab>>2,first=rank*span;
            int count=tail?1024:span;
            VA save=table_base(),head=addr(a,1);
            // Stripe candidate indices across 24 workers. Offset each row
            // so small vocabulary fixtures also distribute across engines.
            int lane=r;
            LOOP(row,extra){
                int source=row;
                if(prefix){int z=row;while(z>=7){z-=7;++source;}}
                int stop=prefix?I(c,342,lane):count;
                ROLL for(int z=prefix?0:lane;z<stop;z+=prefix?1:24){
                    int id=prefix?I(c,z,lane):tail?I(c,2*z,row*8+slot):first+z;
                    if(id<first||id>=first+span){
                        PF(d,z,row,EMPTY);continue;
                    }
                    point(plus_bytes(head,(U)(id-first)*10240u),H/2);
                    float64 sum=0;
                    ROLL for(int u=0;u<H;u+=128){
                        float128 x=LD(b,u,source);
                        int col=(u>>1)+(int)(get_tensor_base_addr_low(0)&1u);
                        bfloat128 wt=(bfloat128)v_i32_ld_tnsr_b((int5){col},a);
                        float128 y=convert_bfloat128_to_float128(wt,SW_LINEAR);
                        sum=ordered(sum,x.v1*y.v1);
                        sum=ordered(sum,x.v2*y.v2);
                    }
                    int dest=prefix?342*lane+z:z;
                    v_f32_st_tnsr_partial((int5){dest,row},d,sum,0,0);
                }
                lane+=5;if(lane>=24) lane-=24;
            }
            point(save,256);
        }
        if(phase==45||phase==46){
            // Matrix engine logits. The prefix rows of a chat are its first seven slots, the head rows all eight.
            int want=extra&0xffff,prefix=extra>>16,source=r,span=vocab>>2;
            if(prefix){int z=r;while(z>=7){z-=7;++source;}}
            if(phase==45) head_scan(a,b,c,prefix,source,r,want,span);
            else head_pick(a,b,c,source,r,want,span,rank*span);
        }
        if(phase==37){
            int prefix=extra==13,tail=extra==26;
            int span=vocab>>2,cap=prefix?16:tail?1:1024;
            int count=tail?1024:span;
            LOOP(z,cap){ids[z]=-1;scores[z]=EMPTY;}
            // Scores are a pure function of ID and source row. The ordering
            // (descending score, ascending ID) makes the stripe merge stable.
            LOOP(stripe,(prefix?24:1)){
              int used=prefix?I(b,342,stripe):count;
              LOOP(z,used){
                float val=F(a,342*stripe+z,r);
                if(!valid(val)) continue;
                int id=prefix?I(b,z,stripe):tail?I(b,2*z,r*8+slot):rank*span+z;
                if(prefix){int seen=0;LOOP(v,16) if(ids[v]==id) seen=1;if(seen) continue;}
                insert_score(id,val,cap);
              }
            }
            LOOP(z,cap){PI(c,2*z,r,ids[z]);PI(c,2*z+1,r,(int)raw32(scores[z]));}
        }
        if(phase==14){
            if(s==0){
                if(!rank) copy_b(c,chat,e,r,H);
                else {ROLL for(int u=0;u<H;u+=128) v_bf16_st_tnsr((int5){u,r},e,(bfloat128)0);}
                continue;
            }
            int row=chat*7+s-1,span=vocab>>2;
            float beta=.5f+11.5f*sig(F(d,hop,0)),mx=EMPTY;
            LOOP(z,16){
                ids[z]=I(b,z*2,row);scores[z]=real32((U)I(b,z*2+1,row));
                if(ids[z]<0||ids[z]>=vocab||!valid(scores[z])) ids[z]=-1;
                else if(scores[z]>mx) mx=scores[z];
            }
            float sum=0;
            LOOP(z,16){scores[z]=ids[z]<0?0:ex((scores[z]-mx)*beta);sum+=scores[z];}
            float div=sum>0?inv(sum):0;
            VA save=table_base(),embed=addr(a,0);
            LOOP(z,16) scores[z]=RN(scores[z]*div);
            // Accumulate a tile in FP32. Round once on publication.
            ROLL for(int base=0;base<H;base+=128){
                float128 tile;tile.v1=0;tile.v2=0;
                LOOP(z,16){
                    int id=ids[z];
                    if(id<rank*span||id>=(rank+1)*span) continue;
                    point(plus_bytes(embed,id*10240u+base*2u),64);
                    int col=(int)(get_tensor_base_addr_low(0)&1u);
                    bfloat128 raw=(bfloat128)v_i32_ld_tnsr_b((int5){col},a);
                    float128 x=convert_bfloat128_to_float128(raw,SW_LINEAR);
                    tile.v1+=scores[z]*x.v1;tile.v2+=scores[z]*x.v2;
                }
                v_bf16_st_tnsr((int5){base,r},e,PACK(tile));
            }
            point(save,256);
        }
#endif
    }
}
#endif
