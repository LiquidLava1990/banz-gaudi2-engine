#ifndef CORE_DSPINE2_MATH_H
#define CORE_DSPINE2_MATH_H
#include "core_dspine2_abi.h"

#define DS_ARGS int magic, int mode, int rows, int arg
#define DS_BOXES 24
#define DS_BOX(i) for (int i=DS_BEGIN, end=DS_BEGIN+DS_COUNT; i<end && i<DS_BOXES; ++i)
// Small batches split a row into disjoint interleaved tiles. For taller
// tensors each box walks whole rows. No division or inter-box scratch.
#define DS_WORK(r,n) DS_BOX(box) \
    for (int r=ds_row(box,n);r<(n);r+=DS_BOXES)
static inline int ds_row(int box,int n) {
    while (box>=n) box-=n;
    return box;
}
static inline int ds_part(int box,int n) {
    int p=0;
    while (box>=n) { box-=n; ++p; }
    return p;
}
static inline int ds_parts(int row,int n) {
    int count=1;
    while (row<DS_BOXES-n) { row+=n; ++count; }
    return count;
}
#define DS_TILES(j,width) for (int j=64*ds_part(box,rows), step=64*ds_parts(r,rows); j<(width); j+=step)

#ifndef DS_HOST
#define DS_LOCAL __local__
#define DS_COORD(x,y) ((int5){(x),(y),0,0,0})
#define DS_ADDR(t,x,y) gen_addr(DS_COORD(x,y),t)
#define DS_BEGIN (get_index_space_offset()[0])
#define DS_COUNT (get_index_space_size()[0])
#define DS_LOAD(t,x,y) s_convert_bf16_to_f32(s_bf16_ld_g(DS_ADDR(t,x,y)))
#define DS_FLOAT(t,x,y) s_f32_ld_g(DS_ADDR(t,x,y))
#define DS_INT(t,x,y) s_i32_ld_g(DS_ADDR(t,x,y))
#define DS_STI(t,x,y,v) s_i32_st_g((__global__ int*)DS_ADDR(t,x,y),v)
#define DS_SPLAT(x) ((float64)(x))
#define DS_IV(x) ((int64)(x))
#define DS_BITS(x) ((int64)(x))
#define DS_ASF(x) ((float64)(x))
#define DS_LANES ((int64)read_lane_id_4b_b())
#define DS_READ(t,x,y) v_bf16_ld_tnsr_partial_b(DS_COORD(x,y),t,63,0)
#define DS_EXPAND(x) convert_bfloat128_to_float128(x,SW_LINEAR).v1
#define DS_PACK(x) convert_float128_to_bfloat128(((float128){x,0}),SW_LINEAR | SW_RHNE)
#define DS_PUT(t,x,y,v) v_bf16_st_tnsr_partial(DS_COORD(x,y),t,v,63,0)
#define DS_VF(t,x,y) v_f32_ld_tnsr_b(DS_COORD(x,y),t)
#define DS_PUTF(t,x,y,v) v_f32_st_tnsr(DS_COORD(x,y),t,v)
#define DS_VI(t,x,y) v_i32_ld_tnsr_b(DS_COORD(x,y),t)
#define DS_PUTI(t,x,y,v) v_i32_st_tnsr(DS_COORD(x,y),t,v)
#define DS_UNROLL8 _Pragma("clang loop unroll_count(8)")
#define DS_ROLL _Pragma("clang loop unroll(disable)")
#define DS_SWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
static inline float64 ds_shuffle(float64 x,int64 index) {
    uint64 lane=(uint64)index;
    uchar256 mask=(uchar256)((0x80u | ((lane&8u)<<2u) | (lane&7u))*0x01010101u);
    return v_f32_shuffle_b(x,mask,0,0);
}
static inline float64 ds_sum(float64 x) {
    x+=v_f32_mov_dual_group_all_b(x,0xffffffffu,1,0,3,2,MkWrA(3,3,3,3),0);
    x+=v_f32_mov_dual_group_all_b(x,0xffffffffu,2,3,0,1,MkWrA(3,3,3,3),0);
    x+=v_f32_mov_group_b(x,0xffffffffu,DS_SWAP,0);
    x+=ds_shuffle(x,DS_LANES^4);
    x+=ds_shuffle(x,DS_LANES^2);
    return x+ds_shuffle(x,DS_LANES^1);
}
#endif

#define DS_F(t,x,y) ds_finite(DS_FLOAT(t,x,y))
#define DS_BF(t,x,y) ds_finite(DS_LOAD(t,x,y))
#define DS_VEC(t,x,y) ds_clean(DS_EXPAND(DS_READ(t,x,y)))
#define DS_WRITE(t,x,y,v) DS_PUT(t,x,y,DS_PACK(v))
#define DS_RND(x) DS_EXPAND(DS_PACK(x))

typedef union { float f; unsigned int u; } DsBits;
static inline float ds_finite(float x) {
    DsBits t;
    t.f=x;
    return (t.u & 0x7f800000u)==0x7f800000u ? 0.0f : x;
}

static inline float64 ds_clean(float64 x) {
    return v_f32_sel_geq_u32_b((uint64)DS_BITS(x)&0x7fffffffu,0x7f800000u,0.0f,x);
}
static inline float64 ds_inv(float64 x) {
    float64 y=DS_ASF(DS_IV(0x7ef127ea)-DS_BITS(x));
    DS_ROLL
    for (int i=0;i<4;++i) y=y+y*(1.0f-x*y);
    return y;
}
static inline float64 ds_rsqrtv(float64 x) {
    float64 y=DS_ASF(DS_IV(0x5f3759df)-(DS_BITS(x)>>1));
    DS_ROLL
    for (int i=0;i<4;++i) y=y*(1.5f-((0.5f*x)*y)*y);
    return ds_clean(y);
}
static inline float64 ds_exp(float64 x) {
    float64 a=v_f32_max_b(x,-87.0f);
    int64 n=v_convert_f32_to_i32_b(a*1.44269504089f,SW_RHNE);
    float64 nf=v_convert_i32_to_f32_b(n,SW_RHNE);
    float64 r=(a-nf*0.693145751953125f)-nf*0.00000142860676533f;
    float64 p=1.0f+r*(0.5f+r*(0.16666666667f+r*(0.04166666667f+
              r*(0.008333333333f+r*(0.001388888889f+r*0.0001984126984f)))));
    float64 z=DS_ASF((n+127)<<23)*(1.0f+r*p);
    return v_f32_sel_grt_f32_b(x,-87.0f,z,0.0f);
}
static inline float64 ds_sig(float64 x) {
    x=ds_clean(x);
    float64 e=ds_exp(v_f32_sel_grt_f32_b(x,0.0f,-x,x));
    return v_f32_sel_less_f32_b(x,0.0f,e,1.0f)*ds_inv(1.0f+e);
}
static inline float64 ds_msv(tensor a,int r,int width) {
    float64 sum=DS_SPLAT(0.0f);
    #ifndef DS_HOST
    #pragma clang loop unroll_count(4)
    #endif
    for (int j=0;j<width;j+=64) {
        float64 x=DS_VEC(a,j,r);
        sum=v_f32_mac_b(x,x,sum,0);
    }
    return ds_sum(sum)*(width==DS_H ? 0.0001953125f : 0.001953125f);
}

// The intermediate BF16 boundary in residual paths amplifies a one-bit
// difference in the norm. Feed the squares in logical order, eight per load.
// Pack independent rows into 8-lane groups. Broadcast each column
// inside its own group, then replicate the final gain for the output.
#ifndef DS_HOST
#define DS_GROUP_MASK (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
static inline float64 ds_gain(float64 x,int s) {
    if (s>=6) x=v_f32_mov_dual_group_all_b(x,0xffffffffu,3,3,3,3,MkWrA(3,3,3,3),0);
    else if (s>=4) x=v_f32_mov_dual_group_all_b(x,0xffffffffu,2,2,2,2,MkWrA(3,3,3,3),0);
    else if (s>=2) x=v_f32_mov_dual_group_all_b(x,0xffffffffu,1,1,1,1,MkWrA(3,3,3,3),0);
    else x=v_f32_mov_dual_group_all_b(x,0xffffffffu,0,0,0,0,MkWrA(3,3,3,3),0);
    if (s&1) return v_f32_mov_group_b(x,0xffffffffu,SW_GROUP0_EN|DS_GROUP_MASK,x);
    return v_f32_mov_group_b(x,0xffffffffu,SW_GROUP1_EN|DS_GROUP_MASK,x);
}
#define DS_EMPTY 0
#define DS_INSERT(t,j,r,k) raw=v_bf16_ld_tnsr_partial_b(DS_COORD(j,r),t,7,8*(k),0,raw)
#endif
static inline float64 ds_ordered_ms(tensor a,tensor b,int r,int width,int groups) {
    float64 sum=DS_SPLAT(0.0f);
    #ifndef DS_HOST
    #pragma clang loop unroll_count(4)
    #endif
    for (int j=0;j<width;j+=8) {
        bfloat128 raw=DS_EMPTY;
        DS_INSERT(a,j,r,0);
        if (groups==2) { DS_INSERT(b,j,r,1); }
        if (groups==8) {
            DS_INSERT(a,j,r+1,1);
            DS_INSERT(a,j,r+2,2);
            DS_INSERT(a,j,r+3,3);
            DS_INSERT(a,j,r+4,4);
            DS_INSERT(a,j,r+5,5);
            DS_INSERT(a,j,r+6,6);
            DS_INSERT(a,j,r+7,7);
        }
        float64 v=ds_clean(DS_EXPAND(raw));
        float64 sq=v*v;
        sum+=ds_shuffle(sq,(DS_LANES&8)|0);
        sum+=ds_shuffle(sq,(DS_LANES&8)|1);
        sum+=ds_shuffle(sq,(DS_LANES&8)|2);
        sum+=ds_shuffle(sq,(DS_LANES&8)|3);
        sum+=ds_shuffle(sq,(DS_LANES&8)|4);
        sum+=ds_shuffle(sq,(DS_LANES&8)|5);
        sum+=ds_shuffle(sq,(DS_LANES&8)|6);
        sum+=ds_shuffle(sq,(DS_LANES&8)|7);
    }
    if (width==DS_KV) return sum*0.001953125f;
    // Correct the rounded 1/5120 product with its fused residual.
    float64 q=sum*0.0001953125f;
    float64 rem=v_f32_mac_b(-q,DS_SPLAT(5120.0f),sum,0);
    return v_f32_mac_b(rem,DS_SPLAT(0.0001953125f),q,0);
}
static inline float64 ds_root(float64 x) {
    float64 inv=ds_rsqrtv(x);
    float64 y=x*inv;
    float64 rem=v_f32_mac_b(-y,y,x,0);
    return v_f32_mac_b(rem,inv*0.5f,y,0);
}
static inline float64 ds_exact_inv(float64 x) {
    float64 root=ds_root(x), y=ds_inv(root);
    float64 rem=v_f32_mac_b(-root,y,DS_SPLAT(1.0f),0);
    return v_f32_mac_b(rem,y,y,0);
}
#endif
