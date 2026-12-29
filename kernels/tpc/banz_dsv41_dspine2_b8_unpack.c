// SPDX-License-Identifier: Apache-2.0
#define GROUP 4
#include "banz_dsv41_dspine2_b8_common.h"

// E2M1 pairs are adjacent in K. Decode both nibbles without a special
// function or table. A power-of-two scale preserves the significand.
static inline float64 e2m1(uint64 x){
    uint64 a=x&7u;
    uint64 val=v_u32_sel_less_u32_b(a,2u,
        v_u32_sel_eq_u32_b(a,0u,(uint64)0,(uint64)0x3f000000u),
        (a<<22)+0x3f000000u);
    return as_float64(val|((x&8u)<<28));
}
static inline float64 e4m3(uint64 x){
    uint64 a=x&127u;
    float64 small=v_convert_i32_to_f32_b(as_int64(a))*0.001953125f;
    uint64 val=v_u32_sel_less_u32_b(a,8u,as_uint64(small),(a<<20)+0x3c000000u);
    val=v_u32_sel_eq_u32_b(a,127u,(uint64)0x7fc00000u,val|((x&128u)<<24));
    return as_float64(val);
}
// The four consecutive scale bytes cover groups of 16 packed pairs.
// Keep the W43 exponent convention: 0 -> 2^-127 and 255 -> +inf.
// Even 0 * inf produces a quiet NaN with no low payload bits here.
// No finite product needs a rounding bias or a scalar exceptional path.
static inline bfloat128 mx_block(uint64 packed,uint64 scales,uint64 shift){
    uint64 e=(scales>>shift)&255u;
    float64 scale=as_float64(v_u32_sel_eq_u32_b(e,0u,(uint64)0x00400000u,e<<23));
    uint64 l=as_uint64(e2m1(packed)*scale);
    uint64 h=as_uint64(e2m1(packed>>4)*scale);
    return (bfloat128)((l>>16)|(h&0xffff0000u));
}
// Replicate the next eight words into every 8-lane shuffle group.
// These are bit moves only, including when the scale bytes encode FP NaNs.
#define MX_SWAP (SW_GROUP0_EN|SW_GROUP1_EN|SW_DUAL_GROUP0_EN|SW_DUAL_GROUP1_EN|SW_DUAL_GROUP2_EN|SW_DUAL_GROUP3_EN)
static inline float64 mx_scales(float64 row,int second,uint64 lane){
    float64 both=v_f32_mov_dual_group_all_b(row,0xffffffffu,0,0,0,0,MkWrA(3,3,3,3),row);
    float64 swap=v_f32_mov_group_b(both,0xffffffffu,MX_SWAP,both);
    return v_f32_sel_less_u32_b((lane&8u)^(U)second,8u,both,swap);
}
#define MX_STORE(i,bytes) v_bf16_st_tnsr((int5){x+128*(i),out},dst, \
    mx_block(bytes,as_uint64(v_f32_shuffle_b(words,(uchar256)(128+(i)),0,words)),shift))
static inline void mx_row(tensor w,tensor dst,int y,int out,int width,float64 row,uint64 lane){
    uint64 shift=(lane>>4)<<3;
    // Two independent 256-byte loads feed eight contiguous BF16 stores.
    // The next iteration consumes the other half of the same dual group.
    ROLL for(int x=0;x+1024<=width;x+=1024){
        int64 a=v_i32_ld_tnsr_b((int5){x>>3,y},w);
        int64 b=v_i32_ld_tnsr_b((int5){(x>>3)+64,y},w);
        float64 words=mx_scales(row,(x>>7)&8,lane);
        uint256 lo=convert_uchar256_to_uint256((uchar256)a,SW_LINEAR);
        uint256 hi=convert_uchar256_to_uint256((uchar256)b,SW_LINEAR);
        MX_STORE(0,lo.v1); MX_STORE(1,lo.v2); MX_STORE(2,lo.v3); MX_STORE(3,lo.v4);
        MX_STORE(4,hi.v1); MX_STORE(5,hi.v2); MX_STORE(6,hi.v3); MX_STORE(7,hi.v4);
        if(x&1024) row=v_f32_mov_dual_group_all_b(row,0xffffffffu,1,2,3,0,MkWrA(3,3,3,3),row);
    }
    if(width==2304){
        int x=2048;
        float64 words=mx_scales(row,0,lane);
        int64 tail=v_i32_ld_tnsr_partial_b((int5){256,y},w,31,0);
        uint256 data=convert_uchar256_to_uint256((uchar256)tail,SW_LINEAR);
        MX_STORE(0,data.v1); MX_STORE(1,data.v2);
    }
}
#undef MX_STORE
#undef MX_SWAP
static inline void mx_rows(tensor w,tensor sc,tensor dst,int first,int end,int offset,int width,uint64 lane){
    // Both worker ranges and the gate/up boundary are even. Prefetch both
    // scale rows before either decode. Share the large decode loop in text.
    ROLL for(int y=first;y<end;y+=2){
        float64 a=as_float64(as_uint64(v_i32_ld_tnsr_partial_b((int5){0,y},sc,(width>>7)-1,0)));
        float64 b=as_float64(as_uint64(v_i32_ld_tnsr_partial_b((int5){0,y+1},sc,(width>>7)-1,0)));
        LOOP(i,2) mx_row(w,dst,y+i,y+i+offset,width,i?b:a,lane);
    }
}
static inline float64 power64(uint64 e){
    return as_float64(v_u32_sel_eq_u32_b(e,0u,(uint64)0x00400000u,e<<23));
}
static inline void fp8_row(tensor w,tensor sc,tensor dst,int y,int outrow,int width,uint64 lane){
    ROLL for(int x=0;x<width;x+=128){
        U scales=(U)I(sc,x>>7,y>>5);
        uint64 pair=v_u32_sel_less_u32_b(lane,32u,(uint64)scales,(uint64)(scales>>8));
        int64 raw=v_i32_ld_tnsr_partial_b((int5){x>>2,y},w,31,0);
        uint256 data=convert_uchar256_to_uint256((uchar256)raw,SW_LINEAR);
        float128 out;
        out.v1=e4m3(data.v1)*power64(pair&255u);
        out.v2=e4m3(data.v2)*power64((pair>>16)&255u);
        v_bf16_st_tnsr((int5){x,outrow},dst,PACK(out));
    }
}
void main(tensor w,tensor sc,tensor dst,tensor routes,tensor up,tensor up_sc,SRFS){
    if(magic!=M || (phase!=27 && phase!=28 && phase!=42)) return;
    int width=extra&65535,rows=extra>>16;
    int split=rows==1792?1280:576;
    if(phase==42 && (width!=5120 || (rows!=1792 && rows!=1152))) return;
    if(phase==28){
        if(slot<0||slot>=128||(slot&3)!=rank||chats<1||chats>16) return;
        if(!((width==5120 && rows==4608)||(width==2304 && rows==5120))) return;
        int active=0;
        ROLL for(int r=0;r<chats*8 && !active;++r){
            int a=I(routes,0,r),b=I(routes,2,r),c=I(routes,4,r);
            active=(a==slot)|(b==slot)|(c==slot);
        }
        if(!active) return;
    }
    uint64 lane=read_lane_id_4b_b();
    ROLL for(int worker=BEGIN,last=BEGIN+COUNT;worker<last;worker++){
        if(phase==28){
            // 24 contiguous ranges. Gate and up each occupy 12 workers.
            // Down has sixteen 214-row ranges and eight 212-row ranges.
            if(width==5120 && worker>=12){
                int start=(worker-12)*192;
                mx_rows(up,up_sc,dst,start,start+192,2304,width,lane);
            }else{
                int start=worker*192,count=192;
                if(width==2304){
                    start=worker*212+(worker<16?worker*2:32);
                    count=worker<16?214:212;
                }
                mx_rows(w,sc,dst,start,start+count,0,width,lane);
            }
            continue;
        }
        ROLL for(int y=worker;y<rows;y+=24){
            if(width==576){
                // 18 scale bytes per row. The last block is only 64 values.
                ROLL for(int x=0;x<width;x+=64){
                    int tile=x>>5;
                    float lo=scale_at(sc,tile,y>>5,width),hi=scale_at(sc,tile+1,y>>5,width);
                    float64 scale=v_f32_sel_less_u32_b(lane,32u,(float64)lo,(float64)hi);
                    int64 raw=v_i32_ld_tnsr_partial_b((int5){x>>2,y},w,15,0);
                    uint64 bytes=convert_uchar256_to_uint256((uchar256)raw,SW_LINEAR).v1;
                    float128 out;
                    out.v1=e4m3(bytes)*scale;out.v2=0;
                    v_bf16_st_tnsr_partial((int5){x,y},dst,PACK(out),63,0);
                }
            }else{
                if(phase==42 && y>=split) fp8_row(routes,up,dst,y-split,y,width,lane);
                else fp8_row(w,sc,dst,y,y,width,lane);
            }
        }
    }
}
