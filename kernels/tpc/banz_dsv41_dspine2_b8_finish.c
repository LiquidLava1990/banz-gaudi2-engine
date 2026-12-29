// SPDX-License-Identifier: Apache-2.0
#define GROUP 5
#include "banz_dsv41_dspine2_b8_common.h"

static inline float64 sigmoid64(float64 x){
    float64 a=v_f32_sel_grt_f32_b(x,0.0f,-x,x);
    float64 u=exp64(a);
    return v_f32_sel_less_f32_b(x,0.0f,u,(float64)1.0f)*inv64(1.0f+u);
}
void main(tensor a,tensor b,tensor c,tensor d,SRFS){
    if(magic!=M || rank<0 || rank>3 || chats<1 || chats>16) return;
    ROLL for(int box=BEGIN,end=BEGIN+COUNT;box<end;++box){
        if(phase==32){
            // QA and KV share the 1792-wide MME result. Split KV while
            // normalizing QA so QB can use the original pitch directly.
            LOOP(v,4){
                bfloat128 tile=v_bf16_ld_tnsr_b((int5){1280+128*v,box},a);
                v_bf16_st_tnsr((int5){128*v,box},c,tile);
            }
            float64 sum=0;
            ROLL for(int u=0;u<1280;u+=128){
                float128 v=LD(a,u,box);
                sum=ordered(sum,v.v1*v.v1);
                sum=ordered(sum,v.v2*v.v2);
            }
            float64 gain=rsq64(splat_first(sum)*.00078125f+1.e-20f);
            ROLL for(int u=0;u<1280;u+=128){
                float128 v=LD(a,u,box),w=LD(b,u,0);
                v.v1=v.v1*gain*w.v1;v.v2=v.v2*gain*w.v2;
                v_bf16_st_tnsr((int5){u,box},a,PACK(v));
            }
        }
        if(phase==33||phase==34){
            int row=0,q=box,span=phase==33?17:16;
            while(q>=span){q-=span;++row;}
            int kv=q==16;
            if(phase==33){
                float sum=0;
                LOOP(u,512){
                    float v=kv?B(b,u,row):B(a,q*512+u,row);
                    if(u>=448) scratch[u]=v;
                    sum+=v*v;
                }
                float gain=rsq(sum*.001953125f+1.e-20f);
                // Only the rotated tail needs scalar staging. Keep the
                // RMS sequence and rounding before RoPE in oracle order.
                ROLL for(int u=0;u<448;u+=128){
                    int x=kv?u:q*512+u;
                    float128 v;
                    if(kv) v=LD(b,x,row); else v=LD(a,x,row);
                    v.v1*=gain;v.v2*=gain;
                    if(kv){
                        float128 weight=LD(d,u,0);
                        v.v1*=weight.v1;v.v2*=weight.v2;
                    }
                    if(u==384){
                        if(kv) v_bf16_st_tnsr_partial((int5){x,row},b,PACK(v),63,0);
                        else v_bf16_st_tnsr_partial((int5){x,row},a,PACK(v),63,0);
                    }else{
                        if(kv) v_bf16_st_tnsr((int5){x,row},b,PACK(v));
                        else v_bf16_st_tnsr((int5){x,row},a,PACK(v));
                    }
                }
                ROLL for(int u=448;u<512;++u) scratch[u]=RN(scratch[u]*gain*(kv?B(d,u,0):1.0f));
                rotate(I(c,row&7,row>>3),0,0);
                ROLL for(int u=448;u<512;++u){
                    if(kv) PB(b,u,row,scratch[u]);else PB(a,q*512+u,row,scratch[u]);
                }
            }else{
                // Only the final 32 complex pairs participate in inverse RoPE.
                ROLL for(int u=0;u<448;u+=128){
                    int x=q*512+u;
                    float128 v;
                    v.v1=v_f32_ld_tnsr_b((int5){x,row},a);
                    if(u==384){
                        v.v2=0;
                        v_bf16_st_tnsr_partial((int5){x,row},c,PACK(v),63,0);
                    }else{
                        v.v2=v_f32_ld_tnsr_b((int5){x+64,row},a);
                        v_bf16_st_tnsr((int5){x,row},c,PACK(v));
                    }
                }
                LOOP(u,64) scratch[448+u]=F(a,q*512+448+u,row);
                rotate(I(b,row&7,row>>3),1,0);
                LOOP(u,64) PB(c,q*512+448+u,row,scratch[448+u]);
            }
        }
        if(phase==35){
            if(extra!=576 && extra!=2304) return;
            int row=0,x=box<<6;
            while(x>=extra){x-=extra;++row;}
            if(extra==2304){
                int active=0;
                LOOP(z,3) if(I(c,2*z,row)==slot) active=1;
                if(!active) continue;
            }
            bfloat128 g=v_bf16_ld_tnsr_partial_b((int5){x,row},a,63,0);
            int up_col=x+extra;
            bfloat128 u=v_bf16_ld_tnsr_partial_b((int5){up_col,row},b,63,0);
            float64 gate=v_f32_min_b(convert_bfloat128_to_float128(g,SW_LINEAR).v1,10.0f);
            float64 up=v_f32_max_b(v_f32_min_b(convert_bfloat128_to_float128(u,SW_LINEAR).v1,10.0f),-10.0f);
            float128 out;
            out.v1=gate*sigmoid64(gate)*up;out.v2=0;
            v_bf16_st_tnsr_partial((int5){x,row},a,PACK(out),63,0);
        }
        if(phase==36){
            if(extra<0||extra>=128||(extra&3)!=rank) return;
            int row=0,x=box;
            while(x>=40){x-=40;++row;}
            x<<=7;
            float gain=0;
            LOOP(z,3) if(I(b,2*z,row)==extra) gain=real32((U)I(b,2*z+1,row));
            if(gain==0) continue;
            float128 part=LD(c,x,row);
            part.v1+=gain*v_f32_ld_tnsr_b((int5){x,row},a);
            part.v2+=gain*v_f32_ld_tnsr_b((int5){x+64,row},a);
            v_bf16_st_tnsr((int5){x,row},c,PACK(part));
        }
    }
}
