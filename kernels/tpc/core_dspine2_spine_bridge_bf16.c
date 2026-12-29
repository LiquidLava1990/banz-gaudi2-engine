#include "core_dspine2_math.h"

static inline float ds_slope(int h) {
    if (h<2) return 0.0f;
    if (h==2) return 0.25f;
    if (h==3) return 0.5f;
    if (h==4) return 1.0f;
    if (h==5) return 1.5f;
    return h==6 ? 2.5f : 4.0f;
}
static DS_LOCAL float64 ds_scores[8];

void main(tensor a,tensor b,tensor c,tensor d,tensor e,tensor out,DS_ARGS) {
    if (magic!=DS_SPINE_TAG || rows<=0 || rows>0x0fffffff || (rows&7)) return;
    if (mode==2 || mode==3) {
        if (arg<0 || arg>1) return;
        if (mode==2) {
            int chats=rows>>3;
            DS_WORK(n,chats) {
                float64 ms=ds_ordered_ms(a,a,8*n,DS_H,8);
                float64 gains=DS_F(c,arg,0)*ds_root(v_f32_max_b(ms,1.0e-6f));
                int step=64*ds_parts(n,chats);
                DS_ROLL
                for (int s=0;s<8;++s) {
                    int r=n*8+s;
                    float64 gain=ds_gain(gains,s);
                    for (int j=64*ds_part(box,chats);j<DS_H;j+=step) {
                        if (!s) DS_PUT(out,j,r,DS_READ(a,j,r));
                        else {
                            float64 delta=DS_RND(gain*DS_VEC(b,j,r));
                            DS_WRITE(out,j,r,DS_VEC(a,j,r)+delta);
                        }
                    }
                }
            }
        } else {
            DS_WORK(r,rows) {
                float64 gain=ds_rsqrtv(ds_msv(a,r,DS_H)+1.0e-6f);
                DS_TILES(j,DS_H) {
                    float64 y=DS_VEC(a,j,r)*gain*DS_VEC(b,j,0);
                    DS_WRITE(out,j,r,y);
                }
            }
        }
        return;
    }
    if (mode<0 || mode>1 || arg<0 || arg>4) return;
    int heads=arg==4 ? DS_HEADS : 2;
    DS_BOX(box) for (int p=box;p<rows*heads;p+=DS_BOXES) {
        int r=arg==4 ? p>>3 : p>>1;
        int h=p&(heads-1), base=h*DS_D;
        int gh=arg==4 ? h : 2*arg+h;
        int s=r&7, first=r-s;
        float64 q=DS_VEC(a,base,r);
        float64 hi=DS_SPLAT(-3.402823466e38f);
        DS_ROLL
        for (int t=0;t<=s;++t) {
            float64 dot=ds_sum(q*DS_VEC(b,base,first+t));
            float64 z=ds_clean(dot)*0.125f-ds_slope(gh)*(float)(s-t);
            ds_scores[t]=z;
            hi=v_f32_max_b(hi,z);
        }
        float64 sum=DS_SPLAT(0.0f), msg=DS_SPLAT(0.0f);
        DS_ROLL
        for (int t=0;t<=s;++t) {
            float64 w=ds_exp(ds_scores[t]-hi);
            sum+=w;
            msg+=w*DS_VEC(c,base,first+t);
        }
        msg*=ds_inv(sum);
        if (mode==1) msg+=ds_sig(DS_VF(e,gh*DS_D,0))*ds_clean(DS_VF(d,base,r));
        DS_PUTF(out,base,r,msg);
    }
}
