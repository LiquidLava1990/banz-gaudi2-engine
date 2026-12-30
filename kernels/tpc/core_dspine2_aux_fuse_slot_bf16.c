#include "core_dspine2_math.h"

// The checkpoint has seven adjacent offsets per hidden channel.
static inline float64 ds_slot(tensor c,int slot,int j) {
#ifndef DS_HOST
    bfloat128 packed=0;
    DS_UNROLL8
    for (int i=0;i<64;++i)
        packed=v_bf16_ld_tnsr_partial_b(DS_COORD(slot,j+i),c,0,(char)i,0,packed);
    return ds_clean(DS_EXPAND(packed));
#else
    float64 v=DS_SPLAT(0.0f);
    DS_UNROLL8
    for (int i=0;i<64;++i)
        v=v_f32_sel_eq_i32_b(DS_LANES,i,DS_BF(c,slot,j+i),v);
    return v;
#endif
}
void main(tensor a,tensor b,tensor c,tensor d,tensor e,tensor out,DS_ARGS) {
    if (magic!=DS_AUX_TAG || mode<0 || mode>4 || rows<=0) return;
    if (mode==0 && arg!=DS_AUX && arg!=256) return;
    if (mode==3 && (rows&7)) return;
    if (mode==3) {
        int chats=rows>>3;
        DS_WORK(n,chats) {
            float64 rms=ds_root(ds_ordered_ms(a,b,n,DS_H,2));
            float64 gain=ds_gain(rms,0), fused=ds_gain(rms,1);
            int step=64*ds_parts(n,chats);
            for (int j=64*ds_part(box,chats);j<DS_H;j+=step) {
                DS_WRITE(out,j,n*8,DS_VEC(b,j,n));
                float64 base=DS_VEC(e,j,n);
                DS_ROLL
                for (int s=0;s<7;++s) {
                    float64 z=base+fused*ds_slot(c,s,j);
                    float64 v=DS_RND(z)+gain*DS_VEC(d,j,7*n+s);
                    DS_WRITE(out,j,n*8+s+1,v);
                }
            }
        }
        return;
    }
    DS_WORK(r,rows) {
        float64 gain=DS_SPLAT(1.0f);
        if (mode==4) gain=ds_rsqrtv(ds_msv(a,r,DS_H)+DS_EPS);
        DS_TILES(j,(mode==0 ? arg : DS_H)) {
            float64 x=DS_VEC(a,j,r);
            float64 y=DS_VEC(b,j,mode==4 ? 0 : r);
            if (mode==0) x=x*ds_sig(x)*ds_sig(y+DS_VEC(c,j,0));
            else if (mode==1) x=v_f32_add_b(x,y);
            else if (mode==2) x+=y*DS_VEC(c,j,0); // the trained gate is already linear
            else x=x*gain*y;
            DS_WRITE(out,j,r,x);
        }
    }
}
