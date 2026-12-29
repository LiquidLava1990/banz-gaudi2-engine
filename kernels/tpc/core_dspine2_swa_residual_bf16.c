#include "core_dspine2_math.h"

void main(tensor x,tensor weight,tensor gate,tensor window,tensor phase,tensor out,DS_ARGS) {
    if (magic!=DS_SWA_TAG || rows<=0 || arg<0 || arg>=3 || mode<0 || mode>1) return;
    int width=mode ? DS_KV : DS_H;
    DS_WORK(r,rows) {
        float64 inv;
        if (mode) inv=ds_gain(ds_exact_inv(ds_ordered_ms(x,x,r,DS_KV,1)+DS_EPS),0);
        else inv=ds_rsqrtv(ds_msv(x,r,DS_H)+DS_EPS);
        DS_TILES(j,width) {
            float64 y=DS_VEC(x,j,r)*inv*DS_VEC(weight,j,0);
            if (mode) {
                y=DS_RND(y)*DS_VEC(gate,j,0);
                if (j==448) {
                    float64 p=ds_clean(DS_VF(phase,0,r));
                    float64 co=ds_shuffle(p,DS_LANES&~1);
                    float64 si=ds_shuffle(p,DS_LANES|1);
                    float64 other=ds_shuffle(y,DS_LANES^1);
                    y=y*co+v_f32_sel_eq_i32_b(DS_LANES&1,0,-other,other)*si;
                }
                y+=DS_VEC(window,j,r);
            }
            DS_WRITE(out,j,r,y);
        }
    }
}
