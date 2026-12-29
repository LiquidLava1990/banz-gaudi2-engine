#include "core_dspine2_math.h"

void main(tensor a,tensor b,tensor c,tensor d,tensor out,DS_ARGS) {
    if (magic!=DS_TAIL_TAG || rows<=0 || mode<0 || mode>2) return;
    if (mode==0 && arg!=DS_H && arg!=1280) return;
    if (mode!=0 && (arg<0 || arg>=DS_B)) return;
    DS_WORK(r,rows) {
        if (mode==0) {
            DS_TILES(j,arg) {
                float64 g=DS_VEC(a,j,r)+DS_VEC(b,j,r);
                float64 u=DS_VEC(c,j,r)+DS_VEC(d,j,r);
                DS_WRITE(out,j,r,g*ds_sig(g)*u);
            }
        } else if ((mode==2 ? arg : ((r+arg)&7))==0) {
            DS_TILES(j,DS_H) DS_PUT(out,j,r,DS_READ(a,j,r));
        } else {
            float scale=DS_F(c,1,0);
            float64 orig=DS_SPLAT(0.0f), next=DS_SPLAT(0.0f);
            DS_ROLL
            for (int j=0;j<DS_H;j+=64) {
                float64 x=DS_VEC(a,j,r), y=x+scale*DS_VEC(b,j,r);
                orig=v_f32_mac_b(x,x,orig,0);
                next=v_f32_mac_b(y,y,next,0);
            }
            orig=v_f32_max_b(ds_sum(orig)*0.0001953125f,1.0e-8f);
            next=v_f32_max_b(ds_sum(next)*0.0001953125f,1.0e-8f);
            float64 ratio=orig*ds_rsqrtv(orig)*ds_rsqrtv(next);
            DS_TILES(j,DS_H) {
                float64 y=DS_VEC(a,j,r)+scale*DS_VEC(b,j,r);
                DS_WRITE(out,j,r,y*ratio);
            }
        }
    }
}
