#include "core_dspine2_math.h"

static DS_LOCAL int ds_seen[2048];
static inline int ds_insert(int id,int limit) {
    if (id<0 || id>=limit) return 0;
    unsigned int h=((unsigned int)id*2654435761u)>>21;
    while (ds_seen[h]!=-1 && ds_seen[h]!=id) h=(h+1u)&2047u;
    if (ds_seen[h]==id) return 0;
    ds_seen[h]=id;
    return 1;
}
void main(tensor l36,tensor l32,tensor limits,tensor out,DS_ARGS) {
    if (magic!=DS_UNION_TAG || mode!=0 || rows<=0 || arg!=0) return;
    DS_WORK(r,rows) {
        int limit=DS_INT(limits,0,r);
        int part=ds_part(box,rows), stride=ds_parts(r,rows);
        // Compare 64 candidate IDs against each earlier ID in parallel.
        // The lane position preserves the first occurrence within a tile.
        for (int j=64*part;part!=0 && j<DS_INDEX;j+=64*stride) {
            int64 v=DS_VI(l36,j,r);
            v=v_i32_sel_less_i32_b(v,0,-1,v);
            v=v_i32_sel_geq_i32_b(v,limit,-1,v);
            DS_ROLL
            for (int i=0;i<j+63;++i) {
                int id=DS_INT(l36,i,r);
                int64 valid=v_i32_sel_grt_i32_b(DS_LANES+j,i,-1,v);
                v=v_i32_sel_eq_i32_b(v,id,valid,v);
            }
            DS_PUTI(out,j,r,v);
        }
        // A single owner appends stable, compacted IDs. It never reads
        // another box's output. The hash table holds at most 768 IDs.
        if (part!=0) continue;
        DS_UNROLL8
        for (int i=0;i<2048;++i) ds_seen[i]=-1;
        int next_tile=0;
        DS_ROLL
        for (int j=0;j<DS_INDEX;j+=64) {
            int64 ids=DS_VI(l36,j,r);
            // Retain the native vector on the unique fast path. Only
            // invalid or repeated lanes require replacement.
            DS_ROLL
            for (int k=0;k<64;k+=4) {
                int a=DS_INT(l36,j+k,r), b=DS_INT(l36,j+k+1,r);
                int c=DS_INT(l36,j+k+2,r), d=DS_INT(l36,j+k+3,r);
                if (!ds_insert(a,limit)) ids=v_i32_sel_eq_i32_b(DS_LANES,k,-1,ids);
                if (!ds_insert(b,limit)) ids=v_i32_sel_eq_i32_b(DS_LANES,k+1,-1,ids);
                if (!ds_insert(c,limit)) ids=v_i32_sel_eq_i32_b(DS_LANES,k+2,-1,ids);
                if (!ds_insert(d,limit)) ids=v_i32_sel_eq_i32_b(DS_LANES,k+3,-1,ids);
            }
            if (j==next_tile) {
                DS_PUTI(out,j,r,ids);
                next_tile+=64*stride;
            }
        }
        int pos=DS_INDEX;
        DS_ROLL
        for (int i=0;i<DS_INDEX && pos<DS_TOP;i+=4) {
            int a=DS_INT(l32,i,r), b=DS_INT(l32,i+1,r);
            int c=DS_INT(l32,i+2,r), d=DS_INT(l32,i+3,r);
            if (ds_insert(a,limit)) { DS_STI(out,pos,r,a); ++pos; }
            if (pos<DS_TOP && ds_insert(b,limit)) { DS_STI(out,pos,r,b); ++pos; }
            if (pos<DS_TOP && ds_insert(c,limit)) { DS_STI(out,pos,r,c); ++pos; }
            if (pos<DS_TOP && ds_insert(d,limit)) { DS_STI(out,pos,r,d); ++pos; }
        }
        for (int i=pos;i<DS_TOP;++i) DS_STI(out,i,r,-1);
    }
}
