// Banz F1 Engine: hc_norm with its second pass on the BF16 block grid (kernels/common/banz_hc_norm_grid.h).
//
// Same tensors, SRFs, index space and bytes as the kernel it includes, whose first pass, Sinkhorn prologue and rows
// wider than the cache it compiles. Loaded through BANZ_TPC_VARIANTS in place of the hc_norm kernel.
#define HCN_BLOCK_GRID 1
#include "banz_dsv4_hc_norm_q32_bf16_v2.c"
