// CompactMoE fused mid control build for the card proof: the mode 6 launch ABI and output bytes of
// banz_moe_mme_ops_bf16.c, built with BANZ_MOE_MID_AHEAD 2 (kernels/common/banz_moe_mid_ahead.h): the ahead
// body's half math and Q32 pass, each trip loading its own halves. Only mode 6 is compiled. The host picks this
// ELF for the fused mid under BANZ_DSV41_CM_MID_AHEAD=2 (default off).
#define BANZ_MOE_MID_AHEAD 2
#include "banz_moe_mme_ops_bf16.c"
