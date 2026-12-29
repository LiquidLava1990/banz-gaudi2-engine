// CompactMoE fused mid with its loads issued ahead: the mode 6 launch ABI and output bytes of
// banz_moe_mme_ops_bf16.c, built with BANZ_MOE_MID_AHEAD (kernels/common/banz_moe_mid_ahead.h). Only mode 6 is
// compiled. The host picks this ELF for the fused mid under BANZ_DSV41_CM_MID_AHEAD=1 (default off).
#define BANZ_MOE_MID_AHEAD 1
#include "banz_moe_mme_ops_bf16.c"
