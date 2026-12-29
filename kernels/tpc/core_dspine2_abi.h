#ifndef CORE_DSPINE2_ABI_H
#define CORE_DSPINE2_ABI_H

#define DS_H 5120
#define DS_B 8
#define DS_AUX 1024
#define DS_CTX 512
#define DS_KV 512
#define DS_INDEX 512
#define DS_TOP 768
#define DS_HEADS 8
#define DS_D 64
#define DS_EPS 1.0e-20f
#define DS_AUX_TAG 0x41555831
#define DS_UNION_TAG 0x554e4931
#define DS_SWA_TAG 0x53574131
#define DS_SPINE_TAG 0x51535031
#define DS_TAIL_TAG 0x54414931

// The four words are passed by value as consecutive scalar registers.
// rows is the logical output height, not the number of index-space boxes.
typedef struct __attribute__((packed)) {
    int magic, mode, rows, arg;
} DsParams;
typedef struct __attribute__((packed)) {
    unsigned int width, height, element_bytes;
} DsShape;
#ifdef __cplusplus
static_assert(sizeof(DsParams)==16 && sizeof(DsShape)==12);
#else
_Static_assert(sizeof(DsParams)==16, "SRF layout");
_Static_assert(sizeof(DsShape)==12, "tensor geometry");
#endif
#endif
