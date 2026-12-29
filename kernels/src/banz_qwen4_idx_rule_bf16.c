// Index keys and queries of the Qwen4 attention index, as the model computes them (Qwen4MoeTextQSAIndexer): a group key is
// the mean of its 4 tokens' raw keys, then the RMS norm, then the rotary of the group's first token; a query is the RMS norm
// per head, then the rotary of its row. Only finished groups get a key: the row whose token completes a group writes it.
// The raw keys of the last tokens stay in a ring, so a group is right when it is completed in a later step, when rejected
// drafts were written in between, and after the ring was restored for a chat that is continued.
//
// Tensors: t0 qk BF16 [640, rows]: 4 query heads and the key head of 128 values, as projected
//          t1 q_ln, t2 k_ln BF16 [128]: norm weights, stored as weight - 1
//          t3 rope FP32 [128, positions]: cos of 64 values, sin of 64 values; each half holds its 32 values twice
//          t4 q_out BF16 [128, 4, rows]        t5 ring BF16 [128, 64, slots]: raw key of position p at p % 64
//          t6 keys BF16 [128, groups, slots]   t7 pos I32 [rows] or [1]   t8 slot I32 [rows] or [1]
// SRFs: rows, first row of this launch, flags, eps. Index space {rows of this launch}.
// Flags: 1 slot ids given, 2 one chat with rows at pos[0], pos[0] + 1 ..., 4 write queries, 8 write keys,
//        16 write the ring. Flags 8 and 16 may share a launch while each chat has at most 60 rows in it: a prompt piece
//        writes its keys first and the ring of its last 64 rows in a second launch.
// Rows with a negative position, a slot outside the tensors or a position past the tables are skipped.

#define IR_DIM   128
#define IR_HEADS 4
#define IR_KEY   512
#define IR_RING  64

#define IR_SLOTS   1
#define IR_ONE     2
#define IR_QUERIES 4
#define IR_KEYS    8
#define IR_SAVE    16

#define IR_SWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

typedef struct { uchar256 x4, x2, x1, even, odd; uint64 lane, stay; } IrLanes;
typedef struct { float128 cos, sin; } IrTurn;

static inline IrLanes ir_lanes(void) {
  IrLanes n;
  n.lane = read_lane_id_4b_b();
  const uint64 in8 = n.lane & 7u, high = (n.lane & 8u) << 2u;
  n.x4 = (uchar256)((0x80u | high | (in8 ^ 4u)) * 0x01010101u);
  n.x2 = (uchar256)((0x80u | high | (in8 ^ 2u)) * 0x01010101u);
  n.x1 = (uchar256)((0x80u | high | (in8 ^ 1u)) * 0x01010101u);
  const uint64 two = (n.lane & 3u) << 1u;
  n.even = (uchar256)((0x80u | high | two) * 0x01010101u);
  n.odd  = (uchar256)((0x81u | high | two) * 0x01010101u);
  n.stay = ((n.lane >> 2u) ^ (n.lane >> 3u)) & 1u;
  return n;
}

static inline float64 ir_sum(float64 x, const IrLanes n) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, IR_SWAP, 0);
  x = x + v_f32_shuffle_b(x, n.x4, 0, 0);
  x = x + v_f32_shuffle_b(x, n.x2, 0, 0);
  return x + v_f32_shuffle_b(x, n.x1, 0, 0);
}

// 1 / sqrt(x) for x > 0, by four Newton steps.
static inline float64 ir_rsqrt(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)x, 1));
  const float64 hx = 0.5f * x;
#pragma clang loop unroll(full)
  for (int k = 0; k < 4; ++k) y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return y;
}

static inline bfloat128 ir_round(float128 x) { return convert_float128_to_bfloat128(x, SW_RHNE); }

static inline float128 ir_weight(tensor ln) {
  float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, ln, 0));
  w.v1 = w.v1 + 1.0f;
  w.v2 = w.v2 + 1.0f;
  return w;
}

static inline float128 ir_norm(float128 x, float128 w, float eps, const IrLanes n) {
  const float64 mean = ir_sum(v_f32_mac_b(x.v1, x.v1, x.v2 * x.v2, 0), n) * (1.0f / 128.0f);
  const float64 scale = ir_rsqrt(mean + eps);
  x.v1 = (x.v1 * scale) * w.v1;
  x.v2 = (x.v2 * scale) * w.v2;
  return v_convert_bf16_to_f32_all_b(ir_round(x));
}

// Every second of the table's first 32 values, for lanes 0..15 and again for lanes 16..31; `rest` in lanes 32..63.
static inline float64 ir_every_second(float64 table, uchar256 which, float rest, const IrLanes n) {
  // Within 8 lanes first; then the two groups of 8 give 4 values each, so a dual group holds its 8 values in both halves.
  const float64 four = v_f32_shuffle_b(table, which, 0, 0);
  const float64 s  = v_f32_sel_eq_u32_b(n.stay, 0u, four, v_f32_mov_group_b(four, 0xFFFFFFFFu, IR_SWAP, 0));
  const float64 lo = v_f32_mov_dual_group_all_b(s, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 0, 0), rest);
  const float64 hi = v_f32_mov_dual_group_all_b(s, 0xFFFFFFFFu, 1, 1, 0, 0, MkWrA(3, 3, 0, 0), rest);
  return v_f32_sel_eq_u32_b(n.lane & 8u, 0u, lo, hi);
}

// The converted halves of a BF16 vector hold its even and its odd values, so the table is split the same way.
static inline IrTurn ir_turn(int pos, tensor rope, const IrLanes n) {
  float128 t;
  t.v1 = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, rope);
  t.v2 = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, rope);
  t = v_convert_bf16_to_f32_all_b(ir_round(t));  // there and back keeps the order
  IrTurn r;
  r.cos.v1 = ir_every_second(t.v1, n.even, 1.0f, n);
  r.cos.v2 = ir_every_second(t.v1, n.odd, 1.0f, n);
  r.sin.v1 = ir_every_second(t.v2, n.even, 0.0f, n);
  r.sin.v2 = ir_every_second(t.v2, n.odd, 0.0f, n);
  return r;
}

// Half of the turned part swapped and signed: values 32..63 come first with a minus, then values 0..31. Lanes 32..63: 0.
static inline float64 ir_swapped(float64 x, const IrLanes n) {
  const float64 s = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 0, 0, MkWrA(3, 3, 0, 0), 0.0f);
  return v_f32_sel_less_u32_b(n.lane, 16u, -s, s);
}

// x cos + swap(x) sin on values 0..63, both products and the sum rounded to BF16; values 64..127 stay.
static inline bfloat128 ir_rotate(float128 x, const IrTurn t, const IrLanes n) {
  float128 a, b;
  a.v1 = x.v1 * t.cos.v1;
  a.v2 = x.v2 * t.cos.v2;
  b.v1 = ir_swapped(x.v1, n) * t.sin.v1;
  b.v2 = ir_swapped(x.v2, n) * t.sin.v2;
  a = v_convert_bf16_to_f32_all_b(ir_round(a));
  b = v_convert_bf16_to_f32_all_b(ir_round(b));
  a.v1 = a.v1 + b.v1;
  a.v2 = a.v2 + b.v2;
  return ir_round(a);
}

static inline int ir_get(int at, tensor t) { return s_i32_ld_g(gen_addr((int5){at, 0, 0, 0, 0}, t)); }

// Is the row `back` rows before `row` the token `back` positions before it, of the same chat?
static inline int ir_same_chat(int row, int back, int pos, int slot, int flags, tensor positions, tensor slots) {
  if (row < back) return 0;
  if ((flags & IR_ONE) != 0) return 1;
  if (ir_get(row - back, positions) != pos - back) return 0;
  return (((flags & IR_SLOTS) != 0) ? ir_get(row - back, slots) : row - back) == slot;
}

typedef struct { int row, pos, slot, flags; } IrRow;

static inline bfloat128 ir_group_key(const IrRow r, float128 weight, float eps, const IrLanes n, tensor qk, tensor rope, tensor ring,
                                     tensor positions, tensor slots) {
  float128 sum = {0.0f, 0.0f};
#pragma clang loop unroll(disable)
  for (int back = 3; back >= 0; --back) {
    const int here = (back == 0) ? 1 : ir_same_chat(r.row, back, r.pos, r.slot, r.flags, positions, slots);
    const bfloat128 raw = here ? v_bf16_ld_tnsr_b((int5){IR_KEY, r.row - back, 0, 0, 0}, qk, 0)
                               : v_bf16_ld_tnsr_b((int5){0, (r.pos - back) & (IR_RING - 1), r.slot, 0, 0}, ring, 0);
    const float128 k = v_convert_bf16_to_f32_all_b(raw);
    sum.v1 = sum.v1 + k.v1;
    sum.v2 = sum.v2 + k.v2;
  }
  sum.v1 = sum.v1 * 0.25f;
  sum.v2 = sum.v2 * 0.25f;
  const float128 mean = v_convert_bf16_to_f32_all_b(ir_round(sum));
  return ir_rotate(ir_norm(mean, weight, eps, n), ir_turn(r.pos - 3, rope, n), n);
}

static inline void ir_queries(const IrRow r, float128 weight, float eps, const IrLanes n, tensor qk, tensor rope,
                              tensor q_out) {
  const IrTurn turn = ir_turn(r.pos, rope, n);
#pragma clang loop unroll(disable)
  for (int h = 0; h < IR_HEADS; ++h) {
    const float128 q = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){h * IR_DIM, r.row, 0, 0, 0}, qk, 0));
    v_bf16_st_tnsr((int5){0, h, r.row, 0, 0}, q_out, ir_rotate(ir_norm(q, weight, eps, n), turn, n), 0);
  }
}

void main(tensor qk, tensor q_ln, tensor k_ln, tensor rope, tensor q_out, tensor ring, tensor keys, tensor positions, tensor slots,
          int rows, int first, int flags, float eps) {
  cache_invalidate(SW_D | SW_RST_D_PREF);
  const int5 at = get_index_space_offset(), size = get_index_space_size();
  const int last = s_i32_min(first + at[0] + size[0], rows);
  const int slot_cap = s_i32_min((int)get_dim_size(ring, 2), (int)get_dim_size(keys, 2));
  const int pos_cap = s_i32_min((int)get_dim_size(rope, 1), (int)get_dim_size(keys, 1) * 4);
  const IrLanes n = ir_lanes();
  const float128 qw = ir_weight(q_ln), kw = ir_weight(k_ln);
  const int one = (flags & IR_ONE) != 0;
#pragma clang loop unroll(disable)
  for (int row = first + at[0]; row < last; ++row) {
    IrRow r;
    r.row = row;
    r.flags = flags;
    r.pos = one ? ir_get(0, positions) + row : ir_get(row, positions);
    r.slot = ((flags & IR_SLOTS) != 0) ? ir_get(one ? 0 : row, slots) : (one ? 0 : row);
    if (r.pos < 0 || r.pos >= pos_cap || r.slot < 0 || r.slot >= slot_cap) continue;
    if ((flags & IR_QUERIES) != 0) ir_queries(r, qw, eps, n, qk, rope, q_out);
    if ((flags & IR_KEYS) != 0 && (r.pos & 3) == 3) {
      v_bf16_st_tnsr((int5){0, r.pos >> 2, r.slot, 0, 0}, keys, ir_group_key(r, kw, eps, n, qk, rope, ring, positions, slots), 0);
    }
    if ((flags & IR_SAVE) != 0) {
      v_bf16_st_tnsr((int5){0, r.pos & (IR_RING - 1), r.slot, 0, 0}, ring, v_bf16_ld_tnsr_b((int5){IR_KEY, row, 0, 0, 0}, qk, 0), 0);
    }
  }
}
