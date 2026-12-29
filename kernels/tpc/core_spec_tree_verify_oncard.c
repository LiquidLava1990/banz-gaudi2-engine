// SPDX-License-Identifier: Apache-2.0
// One work item owns one chat. See WALL3_4_NOTES.md for the packed ABI.
// Sampled rows carry exact 53-bit cut points, independent of seed and lane.
// This avoids changing double-precision rejection boundaries by rounding to FP32.
#ifndef TREE_HOST
#define TREE_AT(t,x) gen_addr((int5){(x),chat,0,0,0}, t)
#define TREE_LOOP _Pragma("clang loop unroll(disable)")
#endif
#define READ(i) s_i32_ld_g(TREE_AT(packet,(i)))
#define PUT(i,v) s_i32_st_g(TREE_AT(result,(i)),(int)(v))
#define ROW(i) (16 + 197 * (i))

// Exact upper half. The largest middle sum fits in 18 bits.
static inline unsigned int high_product(unsigned int x, unsigned int y) {
    const unsigned int a = x & 65535u, b = x >> 16;
    const unsigned int c = y & 65535u, d = y >> 16;
    const unsigned int ad = a * d, bc = b * c;
    const unsigned int mid = ((a * c) >> 16) + (ad & 65535u) + (bc & 65535u);
    return b * d + (ad >> 16) + (bc >> 16) + (mid >> 16);
}

void main(tensor packet, tensor result) {
    const int5 first = get_index_space_offset();
    const int5 size = get_index_space_size();
    const int chats = (int)get_dim_size(packet, 1);
    if ((int)get_dim_size(packet, 0) != 3200 || (int)get_dim_size(result, 0) != 128 ||
        (int)get_dim_size(result, 1) != chats) return;
    TREE_LOOP
    for (int chat = first[0]; chat < first[0] + size[0] && chat < chats; ++chat) {
        const int count = READ(0);
        const int sampled = READ(1);
        int node = 0, depth = 0, bonus = -1, fallback = 0;
        if (count < 1 || count > 16 || (sampled != 0 && sampled != 1)) {
            PUT(0,0); PUT(1,0); PUT(2,-1); PUT(3,0); PUT(4,1);
            continue;
        }
        TREE_LOOP
        while (depth < count) {
            PUT(5 + depth,node);
            PUT(37 + depth,node);
            PUT(53 + depth,depth);
            const int row = ROW(node);
            const int n = READ(row + 2);
            int next = -1;
            if (n < 1 || n > 64) {
                fallback = 1;
                bonus = READ(2);
                break;
            }
            if (!sampled) {
                // Order IEEE binary32 encodings, canonicalizing both zeros.
                // Integer comparisons also preserve subnormals on an FTZ target.
                unsigned int best = 0;
                TREE_LOOP
                for (int j = 0; j < n; ++j) {
                    const int at = row + 5 + 3 * j;
                    const int id = READ(at);
                    unsigned int bits = (unsigned int)READ(at + 1);
                    const unsigned int mag = bits & 0x7fffffffu;
                    if (id < 0 || mag >= 0x7f800000u) continue;
                    if (!mag) bits = 0;
                    const unsigned int key = (bits >> 31) ? ~bits : bits ^ 0x80000000u;
                    if (bonus < 0 || key > best || (key == best && id < bonus)) {
                        best = key;
                        bonus = id;
                    }
                }
                if (bonus < 0) {
                    fallback = 1;
                    bonus = READ(2);
                    break;
                }
                TREE_LOOP
                for (int child = node + 1; child < count; ++child) {
                    if (READ(ROW(child)) == node && READ(ROW(child) + 1) == bonus) {
                        next = child;
                        break;
                    }
                }
            } else {
                // The sentinel iteration draws the residual bonus on the base stream.
                unsigned int sibling = 0;
                TREE_LOOP
                for (int child = node + 1; child <= count; ++child) {
                    if (child < count && READ(ROW(child)) != node) continue;
                    const unsigned int pos = (unsigned int)READ(6);
                    unsigned int x = pos + (unsigned int)depth;
                    unsigned int y = (unsigned int)READ(7) + (unsigned int)(x < pos);
                    unsigned int z = (unsigned int)READ(8) + (child == count ? 0u : sibling << 8);
                    unsigned int w = (unsigned int)READ(5);
                    unsigned int k0 = (unsigned int)READ(3), k1 = (unsigned int)READ(4);
                    TREE_LOOP
                    for (int round = 0; round < 10; ++round) {
                        const unsigned int hx = high_product(x, 0xd2511f53u);
                        const unsigned int hz = high_product(z, 0xcd9e8d57u);
                        const unsigned int lx = x * 0xd2511f53u;
                        const unsigned int lz = z * 0xcd9e8d57u;
                        x = hz ^ y ^ k0;
                        z = hx ^ w ^ k1;
                        y = lz;
                        w = lx;
                        k0 += 0x9e3779b9u;
                        k1 += 0xbb67ae85u;
                    }
                    if (child < count) {
                        const unsigned int hi = x >> 11, lo = (x << 21) | (y >> 11);
                        const unsigned int cut = (unsigned int)READ(ROW(child) + 3);
                        if (hi < cut || (hi == cut && lo < (unsigned int)READ(ROW(child) + 4))) {
                            next = child;
                            break;
                        }
                        ++sibling;
                    } else {
                        const unsigned int hi = z >> 11, lo = (z << 21) | (w >> 11);
                        TREE_LOOP
                        for (int j = 0; j < n; ++j) {
                            const int at = row + 5 + 3 * j;
                            const unsigned int cut = (unsigned int)READ(at + 1);
                            if (hi < cut || (hi == cut && lo < (unsigned int)READ(at + 2))) {
                                bonus = READ(at);
                                break;
                            }
                        }
                        if (bonus < 0) {
                            fallback = 1;
                            bonus = READ(2);
                        }
                    }
                }
            }
            if (next < 0) break;
            PUT(21 + depth,READ(ROW(next) + 1));
            node = next;
            bonus = -1;
            ++depth;
        }
        TREE_LOOP
        for (int i = depth; i < 16; ++i) {
            PUT(21 + i,0);
            if (i > depth) {
                PUT(5 + i,0);
                PUT(37 + i,0);
                PUT(53 + i,0);
            }
        }
        PUT(0,depth); PUT(1,depth + 1); PUT(2,bonus);
        PUT(3,count - depth - 1); PUT(4,fallback);
    }
    cache_flush(0);
}
#undef ROW
#undef PUT
#undef READ
#undef TREE_AT
#undef TREE_LOOP
