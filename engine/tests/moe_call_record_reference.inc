// Printed by moe_call_record --print built in core round 14d (cc32d3a). Path, rows, scratch, ran, events, their hash,
// events before the shared expert is waited for (-1: no shared expert).
constexpr Reference kReference[] = {
    {Path::kPrompt, 1u, Scratch::kOwn, true, 35u, 0x7367598ed0777f7bULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 1u, Scratch::kRegion, true, 35u, 0x7367598ed0777f7bULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 1u, Scratch::kSmall, false, 5u, 0xac0b342e96165869ULL, 5}, // 2 submits, 0 splits
    {Path::kPrompt, 16u, Scratch::kOwn, true, 35u, 0x3c2ea20a420a7470ULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 16u, Scratch::kRegion, true, 35u, 0x3c2ea20a420a7470ULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 16u, Scratch::kSmall, true, 67u, 0x1ee7760bec61a805ULL, 67}, // 28 submits, 1 splits
    {Path::kPrompt, 48u, Scratch::kOwn, true, 35u, 0x6743ce42de708553ULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 48u, Scratch::kRegion, true, 35u, 0x6743ce42de708553ULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 48u, Scratch::kSmall, true, 67u, 0x3c8f55c755d3ad7bULL, 67}, // 28 submits, 1 splits
    {Path::kPrompt, 512u, Scratch::kOwn, true, 35u, 0xb2f4fb79bf09697aULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 512u, Scratch::kRegion, true, 35u, 0xb2f4fb79bf09697aULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 512u, Scratch::kSmall, true, 67u, 0x4bcd419fad7d0732ULL, 67}, // 28 submits, 1 splits
    {Path::kPrompt, 2048u, Scratch::kOwn, true, 35u, 0xd21762b6afa35f3dULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 2048u, Scratch::kRegion, true, 35u, 0xd21762b6afa35f3dULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 2048u, Scratch::kSmall, true, 67u, 0xe908980d4cbeea08ULL, 67}, // 28 submits, 1 splits
    {Path::kPrompt, 4096u, Scratch::kOwn, true, 35u, 0xbdaa617247a160f2ULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 4096u, Scratch::kRegion, true, 35u, 0xbdaa617247a160f2ULL, 7}, // 15 submits, 0 splits
    {Path::kPrompt, 4096u, Scratch::kSmall, true, 67u, 0xb8161ea0d3bac60dULL, 67}, // 28 submits, 1 splits
    {Path::kStep, 1u, Scratch::kOwn, true, 33u, 0xfe05fe4f04e61b85ULL, -1}, // 13 submits, 0 splits
    {Path::kStep, 1u, Scratch::kRegion, true, 33u, 0xfe05fe4f04e61b85ULL, -1}, // 13 submits, 0 splits
    {Path::kStep, 1u, Scratch::kSmall, false, 2u, 0xb17dc29461b8f344ULL, -1}, // 0 submits, 0 splits
    {Path::kStep, 16u, Scratch::kOwn, true, 33u, 0x6c5ceb9096aaa9b4ULL, -1}, // 13 submits, 0 splits
    {Path::kStep, 16u, Scratch::kRegion, true, 33u, 0x6c5ceb9096aaa9b4ULL, -1}, // 13 submits, 0 splits
    {Path::kStep, 16u, Scratch::kSmall, true, 68u, 0xc661dcfd7fd43d24ULL, -1}, // 26 submits, 1 splits
    {Path::kStep, 48u, Scratch::kOwn, true, 33u, 0xd25d3ed61417a8daULL, -1}, // 13 submits, 0 splits
    {Path::kStep, 48u, Scratch::kRegion, true, 33u, 0xd25d3ed61417a8daULL, -1}, // 13 submits, 0 splits
    {Path::kStep, 48u, Scratch::kSmall, true, 68u, 0xb4341c302ddc5073ULL, -1}, // 26 submits, 1 splits
    {Path::kSplitK, 512u, Scratch::kOwn, true, 133u, 0xb365421f133d2614ULL, -1}, // 53 submits, 0 splits
    {Path::kSplitK, 512u, Scratch::kRegion, true, 133u, 0xb365421f133d2614ULL, -1}, // 53 submits, 0 splits
    {Path::kSplitK, 512u, Scratch::kSmall, true, 268u, 0xe48d92ac3311e107ULL, -1}, // 106 submits, 1 splits
};
