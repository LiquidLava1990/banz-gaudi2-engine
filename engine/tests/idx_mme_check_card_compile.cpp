// SPDX-License-Identifier: Apache-2.0
// Compile check of the card part of the check mode (banz/core/key_search/idx_score_mme_card.hpp): the call kv_source places, with
// its exact signature, built with the core warnings. Object only; the card run is the proof that it reads.
#include "banz/core/key_search/idx_score_mme_card.hpp"

bool (*const banz_idx_mme_check_call)(::ge::DirectScalCard&, uint32_t, uint32_t, const ::ge::TpcLaunchParams&,
                                      uint64_t (*)(const ::ge::BlockTpcTensor&), std::string*) =
    &banz::idx_mme_check_launch;
