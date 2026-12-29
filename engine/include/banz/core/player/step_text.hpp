// SPDX-License-Identifier: Apache-2.0
// A recorded launch as a line of text by kernel name and buffer names, with no address: the same launch of the same step has
// the same line in every start. Core, any model.
//
//   kernel <name> grid 6656,48 box 256,1 base 0,0 srf 3f80 : <place>[sizes] <place>[sizes] ...
//   matrix <m>x<k>x<n>[x<batch>] : <A> <B> <C>
#pragma once

#include "banz/core/player/launch_edit.hpp"
#include "banz/core/player/place_names.hpp"

#include <string>
#include <vector>

namespace banz::core::player {

// False: `out` says which address has no name.
bool launch_text(const ge::ChainOpSpec& op, const Kernels& kernels, const PlaceNames& places, std::string& out);

// What a launch works on, the same in every layer: "<kernel>/<weight>", "<kernel>/<buffer it writes>", "matrix/<weight>".
std::string launch_kind(const ge::ChainOpSpec& op, const Kernels& kernels, const PlaceNames& places);

}  // namespace banz::core::player
