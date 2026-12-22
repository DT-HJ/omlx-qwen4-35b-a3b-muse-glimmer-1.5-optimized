// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace omlx::attention {

mx::array sparse_gqa_attention(
    const mx::array &queries, const mx::array &keys, const mx::array &values,
    const mx::array &selected_blocks, float scale, int q_offset,
    int key_tile = 128, int dimension_tile = 32, mx::StreamOrDevice s = {});

mx::array sparse_gqa_attention_nvfp4(
    const mx::array &queries, const mx::array &k_weights,
    const mx::array &k_scales, const mx::array &v_weights,
    const mx::array &v_scales, const mx::array &selected_blocks, float scale,
    int q_offset, int key_tile = 64, int dimension_tile = 64,
    mx::StreamOrDevice s = {});

} // namespace omlx::attention
