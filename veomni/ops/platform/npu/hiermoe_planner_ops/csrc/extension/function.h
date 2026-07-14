#ifndef VEOMNI_HIERMOE_REPLICA_SCORE_FUNCTION_H
#define VEOMNI_HIERMOE_REPLICA_SCORE_FUNCTION_H

#include <ATen/ATen.h>
#include <tuple>

std::tuple<at::Tensor, at::Tensor, at::Tensor> hiermoe_replica_prepare_npu(
    const at::Tensor &selected,
    int64_t num_experts);

at::Tensor hiermoe_replica_score_npu(
    const at::Tensor &route_indices,
    const at::Tensor &multiplicities,
    const at::Tensor &token_counts,
    const at::Tensor &route_ranks,
    const at::Tensor &route_scores,
    const at::Tensor &minimum_scores,
    const at::Tensor &tie_count,
    const at::Tensor &tied_rank_order,
    const at::Tensor &route_hashes,
    const at::Tensor &token_group_counts,
    const at::Tensor &candidate_experts,
    int64_t num_levels,
    int64_t level_size0,
    int64_t level_size1,
    int64_t level_size2,
    int64_t top_k);

void hiermoe_replica_apply_npu(
    const at::Tensor &route_indices,
    const at::Tensor &token_counts,
    const at::Tensor &flat_logical,
    at::Tensor &route_ranks,
    const at::Tensor &route_scores,
    at::Tensor &minimum_scores,
    at::Tensor &tie_count,
    at::Tensor &tied_rank_order,
    const at::Tensor &route_hashes,
    at::Tensor &token_group_counts,
    const at::Tensor &logical_expert,
    const at::Tensor &destination_rank,
    int64_t num_levels,
    int64_t level_size0,
    int64_t level_size1,
    int64_t level_size2,
    int64_t top_k);

#endif
