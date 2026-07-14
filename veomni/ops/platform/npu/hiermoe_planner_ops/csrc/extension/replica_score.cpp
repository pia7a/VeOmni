#include "function.h"
#include "pytorch_npu_helper.hpp"

std::tuple<at::Tensor, at::Tensor, at::Tensor> hiermoe_replica_prepare_npu(
    const at::Tensor &selected,
    int64_t num_experts)
{
    TORCH_CHECK(selected.dim() == 2, "selected must be rank 2");
    TORCH_CHECK(selected.is_contiguous(), "selected must be contiguous");
    TORCH_CHECK(selected.size(0) <= 16384, "replica_prepare supports at most 16384 tokens");
    auto options = selected.options().dtype(at::kInt);
    const int64_t token_width = (selected.size(0) + 7) / 8 * 8;
    auto route_indices = at::empty({num_experts, token_width}, options);
    auto multiplicities = at::empty({num_experts, token_width}, options);
    auto token_counts = at::empty({num_experts, 8}, options);
    EXEC_NPU_CMD(
        aclnnHiermoeReplicaPrepare,
        selected,
        num_experts,
        route_indices,
        multiplicities,
        token_counts);
    return {route_indices, multiplicities, token_counts.select(1, 0).contiguous()};
}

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
    int64_t top_k)
{
    TORCH_CHECK(route_indices.dim() == 2, "route_indices must be rank 2");
    TORCH_CHECK(route_scores.dim() == 2, "route_scores must be rank 2");
    const int64_t candidates = candidate_experts.numel() * route_scores.size(1);
    const int64_t raw_width = token_group_counts.size(1) + route_scores.size(1);
    const int64_t output_width = (raw_width + 7) / 8 * 8;
    auto output = at::empty({candidates, output_width}, route_indices.options().dtype(at::kInt));
    EXEC_NPU_CMD(
        aclnnHiermoeReplicaScore,
        route_indices,
        multiplicities,
        token_counts,
        route_ranks,
        route_scores,
        minimum_scores,
        tie_count,
        tied_rank_order,
        route_hashes,
        token_group_counts,
        candidate_experts,
        num_levels,
        level_size0,
        level_size1,
        level_size2,
        top_k,
        output);
    return output;
}
