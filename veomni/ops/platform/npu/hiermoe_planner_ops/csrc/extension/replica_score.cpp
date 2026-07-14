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

namespace {
void check_apply_tensor(
    const at::Tensor &tensor,
    const char *name,
    at::ScalarType dtype,
    const c10::Device &device)
{
    TORCH_CHECK(tensor.device() == device, name, " must be on ", device);
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}
} // namespace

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
    int64_t top_k)
{
    const auto device = route_indices.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "replica_apply requires NPU tensors");
    check_apply_tensor(route_indices, "route_indices", at::kInt, device);
    check_apply_tensor(token_counts, "token_counts", at::kInt, device);
    check_apply_tensor(flat_logical, "flat_logical", at::kLong, device);
    check_apply_tensor(route_ranks, "route_ranks", at::kLong, device);
    check_apply_tensor(route_scores, "route_scores", at::kInt, device);
    check_apply_tensor(minimum_scores, "minimum_scores", at::kInt, device);
    check_apply_tensor(tie_count, "tie_count", at::kInt, device);
    check_apply_tensor(tied_rank_order, "tied_rank_order", at::kLong, device);
    check_apply_tensor(route_hashes, "route_hashes", at::kLong, device);
    check_apply_tensor(token_group_counts, "token_group_counts", at::kInt, device);
    check_apply_tensor(logical_expert, "logical_expert", at::kLong, device);
    check_apply_tensor(destination_rank, "destination_rank", at::kLong, device);
    TORCH_CHECK(route_indices.dim() == 2, "route_indices must be rank 2");
    TORCH_CHECK(token_counts.dim() == 1, "token_counts must be rank 1");
    TORCH_CHECK(flat_logical.dim() == 1, "flat_logical must be rank 1");
    TORCH_CHECK(route_ranks.dim() == 1, "route_ranks must be rank 1");
    TORCH_CHECK(route_scores.dim() == 2, "route_scores must be rank 2");
    TORCH_CHECK(minimum_scores.dim() == 1, "minimum_scores must be rank 1");
    TORCH_CHECK(tie_count.dim() == 1, "tie_count must be rank 1");
    TORCH_CHECK(tied_rank_order.dim() == 2, "tied_rank_order must be rank 2");
    TORCH_CHECK(route_hashes.dim() == 1, "route_hashes must be rank 1");
    TORCH_CHECK(token_group_counts.dim() == 2, "token_group_counts must be rank 2");
    TORCH_CHECK(logical_expert.numel() == 1, "logical_expert must contain one value");
    TORCH_CHECK(destination_rank.numel() == 1, "destination_rank must contain one value");
    const int64_t num_routes = flat_logical.numel();
    const int64_t ep_size = route_scores.size(1);
    TORCH_CHECK(top_k > 0 && num_routes % top_k == 0, "top_k must divide the route count");
    TORCH_CHECK(ep_size > 0 && ep_size <= 64, "replica_apply supports EP sizes from 1 through 64");
    TORCH_CHECK(route_indices.size(0) == token_counts.numel(), "packed expert tables disagree");
    TORCH_CHECK(route_ranks.numel() == num_routes, "route_ranks has an invalid length");
    TORCH_CHECK(route_scores.size(0) == num_routes, "route_scores has an invalid length");
    TORCH_CHECK(minimum_scores.numel() == num_routes, "minimum_scores has an invalid length");
    TORCH_CHECK(tie_count.numel() == num_routes, "tie_count has an invalid length");
    TORCH_CHECK(tied_rank_order.sizes() == route_scores.sizes(), "tied_rank_order has an invalid shape");
    TORCH_CHECK(route_hashes.numel() == num_routes, "route_hashes has an invalid length");
    TORCH_CHECK(token_group_counts.size(0) == num_routes / top_k, "token_group_counts has an invalid length");
    TORCH_CHECK(num_levels >= 1 && num_levels <= 3, "replica_apply supports one through three levels");
    const int64_t level_sizes[] = {level_size0, level_size1, level_size2};
    int64_t total_groups = 0;
    for (int64_t level = 0; level < num_levels; ++level) {
        TORCH_CHECK(level_sizes[level] > 0 && ep_size % level_sizes[level] == 0, "invalid hierarchy level size");
        total_groups += ep_size / level_sizes[level];
    }
    TORCH_CHECK(token_group_counts.size(1) == total_groups, "token_group_counts disagrees with hierarchy");
    EXEC_NPU_CMD(
        aclnnHiermoeReplicaApply,
        route_indices,
        token_counts,
        flat_logical,
        route_ranks,
        route_scores,
        minimum_scores,
        tie_count,
        tied_rank_order,
        route_hashes,
        token_group_counts,
        logical_expert,
        destination_rank,
        num_levels,
        level_size0,
        level_size1,
        level_size2,
        top_k);
}
