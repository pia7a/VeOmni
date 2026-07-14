#include <torch/extension.h>

#include "function.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("replica_prepare", &hiermoe_replica_prepare_npu, "Exact HierMoE packed replica routes");
    module.def("replica_score", &hiermoe_replica_score_npu, "Exact HierMoE replica candidate scoring");
}

TORCH_LIBRARY_FRAGMENT(veomni, module)
{
    module.def(
        "hiermoe_replica_apply(Tensor route_indices, Tensor token_counts, Tensor flat_logical, "
        "Tensor(a!) route_ranks, Tensor route_scores, Tensor(b!) minimum_scores, Tensor(c!) tie_count, "
        "Tensor(d!) tied_rank_order, Tensor route_hashes, Tensor(e!) token_group_counts, "
        "Tensor logical_expert, Tensor destination_rank, int num_levels, int level_size0, "
        "int level_size1, int level_size2, int top_k) -> ()");
}

TORCH_LIBRARY_IMPL(veomni, PrivateUse1, module)
{
    module.impl("hiermoe_replica_apply", &hiermoe_replica_apply_npu);
}
