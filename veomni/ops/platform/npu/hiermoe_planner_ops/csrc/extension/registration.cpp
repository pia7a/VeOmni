#include <torch/extension.h>

#include "function.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("replica_prepare", &hiermoe_replica_prepare_npu, "Exact HierMoE packed replica routes");
    module.def("replica_score", &hiermoe_replica_score_npu, "Exact HierMoE replica candidate scoring");
}
