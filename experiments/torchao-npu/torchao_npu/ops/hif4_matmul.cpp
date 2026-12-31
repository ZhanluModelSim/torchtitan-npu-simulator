// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <torch/extension.h>

#include "aclnn_common.h"
#include "hif4_gmm_loader.h"

namespace {
using at::Tensor;

// Scale tensors carry packed bytes in float32 storage, not ACL_FLOAT values.
void check(const Tensor& x, const Tensor& w, const Tensor& xs, const Tensor& ws, const Tensor& out)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x) && x.device() == w.device() && x.device() == xs.device() &&
                    x.device() == ws.device() && x.device() == out.device(),
                "HiF4 tensors must share an NPU");
    TORCH_CHECK(x.scalar_type() == at::kByte && w.scalar_type() == at::kByte && xs.scalar_type() == at::kFloat &&
                    ws.scalar_type() == at::kFloat,
                "Invalid packed HiF4 operands");
    TORCH_CHECK(out.is_contiguous() && (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf),
                "Expected a contiguous BF16 or FP16 output");
}

// ACLNN transposes the packed RHS logically.
void mm(const Tensor& x, const Tensor& w, const Tensor& xs, const Tensor& ws, const Tensor& out)
{
    check(x, w, xs, ws, out);
    TensorWrapper a{x, ACL_HIFLOAT4_NUM};
    TensorWrapper b{w, ACL_HIFLOAT4_NUM};
    TensorWrapper sa{xs, ACL_HIFLOAT4_SCALE_NUM};
    TensorWrapper sb{ws, ACL_HIFLOAT4_SCALE_NUM};
    const Tensor absent;
    bool transA = false;
    bool transB = true;
    int64_t groups = (1LL << 32) | (1LL << 16) | 64LL; // [1, 1, 64]
    ACLNN_CMD(aclnnQuantMatmulV5, a, b, sa, sb, absent, absent, absent, absent, absent, transA, transB, groups, out);
}

// GroupedMatmulV5 infers data and scale transposes from their strides.
void gmm(const Tensor& x, const Tensor& w, const Tensor& xs, const Tensor& ws, const Tensor& offsets, int64_t groupType,
         const Tensor& out)
{
    check(x, w, xs, ws, out);
    TORCH_CHECK(offsets.device() == x.device() && offsets.scalar_type() == at::kLong && offsets.dim() == 1 &&
                    (groupType == 0 || groupType == 2),
                "Invalid HiF4 grouping");
    at::TensorList xl(x);
    at::TensorList wl(w);
    at::TensorList xsl(xs);
    at::TensorList wsl(ws);
    at::TensorList result(out);
    TensorListWrapper a{xl, ACL_HIFLOAT4_NUM};
    TensorListWrapper b{wl, ACL_HIFLOAT4_NUM};
    TensorListWrapper sa{xsl, ACL_HIFLOAT4_SCALE_NUM};
    TensorListWrapper sb{wsl, ACL_HIFLOAT4_SCALE_NUM};
    const aclTensorList* empty = nullptr;
    aclTensorList* unused = nullptr;
    aclIntArray* tuning = nullptr;
    int64_t splitItem = 3;
    int64_t listType = 0;
    int64_t actType = 0;
    // Override the unqualified lookup in ACLNN_CMD only for the two GMM symbols.
    static const auto api = hif4::findGroupedApi(::GetOpApiFuncAddr);
    const auto GetOpApiFuncAddr = [](const char* name) -> void* {
        if (std::strcmp(name, hif4::kWorkspace) == 0) {
            return api.workspace;
        }
        if (std::strcmp(name, hif4::kExecute) == 0) {
            return api.execute;
        }
        return ::GetOpApiFuncAddr(name);
    };
    ACLNN_CMD(aclnnGroupedMatmulV5, a, b, empty, sb, empty, empty, empty, sa, offsets, empty, empty, empty, splitItem,
              groupType, listType, actType, tuning, result, unused, unused);
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mm", &mm);
    m.def("gmm", &gmm);
}
