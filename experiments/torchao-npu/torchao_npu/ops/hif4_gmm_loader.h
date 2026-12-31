// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstring>
#include <dlfcn.h>
#include <stdexcept>

namespace hif4 {
constexpr const char* kWorkspace = "aclnnGroupedMatmulV5GetWorkspaceSize";
constexpr const char* kExecute = "aclnnGroupedMatmulV5";

struct GroupedApi {
    void* workspace;
    void* execute;
};

using Lookup = void* (*)(const char*);
inline GroupedApi findGroupedApi(Lookup lookup)
{
    GroupedApi original{lookup(kWorkspace), lookup(kExecute)};
    if (original.workspace && original.execute) {
        return original;
    }

    // Keep one provider loaded for both GMM stages and queued NPU work.
    const char* libraries[] = {"libopapi_transformer.so", "libopapi.so"};
    for (const char* library : libraries) {
        void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            continue;
        }
        GroupedApi api{dlsym(handle, kWorkspace), dlsym(handle, kExecute)};
        if (api.workspace && api.execute) {
            return api;
        }
        dlclose(handle);
    }
    throw std::runtime_error("HiF4 requires both aclnnGroupedMatmulV5GetWorkspaceSize and aclnnGroupedMatmulV5 "
                             "from cann_ops_nn, libopapi_transformer.so or libopapi.so.");
}
} // namespace hif4
