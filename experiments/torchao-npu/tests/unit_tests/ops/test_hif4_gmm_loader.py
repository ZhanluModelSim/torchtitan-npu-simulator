# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires dlopen")
def test_grouped_loader_uses_one_complete_provider(tmp_path):
    if not (compiler := shutil.which("c++")):
        pytest.skip("requires a host C++ compiler")
    include = Path(__file__).resolve().parents[3] / "torchao_npu" / "ops"

    def compile_cpp(name, source, *flags):
        cmd = [compiler, "-std=c++17", "-x", "c++", "-", "-o", str(tmp_path / name), *flags]
        subprocess.run(cmd, input=source, text=True, check=True)

    probe_source = r"""
#include "hif4_gmm_loader.h"
#include <iostream>

int original() { return 7; }
void* lookup(const char*) { return reinterpret_cast<void*>(&original); }
int main(int argc, char**) try {
    auto api = hif4::findGroupedApi(argc > 1 ? lookup : +[](const char*) -> void* { return nullptr; });
    using Fn = int (*)();
    std::cout << reinterpret_cast<Fn>(api.workspace)() << reinterpret_cast<Fn>(api.execute)();
} catch (const std::runtime_error& error) {
    std::cout << error.what();
    return 1;
}
"""
    compile_cpp("probe", probe_source, "-I", str(include), "-ldl")
    loader_path = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env = {**os.environ, loader_path: str(tmp_path)}

    def build(name, workspace, execute):
        symbols = {"aclnnGroupedMatmulV5GetWorkspaceSize": workspace, "aclnnGroupedMatmulV5": execute}
        source = "".join(f'extern "C" int {fn}() {{return {v};}}\n' for fn, v in symbols.items() if v)
        compile_cpp(name, source, "-shared", "-fPIC")

    def probe(*args, success=True):
        result = subprocess.run([str(tmp_path / "probe"), *args], env=env, capture_output=True, text=True)
        assert result.returncode == (0 if success else 1), result.stderr
        return result.stdout

    build("libopapi_transformer.so", 1, None)
    build("libopapi.so", None, 2)
    assert "aclnnGroupedMatmulV5GetWorkspaceSize" in probe(success=False)
    build("libopapi.so", 3, 4)
    assert probe() == "34"
    build("libopapi_transformer.so", 5, 6)
    assert probe() == "56"
    assert probe("original") == "77"
