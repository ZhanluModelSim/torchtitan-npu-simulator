# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Package marker: keeps the V4.1 model test module names distinct from other suites.

``pytest``'s default prepend import mode keys a test module by its basename.
This directory has ``test_rms_norm.py`` while
``tests/unit_tests/ops/tilelang/test_rms_norm.py`` protects the operator wrapper,
so collecting both directories under one package-less tree raises
"import file mismatch".  This marker makes this directory a package, which is
enough to qualify its module names (the operator directory stays package-less).
"""
