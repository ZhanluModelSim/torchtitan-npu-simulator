# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Patches for TorchTitan distributed utilities."""

from ..models import base  # noqa: F401
from . import fsdp  # noqa: F401

# isort: split
from . import flex_shard  # noqa: F401
