# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan_npu.models.omni100t.host_engram import OmniHostTable


def test_host_table_accepts_base_and_legacy_id_keywords():
    table = object.__new__(OmniHostTable)
    table._lookup_rows = lambda indices: indices
    ids = torch.tensor([1, 3, 7])
    assert table.forward(hash_indices=ids) is ids
    assert table.forward(flat_ids=ids) is ids
    with pytest.raises(TypeError, match="exactly one"):
        table.forward()
    with pytest.raises(TypeError, match="exactly one"):
        table.forward(hash_indices=ids, flat_ids=ids)
