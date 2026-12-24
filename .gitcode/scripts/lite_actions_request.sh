#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail
cd "$2"
test "$(git rev-parse HEAD)" = "${CI_SOURCE_SHA:-$ATOMGIT_SHA}"
export PYTHONPATH="$PWD"

if [[ -f ".ci/lite_actions.env" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ -z "$line" || "$line" == \#* ]] && continue
        key="${line%%=*}"
        value="${line#*=}"
        if [[ -z "${!key:-}" ]]; then
            export "$key=$value"
        fi
    done < ".ci/lite_actions.env"
fi
export CI_RESULT_AUTHORS="${CI_RESULT_AUTHORS:-${LITE_CI_RESULT_AUTHORS:-}}"

case "$1" in
    emit)
        : "${CI_RESULT_AUTHORS:?Configure LITE_CI_RESULT_AUTHORS in repo variables or .ci/lite_actions.env}"
        request_path="$(mktemp -d)/ci-request.json"
        python3 -m tests.integration_tests.tools.lite_actions.entrypoint \
            emit-gitcode-request --output "$request_path"
        attempt="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["attempt"])' "$request_path")"
        printf 'attempt=%s\npath=%s\n' "$attempt" "$request_path" >> "$ATOMGIT_OUTPUT"
        ;;
    wait)
        python3 -m tests.integration_tests.tools.lite_actions.entrypoint wait-gitcode
        ;;
    *) exit 2 ;;
esac
