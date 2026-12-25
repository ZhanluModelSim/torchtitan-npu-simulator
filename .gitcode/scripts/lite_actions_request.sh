#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

action="$1"
trusted_dir="$(cd "$2" && pwd -P)"

resolve_abs_path() {
    local target="$1"
    if [[ "$target" == /* ]]; then
        printf '%s\n' "$target"
    else
        printf '%s/%s\n' "$(pwd -P)" "$target"
    fi
}

if [[ -n "${ATOMGIT_EVENT_PATH:-}" ]]; then
    export ATOMGIT_EVENT_PATH="$(resolve_abs_path "$ATOMGIT_EVENT_PATH")"
fi
if [[ -n "${CI_REQUEST_PATH:-}" ]]; then
    export CI_REQUEST_PATH="$(resolve_abs_path "$CI_REQUEST_PATH")"
fi

run_trusted_python() {
    (
        cd "$trusted_dir"
        env -u PYTHONSTARTUP -u PYTHONHOME -u PYTHONUSERBASE \
            PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$trusted_dir" \
            python3 -P -s -m tests.integration_tests.tools.lite_actions.entrypoint "$@"
    )
}

export CI_RESULT_AUTHORS="${CI_RESULT_AUTHORS:-${LITE_CI_RESULT_AUTHORS:-}}"

case "$action" in
    resolve-target)
        : "${ATOMGIT_OUTPUT:?ATOMGIT_OUTPUT must be set}"
        if ! resolved="$(run_trusted_python resolve-gitcode-target 2>&1)"; then
            printf 'Target resolve failed:\n%s\n' "$resolved"
            exit 1
        fi
        printf '%s\n' "$resolved"
        outputs="$(printf '%s\n' "$resolved" | grep -E '^(authorized|ref|sha|pr_number|attempt)=')" || true
        for key in authorized ref sha pr_number attempt; do
            if ! printf '%s\n' "$outputs" | grep -q "^${key}="; then
                printf 'Target resolve missing output key: %s\n' "$key" >&2
                exit 1
            fi
        done
        printf '%s\n' "$outputs" >> "$ATOMGIT_OUTPUT"
        ;;
    resolve)
        : "${ATOMGIT_OUTPUT:?ATOMGIT_OUTPUT must be set}"
        if ! resolved="$(run_trusted_python resolve-gitcode-suite 2>&1)"; then
            printf 'Suite resolve failed:\n%s\n' "$resolved"
            exit 1
        fi
        printf '%s\n' "$resolved"
        outputs="$(printf '%s\n' "$resolved" | grep -E '^(suite|enabled)=')" || true
        if ! printf '%s\n' "$outputs" | grep -q '^enabled=' || ! printf '%s\n' "$outputs" | grep -q '^suite='; then
            printf 'Suite resolve produced incomplete outputs\n' >&2
            exit 1
        fi
        printf '%s\n' "$outputs" >> "$ATOMGIT_OUTPUT"
        ;;
    notify-start)
        run_trusted_python notify-gitcode-start
        ;;
    inspect-source)
        source_dir="$(cd "$3" && pwd -P)"
        : "${CI_SOURCE_SHA:?CI_SOURCE_SHA must be set}"
        : "${CI_SUITE:?CI_SUITE must be set}"
        : "${ATOMGIT_OUTPUT:?ATOMGIT_OUTPUT must be set}"
        test "$(git -C "$source_dir" rev-parse HEAD)" = "$CI_SOURCE_SHA"
        # Scrub persisted git metadata and credentials before executing untrusted PR code.
        rm -rf "$source_dir/.git" "$trusted_dir/.git"
        rm -f "${HOME:-}/.git-credentials"
        git config --global --unset-all 'http.https://gitcode.com/.extraheader' 2>/dev/null || true
        inspected_path="$(mktemp -d)/inspected-cases.json"
        (
            cd "$trusted_dir"
            exec env -i \
                PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}" \
                HOME="${HOME:-/tmp}" \
                LANG="${LANG:-C.UTF-8}" \
                LC_ALL="${LC_ALL:-C.UTF-8}" \
                TMPDIR="${TMPDIR:-/tmp}" \
                PYTHONSAFEPATH=1 \
                PYTHONDONTWRITEBYTECODE=1 \
                PYTHONPATH="$trusted_dir" \
                ATOMGIT_REPOSITORY="$ATOMGIT_REPOSITORY" \
                ATOMGIT_RUN_ID="$ATOMGIT_RUN_ID" \
                ATOMGIT_RUN_ATTEMPT="${ATOMGIT_RUN_ATTEMPT:-}" \
                CI_SOURCE_SHA="$CI_SOURCE_SHA" \
                CI_SUITE="$CI_SUITE" \
                CI_ATTEMPT="${CI_ATTEMPT:-}" \
                TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-}" \
                python3 -P -s -m tests.integration_tests.tools.lite_actions.entrypoint \
                inspect-gitcode-source --source-dir "$source_dir" --output "$inspected_path"
        )
        printf 'path=%s\n' "$inspected_path" >> "$ATOMGIT_OUTPUT"
        ;;
    emit)
        : "${CI_RESULT_AUTHORS:?Configure LITE_CI_RESULT_AUTHORS in repository Actions variables}"
        : "${ATOMGIT_OUTPUT:?ATOMGIT_OUTPUT must be set}"
        request_path="$(mktemp -d)/ci-request.json"
        if [[ "${CI_INSPECTED_ARTIFACT:-}" == "1" ]]; then
            run_trusted_python emit-gitcode-request --from-inspected-artifact --output "$request_path"
        else
            source_dir="$(cd "${3:-$trusted_dir}" && pwd -P)"
            test "$(git -C "$source_dir" rev-parse HEAD)" = "${CI_SOURCE_SHA:-$ATOMGIT_SHA}"
            if [[ "$source_dir" == "$trusted_dir" ]]; then
                run_trusted_python emit-gitcode-request --output "$request_path"
            else
                run_trusted_python emit-gitcode-request --source-dir "$source_dir" --output "$request_path"
            fi
        fi
        attempt="$(env -u PYTHONSTARTUP -u PYTHONHOME -u PYTHONUSERBASE PYTHONSAFEPATH=1 \
            python3 -P -s -c 'import json, sys; print(json.load(open(sys.argv[1]))["attempt"])' "$request_path")"
        printf 'attempt=%s\npath=%s\n' "$attempt" "$request_path" >> "$ATOMGIT_OUTPUT"
        ;;
    wait)
        if [[ -n "${CI_REQUEST_PATH:-}" ]]; then
            run_trusted_python wait-gitcode --request "$CI_REQUEST_PATH"
        else
            run_trusted_python wait-gitcode
        fi
        ;;
    *) exit 2 ;;
esac
