#!/bin/bash
# tuned/smoke_test.sh <variant> — check the PACKAGED wheel as a consumer gets it (after package.sh, before release.sh):
# sidecar, --no-deps install, build-info stamp read back, ops_check.py; then reinstall the unstamped wheel. Writes
# tuned/build/<cuda-tag>/releases/SMOKE_RESULTS_<variant>.log.
#
#   CUDA_TAG=cu134 bash tuned/smoke_test.sh gb10
set -uo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/smoke_test.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}" || exit 1
# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1
INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
[[ -f "${INFO}" ]] || { echo "ERROR: ${INFO} not found; run tuned/package.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
info() { sed -n "s/^$1=//p" "${INFO}"; }
WHEEL="${GPU_TUNED_DIST_DIR}/$(info wheel)"
PY="${GPU_TUNED_VENV_DIR}/bin/python"
LOG="${GPU_TUNED_RELEASES_DIR}/SMOKE_RESULTS_${GPU_TUNED_VARIANT}.log"
mkdir -p "${GPU_TUNED_RELEASES_DIR}"; rm -f "${LOG}"
export CUDA_VISIBLE_DEVICES="${GPU_TUNED_TEST_GPUS:-0}"

smoke() {
    local fails=0 site so
    echo "torchvision tuned smoke test -- $(info release_tag) variant=${GPU_TUNED_VARIANT} ${CUDA_TAG}"
    echo "wheel:   $(basename "${WHEEL}") sha256 $(sha256sum "${WHEEL}" | awk '{print $1}')"
    gpu_tuned_verify_sha256_sidecar "${WHEEL}" && echo "  ok:   sidecar verifies" || { echo "  FAIL: sidecar"; fails=$((fails + 1)); }
    "${PY}" -m pip install --quiet --no-deps --force-reinstall "${WHEEL}" && echo "  ok:   packaged wheel installed" || { echo "  FAIL: install"; fails=$((fails + 1)); }
    site="$(cd "${GPU_TUNED_BUILD_ROOT}" && "${PY}" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    while IFS= read -r so; do
        gpu_tuned_so_has_device_code "${so}" || continue
        if gpu_tuned_verify_build_info_json "${so}" "release=$(info version)" "variant=${GPU_TUNED_VARIANT}" "cuda.tag=${CUDA_TAG}" "fork.commit=$(info built_commit)" >/dev/null; then
            echo "  ok:   stamp: ${so#"${site}"/}"
        else echo "  FAIL: stamp: ${so#"${site}"/}"; fails=$((fails + 1)); fi
    done < <(find "${site}/torchvision" -name '*.so*' -type f)
    (cd "${GPU_TUNED_BUILD_ROOT}" && "${PY}" -I "${REPO_ROOT}/tuned/tests/ops_check.py") && echo "  ok:   ops_check.py" || { echo "  FAIL: ops_check.py"; fails=$((fails + 1)); }
    "${PY}" -m pip install --quiet --no-deps --force-reinstall "${GPU_TUNED_WHEEL_DIR}/$(info wheel)" || { echo "  FAIL: reinstall unstamped"; fails=$((fails + 1)); }
    if [[ "${fails}" -eq 0 ]]; then echo "=== Smoke test summary: passed ==="; else echo "=== Smoke test summary: FAILED (${fails}) ==="; fi
}
smoke 2>&1 | tee "${LOG}"
grep -q '^=== Smoke test summary: passed ===$' "${LOG}"
