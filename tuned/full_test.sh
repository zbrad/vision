#!/bin/bash
# tuned/full_test.sh <variant> — test the wheel tuned/build.sh made (one variant, one toolkit) and write
# tuned/build/<cuda-tag>/releases/TEST_RESULTS_<variant>.log. The unstamped wheel is installed --no-deps into the build
# venv and every test runs from the toolkit tree, never the source tree.
#
#   CUDA_TAG=cu134 bash tuned/full_test.sh gb10
#
# Scope (recorded in compliance.conf, G3): gates (label, build commit, H6, loads from the wheel, sm_<arch> only with no
# PTX, no stock torch NEEDED, toolkit libraries resolve) and tuned/tests/ops_check.py (nms and roi_align on CUDA against
# CPU, a CUDA transform). Upstream's test/ suite is not run. The log ends with
# "=== Full test suite summary: gates + ops check passed ===" only when everything passed; release.sh greps for it.
set -uo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/full_test.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}" || exit 1
# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1

WHEEL="$(ls "${GPU_TUNED_WHEEL_DIR}"/torchvision-*.whl 2>/dev/null | head -1)"
[[ -n "${WHEEL}" ]] || { echo "ERROR: no wheel in ${GPU_TUNED_WHEEL_DIR}; run tuned/build.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
BUILD_COMMIT="$(cat "${GPU_TUNED_BUILD_ROOT}/build-commit" 2>/dev/null || true)"
LABEL="$(cat "${GPU_TUNED_BUILD_ROOT}/release-label" 2>/dev/null || true)"
[[ -n "${BUILD_COMMIT}" && -n "${LABEL}" ]] || { echo "ERROR: build-commit or release-label missing: the last build did not finish." >&2; exit 1; }
[[ "$(basename "${WHEEL}")" == *"+${GPU_TUNED_VARIANT}.cu${CUDA_VERSION_COMPACT}.${LABEL}-"* ]] || { echo "ERROR: $(basename "${WHEEL}") does not carry label ${LABEL}." >&2; exit 1; }
[[ "${BUILD_COMMIT}" != *-dirty ]] || { echo "ERROR: the build was made from a dirty tree (${BUILD_COMMIT})." >&2; exit 1; }
git cat-file -e "${BUILD_COMMIT}^{commit}" 2>/dev/null || { echo "ERROR: build commit ${BUILD_COMMIT} is not in this checkout." >&2; exit 1; }
STALE_SRC="$(git diff --name-only "${BUILD_COMMIT}" HEAD -- . ':!tuned' | head -5)"
[[ -z "${STALE_SRC}" ]] || { echo "ERROR: source outside tuned/ changed since ${BUILD_COMMIT}: ${STALE_SRC}" >&2; exit 1; }

PY="${GPU_TUNED_VENV_DIR}/bin/python"
mkdir -p "${GPU_TUNED_RELEASES_DIR}"
RESULTS_FILE="${GPU_TUNED_RELEASES_DIR}/TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
rm -f "${RESULTS_FILE}"
export CUDA_VISIBLE_DEVICES="${GPU_TUNED_TEST_GPUS:-0}"
"${PY}" -m pip install --quiet --no-deps --force-reinstall "${WHEEL}" || { echo "ERROR: pip could not install the wheel." >&2; exit 1; }
SITE_DIR="$(cd "${GPU_TUNED_BUILD_ROOT}" && "${PY}" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
{
    echo "torchvision tuned test run -- variant=${GPU_TUNED_VARIANT} cuda=${CUDA_VER} (${CUDA_TAG})"
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit:  $(git rev-parse HEAD)"
    echo "build:   ${BUILD_COMMIT} (label ${LABEL})"
    echo "wheel:   $(basename "${WHEEL}") sha256 $(sha256sum "${WHEEL}" | awk '{print $1}')"
    echo "torch:   $(cd "${GPU_TUNED_BUILD_ROOT}" && "${PY}" -I -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no device")' 2>&1 | tail -1)"
    echo "scope:   gates; tuned/tests/ops_check.py (nms, roi_align on CUDA vs CPU; CUDA transform)"
    echo "skips by design: upstream's test/ suite (G3); image codecs are not built (torchvision.io decoders unavailable)"
    echo ""
} > "${RESULTS_FILE}"

STOCK_NEEDED_RE='^lib(c10|c10_cuda|torch|torch_cpu|torch_cuda|torch_cuda_linalg|torch_python|torch_global_deps|caffe2_nvrtc|shm)\.so(\.[0-9]+)*$'
gate_checks() {
    local rc=0 so loaded stock
    loaded="$(cd "${GPU_TUNED_BUILD_ROOT}" && "${PY}" -I -c 'import torchvision; print(torchvision.__file__)' 2>&1)" || { echo "  FAIL: import torchvision: ${loaded}"; return 1; }
    if [[ "${loaded}" == "${SITE_DIR}/"* ]]; then echo "  ok:   torchvision is the wheel's: ${loaded}"; else echo "  FAIL: torchvision loads from ${loaded}"; rc=1; fi
    while IFS= read -r so; do
        stock="$(readelf -d "${so}" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | grep -E "${STOCK_NEEDED_RE}" || true)"
        [[ -z "${stock}" ]] || { echo "  FAIL: ${so#"${SITE_DIR}"/} NEEDs stock torch names: $(echo ${stock})"; rc=1; }
        gpu_tuned_so_has_device_code "${so}" || continue
        gpu_tuned_verify_arch "${so}" "${GPU_TUNED_CUDA_ARCH}" || rc=1
        [[ -z "$(cuobjdump --list-ptx "${so}" 2>&1 | grep -E '^PTX file +[0-9]+:' || true)" ]] || { echo "  FAIL: ${so#"${SITE_DIR}"/} embeds PTX"; rc=1; }
        gpu_tuned_verify_toolkit_libs "${so}" || rc=1
    done < <(find "${SITE_DIR}/torchvision" -name '*.so*' -type f)
    return "${rc}"
}
logrun() { "$@" 2>&1 | tee -a "${RESULTS_FILE}"; return "${PIPESTATUS[0]}"; }

STATUS=0
echo "=== gates ===" | tee -a "${RESULTS_FILE}"
logrun gate_checks || STATUS=1
echo "=== tuned/tests/ops_check.py ===" | tee -a "${RESULTS_FILE}"
(cd "${GPU_TUNED_BUILD_ROOT}" && "${PY}" -I "${REPO_ROOT}/tuned/tests/ops_check.py") 2>&1 | tee -a "${RESULTS_FILE}"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { STATUS=1; echo "ops_check.py FAILED" | tee -a "${RESULTS_FILE}"; }
echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "${RESULTS_FILE}"
if [[ "${STATUS}" -eq 0 ]]; then echo "=== Full test suite summary: gates + ops check passed ===" | tee -a "${RESULTS_FILE}"
else echo "=== Full test suite summary: FAILED (see above) ===" | tee -a "${RESULTS_FILE}"; fi
echo "Results written to ${RESULTS_FILE}"
exit "${STATUS}"
