#!/bin/bash
# tuned/package.sh <variant> — package the wheel tuned/build.sh made and tuned/full_test.sh tested: stamp a STAGED copy
# (H7: every device-code shared object gets the JSON build info), repack, write the sha256 sidecar, package-info.txt
# (last, H2) and, if none is tracked yet, DRAFT release notes. It never builds, tests, tags or publishes (B3).
#
#   CUDA_TAG=cu134 bash tuned/package.sh gb10
set -euo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/package.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"
gpu_tuned_verify_venv "${GPU_TUNED_VENV_DIR}" "${REPO_ROOT}"
gpu_tuned_check_venv_setuptools "${GPU_TUNED_VENV_DIR}" || exit 1
# shellcheck source=/dev/null
source "${GPU_TUNED_VENV_DIR}/bin/activate"

BUILT="$(ls "${GPU_TUNED_WHEEL_DIR}"/torchvision-*.whl 2>/dev/null | head -1)"
[[ -n "${BUILT}" ]] || { echo "ERROR: no wheel in ${GPU_TUNED_WHEEL_DIR}." >&2; exit 1; }
LABEL="$(cat "${GPU_TUNED_BUILD_ROOT}/release-label" 2>/dev/null || true)"
BUILD_COMMIT="$(cat "${GPU_TUNED_BUILD_ROOT}/build-commit" 2>/dev/null || true)"
[[ -n "${LABEL}" && -n "${BUILD_COMMIT}" && "${BUILD_COMMIT}" != *-dirty ]] || { echo "ERROR: release-label/build-commit missing, or a dirty build." >&2; exit 1; }
BUILT_NAME="$(basename "${BUILT}")"
VERSION="$(gpu_tuned_wheel_version "${BUILT}" torchvision)"
[[ "${VERSION}" == *"+${GPU_TUNED_VARIANT}.cu${CUDA_VERSION_COMPACT}.${LABEL}" ]] || { echo "ERROR: ${BUILT_NAME} does not carry label ${LABEL}." >&2; exit 1; }
gpu_tuned_check_wheel_label "${BUILT}"
BASE_VERSION="${VERSION%%+*}"
RELEASE_TAG="v${VERSION}"
gpu_tuned_check_release_tag "${RELEASE_TAG}"
git cat-file -e "${BUILD_COMMIT}^{commit}" 2>/dev/null || { echo "ERROR: build commit ${BUILD_COMMIT} is not in this checkout." >&2; exit 1; }
STALE_SRC="$(git diff --name-only "${BUILD_COMMIT}" HEAD -- . ':!tuned' | head -5)"
[[ -z "${STALE_SRC}" ]] || { echo "ERROR: source outside tuned/ changed since ${BUILD_COMMIT}: ${STALE_SRC}" >&2; exit 1; }
TEST_LOG="${GPU_TUNED_RELEASES_DIR}/TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
grep -q '^=== Full test suite summary: gates + ops check passed ===$' "${TEST_LOG}" 2>/dev/null || { echo "ERROR: ${TEST_LOG} does not show a passing run." >&2; exit 1; }
[[ "${BUILT}" -nt "${TEST_LOG}" ]] && { echo "ERROR: ${BUILT_NAME} is newer than the test log." >&2; exit 1; }
TESTED_SHA="$(sed -n 's/^wheel:.*sha256 //p' "${TEST_LOG}" | head -1)"
[[ "${TESTED_SHA}" == "$(sha256sum "${BUILT}" | awk '{print $1}')" ]] || { echo "ERROR: the test log tested a different wheel." >&2; exit 1; }
TESTED_COMMIT="$(sed -n 's/^commit: *//p' "${TEST_LOG}" | head -1)"

mkdir -p "${GPU_TUNED_DIST_DIR}"
rm -f "${GPU_TUNED_DIST_DIR}/package-info.txt" "${GPU_TUNED_DIST_DIR}"/torchvision-*.whl*
STAGE="$(mktemp -d)"; trap 'rm -rf "${STAGE}"' EXIT
python3 -m wheel unpack "${BUILT}" --dest "${STAGE}"
UNPACKED="$(find "${STAGE}" -maxdepth 1 -mindepth 1 -type d)"
STAMPED=0
while IFS= read -r so; do
    gpu_tuned_so_has_device_code "${so}" || continue
    gpu_tuned_verify_arch "${so}" "${GPU_TUNED_CUDA_ARCH}" || exit 1
    [[ -z "$(cuobjdump --list-ptx "${so}" 2>&1 | grep -E '^PTX file +[0-9]+:' || true)" ]] || { echo "ERROR: ${so#"${STAGE}"/} embeds PTX." >&2; exit 1; }
    gpu_tuned_stamp_lib_json "${so}" torchvision "${VERSION}" "" \
        "upstream.declared_version=${BASE_VERSION}" "fork.commit=${BUILD_COMMIT}" "fork.dirty:bool=false" \
        || { echo "ERROR: could not stamp ${so#"${STAGE}"/}." >&2; exit 1; }
    STAMPED=$((STAMPED + 1))
done < <(find "${UNPACKED}" -name '*.so*' -type f)
[[ "${STAMPED}" -gt 0 ]] || { echo "ERROR: nothing to stamp in ${BUILT_NAME}." >&2; exit 1; }
python3 -m wheel pack "${UNPACKED}" --dest-dir "${GPU_TUNED_DIST_DIR}"
WHEEL="${GPU_TUNED_DIST_DIR}/${BUILT_NAME}"
[[ -f "${WHEEL}" ]] || { echo "ERROR: repacked wheel is not ${BUILT_NAME}." >&2; exit 1; }
gpu_tuned_write_sha256_sidecar "${WHEEL}" >/dev/null
WHEEL_SHA="$(awk '{print $1}' "${WHEEL}.sha256")"
gpu_tuned_audit_deps "${WHEEL}" "${GPU_TUNED_BUILD_ROOT}/dependency-audit.log" || { echo "ERROR: dependency audit failed." >&2; exit 1; }

NOTES="tuned/releases/RELEASE_NOTES_${RELEASE_TAG#v}.md"
if [[ ! -f "${NOTES}" ]]; then
    mkdir -p tuned/releases
    {
        echo "<!-- DRAFT — not yet published: review every line, then delete this banner and commit. -->"
        echo "# torchvision ${BASE_VERSION} — ${GPU_TUNED_VARIANT} ${CUDA_TAG} (${RELEASE_TAG#v})"
        echo ""
        echo "torchvision built against the zbrad/pytorch tuned torch for ${GPU_TUNED_HW_LABEL} (TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}, SASS only), CUDA ${CUDA_VER}."
        echo "Its extension links the -tuned torch libraries; the stock wheel's libc10.so/libtorch*.so do not exist in the tuned torch."
        echo "Image codecs are not built (libpng, libjpeg, libwebp, nvjpeg): torchvision.io decoders are unavailable."
        echo ""
        echo "- Release label: ${LABEL}; built from ${BUILD_COMMIT} (upstream tag ${GPU_TUNED_UPSTREAM_REF}); tested at ${TESTED_COMMIT}"
        echo "- Wheel sha256: ${WHEEL_SHA}"
        echo ""
        echo "## Tests"
        echo ""
        echo "Scope: $(sed -n 's/^scope: *//p' "${TEST_LOG}" | head -1)"
        echo "Skips by design: $(sed -n 's/^skips by design: *//p' "${TEST_LOG}" | head -1)"
        echo "Result: $(grep '^=== Full test suite summary' "${TEST_LOG}" | tail -1)"
        echo ""
        echo "## Install (after the tuned torch)"
        echo ""
        echo '```'
        echo "pip install --no-deps \"https://github.com/zbrad/vision/releases/download/$(echo "${RELEASE_TAG}" | sed 's/+/%2B/g')/${BUILT_NAME}\""
        echo '```'
    } > "${NOTES}"
    echo "Wrote DRAFT release notes: ${NOTES}"
fi

cat > "${GPU_TUNED_DIST_DIR}/package-info.txt" <<INFO
release_tag=${RELEASE_TAG}
wheel=${BUILT_NAME}
version=${VERSION}
upstream_version=${BASE_VERSION}
label=${LABEL}
commit=$(git rev-parse HEAD)
built_commit=${BUILD_COMMIT}
tested_commit=${TESTED_COMMIT}
cuda_tag=${CUDA_TAG}
variant=${GPU_TUNED_VARIANT}
sha256=${WHEEL_SHA}
INFO
echo "Packaged (not published): ${WHEEL} (${RELEASE_TAG}); ${STAMPED} shared object(s) stamped"
