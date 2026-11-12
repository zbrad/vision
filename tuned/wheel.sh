#!/bin/bash
# tuned/wheel.sh <variant> — make the unstamped torchvision wheel for one GPU variant and one CUDA toolkit, into
# tuned/build/<cuda-tag>/wheel/, and record the release label and build commit (written last). Run by tuned/build.sh,
# which installs the build venv first. It never tests, packages or publishes (package.sh stamps a copy, H3).
#
# The wheel's version is version.txt plus +<variant>.cu<cuda>.<label> (BUILD_VERSION, read by setup.py). CUDA ops are
# built for TORCH_CUDA_ARCH_LIST (env.sh: one arch, no PTX). The image codecs (libpng, libjpeg, libwebp, nvjpeg) are not
# built: they would bundle third-party libraries, upstream deprecates them in favour of TorchCodec, and the consumer
# (zbrad/sglang) needs only transforms and ops. torchvision.io's decoders are therefore unavailable in this wheel.
set -euo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/wheel.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"
[[ -d "${GPU_TUNED_VENV_DIR}" ]] || { echo "ERROR: ${GPU_TUNED_VENV_DIR} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
gpu_tuned_verify_venv "${GPU_TUNED_VENV_DIR}" "${REPO_ROOT}"
# shellcheck source=/dev/null
source "${GPU_TUNED_VENV_DIR}/bin/activate"

LOCAL_VERSION="$(gpu_tuned_build_local_version "${GPU_TUNED_VARIANT}" "${REPO_ROOT}")" || exit 1
[[ "${LOCAL_VERSION}" == *".cu${CUDA_VERSION_COMPACT}."* ]] || { echo "ERROR: label ${LOCAL_VERSION} disagrees with ${CUDA_TAG}." >&2; exit 1; }
LABEL="${LOCAL_VERSION#*.cu${CUDA_VERSION_COMPACT}.}"
PUBLIC="$(head -1 version.txt | tr -d '[:space:]')"
export BUILD_VERSION="${PUBLIC}+${LOCAL_VERSION}"
export FORCE_CUDA=1 TORCHVISION_USE_PNG=0 TORCHVISION_USE_JPEG=0 TORCHVISION_USE_WEBP=0 TORCHVISION_USE_NVJPEG=0
echo "Version: ${BUILD_VERSION}; TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}; MAX_JOBS=${MAX_JOBS}"

rm -f "${GPU_TUNED_BUILD_ROOT}/build-commit" "${GPU_TUNED_BUILD_ROOT}/release-label"
mkdir -p "${GPU_TUNED_WHEEL_DIR}" "${GPU_TUNED_CMAKE_DIR}"
rm -f "${GPU_TUNED_WHEEL_DIR}"/torchvision-*.whl
# --build-base keeps setuptools' build tree out of the source tree (C6); upstream's .gitignore covers build/ anyway.
python3 -m build --wheel --no-isolation --skip-dependency-check --outdir "${GPU_TUNED_WHEEL_DIR}" \
    --config-setting="--build-option=build --build-base=${GPU_TUNED_CMAKE_DIR}/setuptools"
WHEEL="$(ls "${GPU_TUNED_WHEEL_DIR}"/torchvision-*.whl 2>/dev/null | head -1)"
[[ -n "${WHEEL}" ]] || { echo "ERROR: no torchvision wheel in ${GPU_TUNED_WHEEL_DIR}" >&2; exit 1; }
VERSION="$(gpu_tuned_wheel_version "${WHEEL}" torchvision)" || exit 1
[[ "${VERSION}" == "${BUILD_VERSION}" ]] || { echo "ERROR: ${WHEEL##*/} is version ${VERSION}, not ${BUILD_VERSION}." >&2; exit 1; }
gpu_tuned_check_wheel_label "${WHEEL}"

# Gates on the built wheel: device code is sm_<arch> only with no PTX, and nothing NEEDs a stock torch name.
UNPACK="$(mktemp -d)"; trap 'rm -rf "${UNPACK}"' EXIT
python3 -m zipfile -e "${WHEEL}" "${UNPACK}"
STOCK_NEEDED_RE='^lib(c10|c10_cuda|torch|torch_cpu|torch_cuda|torch_cuda_linalg|torch_python|torch_global_deps|caffe2_nvrtc|shm)\.so(\.[0-9]+)*$'
DEV=0
while IFS= read -r so; do
    stock="$(readelf -d "${so}" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | grep -E "${STOCK_NEEDED_RE}" || true)"
    [[ -z "${stock}" ]] || { echo "ERROR: ${so#"${UNPACK}"/} NEEDs stock torch libraries: $(echo ${stock})" >&2; exit 1; }
    gpu_tuned_so_has_device_code "${so}" || continue
    DEV=$((DEV + 1))
    gpu_tuned_verify_arch "${so}" "${GPU_TUNED_CUDA_ARCH}" || exit 1
    ptx="$(cuobjdump --list-ptx "${so}" 2>&1)" || { echo "ERROR: cuobjdump --list-ptx failed on ${so#"${UNPACK}"/}: ${ptx}" >&2; exit 1; }
    [[ -z "$(printf '%s\n' "${ptx}" | grep -E '^PTX file +[0-9]+:' || true)" ]] || { echo "ERROR: ${so#"${UNPACK}"/} embeds PTX." >&2; exit 1; }
done < <(find "${UNPACK}" -name '*.so*' -type f)
[[ "${DEV}" -gt 0 ]] || { echo "ERROR: no shared object with device code in ${WHEEL##*/} (FORCE_CUDA not applied?)." >&2; exit 1; }
STRAY="$(python3 -c 'import sys, zipfile; print(sum(n.startswith("build/") for n in zipfile.ZipFile(sys.argv[1]).namelist()))' "${WHEEL}")"
[[ "${STRAY}" -eq 0 ]] || { echo "ERROR: ${WHEEL##*/} contains build/ entries." >&2; exit 1; }
echo "OK: ${DEV} device-code shared object(s), sm_${GPU_TUNED_CUDA_ARCH} only, no PTX; no stock torch NEEDED"

BUILD_COMMIT="$(git rev-parse HEAD)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || BUILD_COMMIT="${BUILD_COMMIT}-dirty"
printf '%s\n' "${LABEL}" > "${GPU_TUNED_BUILD_ROOT}/release-label"
printf '%s\n' "${BUILD_COMMIT}" > "${GPU_TUNED_BUILD_ROOT}/build-commit"
echo "Wheel: ${WHEEL} ($(du -sh "${WHEEL}" | awk '{print $1}')); label ${LABEL}; build commit ${BUILD_COMMIT}"
