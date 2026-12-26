#!/bin/bash
# tuned/build.sh <variant> — build the tuned torchvision wheel for one GPU variant (gb10) and one CUDA toolkit. It
# creates the toolkit's build venv (tuned/build/<cuda-tag>/venv) with the pinned zbrad/pytorch wheel, then makes the
# unstamped wheel with tuned/wheel.sh. Nothing is installed into the user site or ~/.local.
#
#   CUDA_TAG=cu134 bash tuned/build.sh gb10
#
# Stage order (tuned-common docs/ARCHITECTURE.md B3): build.sh -> full_test.sh -> package.sh -> smoke_test.sh ->
# (review and commit the release notes) -> release.sh -> publish.sh.
set -euo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/build.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"

VENV_DIR="${GPU_TUNED_VENV_DIR}"
gpu_tuned_setup_build_venv "${VENV_DIR}" "${REPO_ROOT}" || exit 1

echo "=========================================="
echo "Building torchvision for ${GPU_TUNED_HW_LABEL}"
echo "=========================================="
echo "Toolkit:   ${CUDA_TAG} (${CUDA_HOME})"
echo "Venv:      ${VENV_DIR}"
echo "Python:    $(python3 --version)"

echo "Installing build-time requirements..."
pip install build wheel ninja
echo "Installing the tuned torch (${GPU_TUNED_TORCH_WHEEL_URL##*/})"
pip install "torch @ ${GPU_TUNED_TORCH_WHEEL_URL}"
TORCH_VERSION="$(python3 -c 'import torch; print(torch.__version__)')"
gpu_tuned_protect_torch_pin "${VENV_DIR}" "${TORCH_VERSION}" || exit 1
TORCH_CUDA_SO="$(python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cuda-tuned.so"))')"
gpu_tuned_verify_build_info_json "${TORCH_CUDA_SO}" "variant=${GPU_TUNED_VARIANT}" "package=torch" || exit 1
echo "Installing torchvision's runtime requirements (numpy, pillow) for the tests"
pip install numpy "pillow>=5.3.0,!=8.3.*"
gpu_tuned_install_setuptools || exit 1
gpu_tuned_check_zbrad_builds "${VENV_DIR}" "${GPU_TUNED_VARIANT}" <(echo "torch @ ${GPU_TUNED_TORCH_WHEEL_URL}") || exit 1

echo ""
bash "${REPO_ROOT}/tuned/wheel.sh" "${GPU_TUNED_VARIANT}"

echo ""
echo "Build complete (${GPU_TUNED_HW_LABEL}). Label: $(cat "${GPU_TUNED_BUILD_ROOT}/release-label"); build commit: $(cat "${GPU_TUNED_BUILD_ROOT}/build-commit")"
echo "Next: CUDA_TAG=${CUDA_TAG} bash tuned/full_test.sh ${GPU_TUNED_VARIANT}"
