# torchvision 0.29.2 — gb10 cu134 (0.29.2+gb10.cu134.202612261327)

torchvision built against the zbrad/pytorch tuned torch for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a, SASS only), CUDA 13.4.
Its extension links the -tuned torch libraries; the stock wheel's libc10.so/libtorch*.so do not exist in the tuned torch.
Image codecs are not built (libpng, libjpeg, libwebp, nvjpeg): torchvision.io decoders are unavailable.

- Release label: 202612261327 (UTC build time, YYYYMMDDhhmm); built from 328c67488dc205fb8a5f6c92de0396bcee9942fe (upstream tag v0.29.2); tested at 328c67488dc205fb8a5f6c92de0396bcee9942fe
- Built and tested against torch 2.15.0+gb10.cu134.202612260544 (`tuned/repo.env`)
- Wheel sha256: 4fb1945146114c204acf8e6b4ee1b5334f0ec95b7d508e9a6e7a201f9b2ac80b

## Changes since 0.29.2+gb10.cu134.20261112.0

- **Rebuilt against torch 2.15.0+gb10.cu134.202612260544** (`328c67488d`; 20261112.0 was built against
  20261030.1). Same upstream source, tag v0.29.2 (still upstream's latest release). Built in a fresh venv.
- tuned-common vendored at `f392f08` with `tools/vendor.py` (`e1e0efe295`; `tuned/vendor.json` replaces the
  `sync-common.sh` record).
- `build.sh` runs `gpu_tuned_check_zbrad_builds` on the build venv, fatal (`2bab949b97`): every zbrad-published
  package there must be zbrad's build, torch at its `repo.env` pin. It passed.

## Tests

Scope: gates; tuned/tests/ops_check.py (nms, roi_align on CUDA vs CPU; CUDA transform)
Skips by design: upstream's test/ suite (G3); image codecs are not built (torchvision.io decoders unavailable)
Result: === Full test suite summary: gates + ops check passed ===

Smoke test of the packaged wheel passed (2026-12-26T13:28:26Z). The model-level check is vllm's acceptance test,
run in that repo against this wheel.

## Install (after the tuned torch)

```
pip install --no-deps "https://github.com/zbrad/vision/releases/download/v0.29.2%2Bgb10.cu134.202612261327/torchvision-0.29.2+gb10.cu134.202612261327-py3-none-linux_aarch64.whl"
```
