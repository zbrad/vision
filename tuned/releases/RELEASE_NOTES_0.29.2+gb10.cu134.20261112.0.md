# torchvision 0.29.2 — gb10 cu134 (0.29.2+gb10.cu134.20261112.0)

torchvision built against the zbrad/pytorch tuned torch for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a, SASS only), CUDA 13.4.
Its extension links the -tuned torch libraries; the stock wheel's libc10.so/libtorch*.so do not exist in the tuned torch.
Image codecs are not built (libpng, libjpeg, libwebp, nvjpeg): torchvision.io decoders are unavailable.

- Release label: 20261112.0; built from bf869ccec2f50ba6b85caf94f568204f90db21b2 (upstream tag v0.29.2); tested at 493e92129b5a188e6f16c68f4e85d55fb8e6682c
- Wheel sha256: 904a71fbf661ff7229ab648683e4df7de4660f7306f46606bae5bd9a65ff5977

## Tests

Scope: gates; tuned/tests/ops_check.py (nms, roi_align on CUDA vs CPU; CUDA transform)
Skips by design: upstream's test/ suite (G3); image codecs are not built (torchvision.io decoders unavailable)
Result: === Full test suite summary: gates + ops check passed ===

## Install (after the tuned torch)

```
pip install --no-deps "https://github.com/zbrad/vision/releases/download/v0.29.2%2Bgb10.cu134.20261112.0/torchvision-0.29.2+gb10.cu134.20261112.0-py3-none-linux_aarch64.whl"
```
