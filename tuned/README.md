# Tuned builds of torchvision

torchvision built against the [zbrad/pytorch](https://github.com/zbrad/pytorch) tuned torch, for one GPU variant and
one CUDA toolkit, published as GitHub releases of this fork. The design is `docs/ARCHITECTURE.md` in
[zbrad/tuned-common](https://github.com/zbrad/tuned-common); scripts follow zbrad/vllm's and zbrad/sglang's `tuned/`.
Only `gb10` (DGX Spark, sm_121a) with `cu134` is set up. The branch `tuned-builds` starts at upstream tag `v0.29.2`.

**Why it exists:** torchvision 0.29 is ABI-stable against torch 2.14 and later, but the stock wheel's `_C_stable.so`
NEEDs `libc10.so`, `libtorch.so`, `libtorch_cpu.so` and `libtorch_cuda.so`. The tuned torch ships only `-tuned` names,
so the stock extension never loads and its ops are never registered (`operator torchvision::nms does not exist`).
Built here against the tuned torch, it links `libtorch_cpu-tuned.so` and `libtorch_cuda-tuned.so`.

## Flow

```
CUDA_TAG=cu134 bash tuned/build.sh gb10        # venv with the tuned torch, then the unstamped wheel (wheel.sh)
CUDA_TAG=cu134 bash tuned/full_test.sh gb10    # gates + tuned/tests/ops_check.py
CUDA_TAG=cu134 bash tuned/package.sh gb10      # stamp, sha256, package-info, DRAFT notes
CUDA_TAG=cu134 bash tuned/smoke_test.sh gb10   # the packaged wheel as a consumer gets it
# review tuned/releases/RELEASE_NOTES_<version>.md, remove the DRAFT banner, commit and push
CUDA_TAG=cu134 bash tuned/release.sh gb10      # gates; writes RELEASE_READY_gb10
CUDA_TAG=cu134 bash tuned/publish.sh gb10      # publishes what release.sh saw
```

## What is different from upstream's wheel

- **Version:** `0.29.2+gb10.cu134.<label>` (`BUILD_VERSION`).
- **CUDA code:** `TORCH_CUDA_ARCH_LIST=12.1a`, SASS only (no PTX); checked on every shared object, with no `NEEDED` stock
  torch name allowed (`wheel.sh`, `full_test.sh`).
- **No image codecs:** built with `TORCHVISION_USE_{PNG,JPEG,WEBP,NVJPEG}=0`, so `torchvision.io`'s decoders are not
  available (upstream deprecates them in favour of TorchCodec; the consumer, zbrad/sglang, needs only transforms and ops).
  No third-party library is bundled.
- **Dependencies:** unchanged (`numpy`, `torch>=2.14`, `pillow`). Install the tuned torch first; then `--no-deps`.

No upstream file is changed. Everything a build makes is in `tuned/build/<cuda-tag>/` (ignored by git).
