"""CUDA ops check for the tuned torchvision wheel (zbrad/vision tuned-builds).

  python -I tuned/tests/ops_check.py

Run from outside the source tree, so torchvision is the installed wheel. Checks that the compiled extension loaded
(torch.ops.torchvision.nms is registered: the stock wheel's is not, against the tuned torch), and that nms and
roi_align on the GPU agree with their CPU results, and that a transform runs on a CUDA tensor. Exit 0 only if all pass.
"""

import logging
import sys
from typing import List

import torch
import torchvision
from torch import Tensor
from torchvision import ops
from torchvision.transforms import functional as tvf

logger = logging.getLogger(__name__)


class ops_check:
    """Each check returns None on success or a failure message."""

    def __init__(self) -> None:
        self._dev = torch.device("cuda")
        gen = torch.Generator().manual_seed(0)
        xy = torch.rand(200, 2, generator=gen) * 100
        wh = torch.rand(200, 2, generator=gen) * 30 + 1
        self._boxes: Tensor = torch.cat([xy, xy + wh], dim=1)
        self._scores: Tensor = torch.rand(200, generator=gen)

    def check_registered(self) -> str | None:
        if not hasattr(torch.ops.torchvision, "nms"):
            return "torch.ops.torchvision.nms is not registered (the compiled extension did not load)"
        return None

    def check_nms(self) -> str | None:
        cpu = ops.nms(self._boxes, self._scores, 0.5)
        gpu = ops.nms(self._boxes.to(self._dev), self._scores.to(self._dev), 0.5).cpu()
        if not torch.equal(cpu, gpu):
            return f"nms differs: cpu kept {cpu.numel()}, cuda kept {gpu.numel()}"
        return None

    def check_roi_align(self) -> str | None:
        gen = torch.Generator().manual_seed(1)
        feat = torch.rand(2, 8, 32, 32, generator=gen)
        rois = torch.tensor([[0, 1.0, 1.0, 20.0, 20.0], [1, 4.0, 2.0, 30.0, 18.0]])
        cpu = ops.roi_align(feat, rois, output_size=(7, 7), spatial_scale=1.0, sampling_ratio=2)
        gpu = ops.roi_align(feat.to(self._dev), rois.to(self._dev), output_size=(7, 7), spatial_scale=1.0, sampling_ratio=2).cpu()
        if not torch.allclose(cpu, gpu, atol=1e-5):
            return f"roi_align differs: max abs diff {(cpu - gpu).abs().max().item():.3e}"
        return None

    def check_transform(self) -> str | None:
        img = torch.rand(3, 64, 48, device=self._dev)
        out = tvf.resize(img, [32, 24], antialias=True)
        if tuple(out.shape) != (3, 32, 24) or out.device.type != "cuda":
            return f"resize gave {tuple(out.shape)} on {out.device}"
        return None

    def run(self) -> int:
        logger.info("torchvision %s from %s; torch %s", torchvision.__version__, torchvision.__file__, torch.__version__)
        if not torch.cuda.is_available():
            logger.error("FAIL: no CUDA device")
            return 1
        failures: List[str] = []
        for name in ("check_registered", "check_nms", "check_roi_align", "check_transform"):
            why = getattr(self, name)()
            logger.info("%s %s%s", "ok:  " if why is None else "FAIL:", name, "" if why is None else f": {why}")
            if why is not None:
                failures.append(name)
        return 1 if failures else 0

    @classmethod
    def main(cls) -> int:
        logging.basicConfig(level=logging.INFO, format="ops_check: %(message)s", stream=sys.stderr)
        return cls().run()


if __name__ == "__main__":
    sys.exit(ops_check.main())
