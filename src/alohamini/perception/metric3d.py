"""Metric3D v2 ViT-Large on rectified RGB. Depth is optical Z in metres."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

_MEAN = (123.675, 116.28, 103.53)
_STD = (58.395, 57.12, 57.375)


def depth_canvas(width):
    """Return the height and padding for the reference 4:3 crop."""
    if width not in (384, 518):
        raise ValueError("Expected Metric3D width 384 or 518")
    height = round(width * 3 / 4)
    canvas_h = math.ceil(height / 28) * 28
    canvas_w = round(canvas_h * 16 / 9 / 28) * 28
    top, left = (canvas_h - height) // 2, (canvas_w - width) // 2
    return height, (top, canvas_h - height - top, left, canvas_w - width - left)


def mask_depth_padding(depth, width):
    """Exclude the interpolation halo, scaled from the 640x480 reference grid."""
    if width not in (384, 518):
        raise ValueError("Expected Metric3D width 384 or 518")
    height, cols = depth.shape
    margin = math.ceil(cols * (24 if width == 384 else 12) / 640)
    depth[:, :margin] = depth[:, -margin:] = np.nan
    if width == 384:
        rows = math.ceil(height * 12 / 480)
        depth[:rows, :] = depth[-rows:, :] = np.nan


class Metric3D:
    """CUDA inference for one rectified RGB image and its horizontal focal length."""

    def __init__(self, root: Path, width=384):
        import torch

        depth_canvas(width)
        self.width = width
        root = Path(root).expanduser()
        source = root / "processor/Metric3D"
        weights = root / "weights/Metric3D/metric_depth_vit_large_800k.pth"
        for path in (source / "hubconf.py", weights):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Metric3D file: {path}")
        if not torch.cuda.is_available():
            raise RuntimeError("Metric3D requires a CUDA-enabled PyTorch environment and GPU")
        sys.path.insert(0, str(source))
        try:
            from hubconf import metric3d_vit_large

            model = metric3d_vit_large(pretrain=False)
        finally:
            sys.path.remove(str(source))
        state = torch.load(weights, map_location="cpu", weights_only=True)
        missing, extra = model.load_state_dict(state["model_state_dict"], strict=False)
        if set(missing) - {"depth_model.encoder.mask_token"} or extra:
            raise ValueError("Unexpected Metric3D checkpoint keys")
        for layer in model.modules():
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                layer.half()
        self.model = model.cuda().eval()
        self.mean = torch.tensor(_MEAN, device="cuda")[None, :, None, None]
        self.std = torch.tensor(_STD, device="cuda")[None, :, None, None]

    def _predict(self, canvas):
        import torch

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            image = torch.from_numpy(canvas).permute(2, 0, 1)[None].cuda().float()
            depth = self.model.inference({"input": (image - self.mean) / self.std})[0]
            return depth[0, 0].float().cpu().numpy()

    def __call__(self, rgb, fx):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Expected a non-empty uint8 RGB image")
        if not math.isfinite(fx) or fx <= 0:
            raise ValueError("Expected a positive focal length in pixels")
        h, w = rgb.shape[:2]
        height, (top, bottom, left, right) = depth_canvas(self.width)
        # Preserve aspect ratio inside the same model canvas as the 4:3 VLN cameras.
        scale = min(self.width / w, (self.width * 0.75) / h)
        rw, rh = round(w * scale), min(height, round(h * scale))
        if min(rw, rh) < 1:
            raise ValueError("Invalid image aspect ratio")
        dx, dy = self.width - rw, height - rh
        left, right = left + dx // 2, right + dx - dx // 2
        top, bottom = top + dy // 2, bottom + dy - dy // 2
        small = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
        canvas = cv2.copyMakeBorder(
            small, top, bottom, left, right, cv2.BORDER_CONSTANT, value=_MEAN
        )
        pred = self._predict(canvas)[top : top + rh, left : left + rw]
        # Metric3D's canonical focal length is 1000 px, after resizing the input.
        depth = cv2.resize(pred * (float(fx) * rw / w / 1000), (w, h))
        mask_depth_padding(depth, self.width)
        return depth.astype("<f4", copy=False)
