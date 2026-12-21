"""Serve SAM3 image segmentation on loopback with a bounded embedding cache."""

import base64
import io
import json
import math
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from PIL import Image

from ._http import discard_upload
from .projection import CameraView
from .sam3 import image_id
from .segmentation import mask_bounds, segmentation_prompt

_MAX_BODY = 65 * 1024**2


class Sam3:
    def __init__(self, checkpoint):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if not torch.cuda.is_available():
            raise RuntimeError("SAM3 segmentation requires a CUDA device")
        model = build_sam3_image_model(
            device="cuda",
            checkpoint_path=str(checkpoint),
            load_from_HF=False,
            enable_inst_interactivity=True,
        )
        self.processor = Sam3Processor(model, device="cuda", confidence_threshold=0.0)
        self.bf16 = torch.cuda.is_bf16_supported()

    def encode(self, rgb):
        import torch

        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16),
        ):
            return self.processor.set_image(Image.fromarray(rgb))

    def predict(self, state, *, text, points, labels, box, multimask):
        import torch

        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16),
        ):
            if text is not None:
                # Text prompts mutate both the state and its backbone output.
                query = dict(state, backbone_out=state["backbone_out"].copy())
                result = self.processor.set_text_prompt(text, state=query)
                return result["masks"][:, 0].cpu().numpy(), result["scores"].float().cpu().numpy()
            masks, scores, _ = self.processor.model.predict_inst(
                state,
                point_coords=None if points is None else np.asarray(points, np.float32),
                point_labels=None if labels is None else np.asarray(labels, np.int64),
                box=None if box is None else np.asarray(box, np.float32),
                multimask_output=multimask,
            )
            return masks, scores


def _picture(data):
    formats = {"rgb_b64", "png_b64", "jpeg_b64"}.intersection(data)
    if len(formats) != 1:
        raise ValueError("Expected one RGB, PNG or JPEG picture")
    field = formats.pop()
    raw = base64.b64decode(data[field], validate=True)
    if field == "rgb_b64":
        shape = data.get("shape")
        if not isinstance(shape, list) or len(shape) < 2 or shape[2:] not in ([], [3]):
            raise ValueError("Expected shape [height, width]")
        h, w = shape[:2]
        if type(h) is not int or type(w) is not int or not (8 <= min(w, h) <= max(w, h) <= 4096):
            raise ValueError("Invalid picture size")
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as image:
        if not (8 <= min(image.size) <= max(image.size) <= 4096):
            raise ValueError("Invalid picture size")
        return np.asarray(image.convert("RGB"))


def _segment(engine, view, state, data):
    prompt = segmentation_prompt(
        view,
        text=data.get("text"),
        points=data.get("points"),
        labels=data.get("labels"),
        box=data.get("box"),
    )
    points = prompt["points"]
    if len(prompt["text"] or "") > 300 or len(points or []) > 64:
        raise ValueError("SAM3 prompt exceeds 300 characters or 64 points")
    if points and prompt["box"] is None and not any(prompt["labels"]):
        raise ValueError("Expected a positive point or a box")
    kind = "+".join(k for k in ("text", "points", "box") if prompt[k] is not None)
    multi = data.get("multimask", kind == "points" and len(points) == 1)
    limit = data.get("max_masks", 8)
    threshold = data.get("min_score", 0.0)
    if not isinstance(multi, bool) or type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Expected boolean multimask and 1 to 64 masks")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Expected min_score between 0 and 1")

    masks, scores = engine.predict(state, **prompt, multimask=multi)
    h, w = view.rgb.shape[:2]
    scores = np.asarray(scores, dtype=float).reshape(-1)
    masks = np.asarray(masks).reshape(len(scores), h, w)
    outputs = []
    for index in np.argsort(-scores, kind="stable")[:limit]:
        score = float(scores[index])
        mask = masks[index] > 0
        if not math.isfinite(score) or score < threshold or not mask.any():
            continue
        _, area, box = mask_bounds(mask)
        buf = io.BytesIO()
        Image.fromarray(mask).save(buf, format="PNG")
        png = base64.b64encode(buf.getvalue()).decode("ascii")
        outputs.append(dict(png_b64=png, box=box, score=score, area=area))
    return dict(masks=outputs, kind=kind, h=h, w=w)


def sam3_server(engine, port=18300, *, cache_images=4):
    """Serialize inference and state updates on the service thread."""
    if cache_images < 1:
        raise ValueError("Cache at least one image")
    cache = OrderedDict()

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, *args):
            pass

        def _send(self, status, obj):
            payload = json.dumps(obj, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"error": "unknown route"})
            self._send(200, {"ok": True, "images_cached": len(cache)})

        def do_POST(self):
            if self.path not in ("/image", "/segment"):
                self._send(404, {"error": "unknown route"})
                return discard_upload(self, _MAX_BODY)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= _MAX_BODY:
                    raise ValueError("Invalid SAM3 request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/image":
                    rgb = _picture(data)
                    key = image_id(rgb)
                    cached = key in cache
                    if not cached:
                        if len(cache) >= cache_images:
                            cache.popitem(last=False)
                        cache[key] = CameraView(rgb), engine.encode(rgb)
                    cache.move_to_end(key)
                    h, w = rgb.shape[:2]
                    result = dict(image_id=key, h=h, w=w, cached=cached)
                else:
                    key = data.get("image_id")
                    if not isinstance(key, str) or not key:
                        raise ValueError("Expected a non-empty image_id")
                    if key not in cache:
                        return self._send(404, {"error": "unknown image"})
                    cache.move_to_end(key)
                    result = _segment(engine, *cache[key], data)
            except (
                ValueError,
                TypeError,
                OSError,
                OverflowError,
                Image.DecompressionBombError,
            ) as exc:
                return self._send(400, {"error": str(exc)})
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    cache.clear()
                    return self._send(503, {"error": "out of memory"})
                return self._send(500, {"error": "SAM3 inference failed"})
            self._send(200, result)

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(args):
    path = args.checkpoint.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint unavailable: {path}")
    if not 0 <= args.port <= 65535 or args.cache_images < 1:
        raise ValueError("Invalid port or image cache size")
    with sam3_server(Sam3(path), args.port, cache_images=args.cache_images) as server:
        print(f"SAM3 ready on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    import sys

    from .cli import main

    raise SystemExit(main(["sam3", *sys.argv[1:]]))
