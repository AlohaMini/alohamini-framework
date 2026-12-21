"""Client for SAM3 services using the Fast-RUA RGB image and PNG mask protocol."""

import base64
import hashlib
import io
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

import httpx
import numpy as np
from PIL import Image


class Sam3Error(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


@dataclass
class Segment:
    mask: np.ndarray
    score: float


def image_id(rgb):
    """Both peers hash dimensions and RGB bytes to share cached images."""
    h, w = rgb.shape[:2]
    digest = hashlib.sha256(f"{h}x{w}:".encode())
    digest.update(np.ascontiguousarray(rgb))
    return digest.hexdigest()


def _decode_mask(item, shape):
    try:
        score = float(item["score"])
        if not math.isfinite(score):
            raise ValueError("Non-finite mask score")
        blob = base64.b64decode(item["png_b64"], validate=True)
        with Image.open(io.BytesIO(blob), formats=["PNG"]) as image:
            if image.size != shape[::-1]:
                raise ValueError(f"Mask size {image.size} differs from input {shape[::-1]}")
            return Segment(np.asarray(image.convert("L")) > 0, score)
    except (KeyError, TypeError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise Sam3Error(f"Invalid SAM3 mask: {exc}") from exc


class Sam3Client:
    """Reuse image embeddings across prompts. Do not route camera traffic through proxies."""

    def __init__(self, url):
        base = httpx.URL(url)
        if base.scheme not in ("http", "https") or not base.host or base.query or base.fragment:
            raise ValueError("Expected an HTTP(S) base URL for SAM3")
        self._http = httpx.Client(base_url=base, timeout=30.0, trust_env=False)
        self._images = OrderedDict()

    def close(self):
        self._images.clear()
        self._http.close()

    def health(self):
        return self._request("health")

    def _request(self, route, body=None):
        for attempt in range(2):
            try:
                response = self._http.request("GET" if body is None else "POST", route, json=body)
            except httpx.TransportError as exc:
                if attempt or isinstance(exc, httpx.TimeoutException):
                    raise Sam3Error(f"SAM3 {route} unavailable: {exc}") from exc
                time.sleep(0.2)
                continue
            if (
                response.status_code == 503
                and not attempt
                and "out of memory" in response.text.lower()
            ):
                time.sleep(1.0)
                continue
            try:
                data = response.json()
            except (json.JSONDecodeError, UnicodeError) as exc:
                raise Sam3Error(f"Invalid SAM3 {route} response", response.status_code) from exc
            if not isinstance(data, dict):
                raise Sam3Error(f"Expected JSON object from SAM3 {route}", response.status_code)
            if response.status_code != 200:
                raise Sam3Error(
                    str(data.get("error", response.reason_phrase)), response.status_code
                )
            return data

    def segment(self, rgb, *, text=None, points=None, labels=None, box=None):
        rgb = np.ascontiguousarray(rgb)
        key = image_id(rgb)
        prompt = {"image_id": key}
        if text is not None:
            prompt["text"] = text
        if points is not None:
            prompt["points"] = np.asarray(points).tolist()
        if labels is not None:
            prompt["labels"] = np.asarray(labels).tolist()
        if box is not None:
            prompt["box"] = np.asarray(box).tolist()

        for attempt in range(2):
            if key not in self._images:
                upload = {"shape": rgb.shape[:2], "rgb_b64": base64.b64encode(rgb).decode("ascii")}
                if self._request("image", upload).get("image_id") != key:
                    raise Sam3Error("SAM3 returned an incorrect image ID")
                self._images[key] = None
                if len(self._images) > 64:
                    self._images.popitem(last=False)
            self._images.move_to_end(key)
            try:
                data = self._request("segment", prompt)
                break
            except Sam3Error as exc:
                if attempt or exc.status != 404 or str(exc) != "unknown image":
                    raise
                self._images.pop(key)
        masks = data.get("masks")
        if not isinstance(masks, list):
            raise Sam3Error("Missing SAM3 masks")
        return [_decode_mask(item, rgb.shape[:2]) for item in masks]
