"""Serve Metric3D locally. Optical depth in metres follows the input pixel grid."""

import math
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import numpy as np

from ._http import discard_upload

_MAX_PIXELS = 4096 * 2160


def _request(url, image, headers, timeout):
    request = urllib.request.Request(url, data=image.tobytes(), headers=headers)
    h, w = image.shape[:2]
    size = h * w * 4
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(size + 1)
    if len(payload) != size:
        raise ValueError("Depth response does not match the requested image size")
    return np.frombuffer(payload, "<f4").reshape(h, w)


def rectified_depth(url, camera, bgr, *, timeout=2):
    """VLN protocol. The service owns each configured rectified camera's intrinsics."""
    if bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8:
        raise ValueError("VLN requires a rectified 640x480 BGR image")
    return _request(f"{url.rstrip('/')}/rectified/{camera}", bgr, {}, timeout=timeout)


def _validate_image(width, height, fx):
    if min(width, height) < 1 or width * height > _MAX_PIXELS or not math.isfinite(fx) or fx <= 0:
        raise ValueError("Invalid image dimensions or focal length")


class Metric3DClient:
    """Request an estimated depth map using the current image's own rectified fx."""

    source = "metric3d"

    def __init__(self, url):
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Expected an HTTP(S) base URL for Metric3D")
        self.url = url.rstrip("/") + "/metric3d"

    def __call__(self, rgb, fx):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected a uint8 RGB image")
        h, w = rgb.shape[:2]
        _validate_image(w, h, fx)
        headers = {"X-Width": str(w), "X-Height": str(h), "X-Fx": str(float(fx))}
        return _request(self.url, rgb, headers, timeout=10)


def depth_server(infer, port, *, focals=None):
    """One inference at a time. Keep generic RGB requests off the VLN control server."""
    guard = threading.Lock()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metric3d")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _geometry(self):
            if focals is None and self.path == "/metric3d":
                w, h = int(self.headers["X-Width"]), int(self.headers["X-Height"])
                fx = float(self.headers["X-Fx"])
                _validate_image(w, h, fx)
                return w, h, fx
            camera = self.path.removeprefix("/rectified/")
            if focals and self.path == "/rectified/" + camera and camera in focals:
                return 640, 480, focals[camera]
            raise ValueError("Unknown depth request")

        def do_POST(self):
            try:
                w, h, fx = self._geometry()
                if self.headers.get("Content-Length") != str(w * h * 3):
                    raise ValueError("Invalid image size")
            except (ValueError, TypeError):
                self.send_error(400)
                return discard_upload(self, 3 * _MAX_PIXELS)
            if not guard.acquire(False):
                self.send_error(429)
                return discard_upload(self, 3 * _MAX_PIXELS)
            try:
                self.connection.settimeout(2)
                data = self.rfile.read(w * h * 3)
                if len(data) != w * h * 3:
                    self.send_error(400)
                    return
                rgb = np.frombuffer(data, np.uint8).reshape(h, w, 3)
                if focals is not None:
                    rgb = rgb[:, :, ::-1]
                try:
                    depth = worker.submit(infer, rgb, fx).result()
                except ValueError as exc:
                    self.send_error(400, str(exc))
                    return
                except RuntimeError:
                    self.send_error(500, "Depth inference failed")
                    return
                if depth.shape != (h, w):
                    self.send_error(500)
                    return
                payload = depth.astype("<f4", copy=False).tobytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            finally:
                guard.release()

    class Server(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            worker.shutdown(wait=True)

    return Server(("127.0.0.1", port), Handler)


def serve(args, *, focals=None):
    if not 0 <= args.port <= 65535:
        raise ValueError("Depth service port must be in [0, 65535]")
    if args.model != "metric3d":
        raise ValueError(f"Unsupported depth model: {args.model}")
    from .metric3d import Metric3D

    with depth_server(Metric3D(args.openvo, args.width), args.port, focals=focals) as server:
        print("Metric3D ready", args.width, server.server_address, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    import sys

    from .cli import main

    raise SystemExit(main(["depth", *sys.argv[1:]]))
