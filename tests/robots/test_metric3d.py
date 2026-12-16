"""Metric3D geometry and the two distinct camera input contracts."""

from contextlib import contextmanager, nullcontext
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from alohamini import cli
from alohamini.navigation.perception import Perception
from alohamini.perception import depth_service
from alohamini.perception.depth_service import Metric3DClient, depth_server, rectified_depth
from alohamini.perception.metric3d import Metric3D


@contextmanager
def service(infer, *, focals=None):
    with depth_server(infer, 0, focals=focals) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_depth_cli_selects_workspace_model_without_navigation(monkeypatch, tmp_path):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    model = Mock()
    monkeypatch.setattr("alohamini.perception.metric3d.Metric3D", model)
    server = Mock(server_address=("127.0.0.1", 18644))
    launch = Mock(return_value=nullcontext(server))
    monkeypatch.setattr(depth_service, "depth_server", launch)
    assert cli.main(["perception", "depth", "--model", "metric3d"]) == 0
    model.assert_called_once_with(tmp_path / "pretrained" / "openvo", 384)
    launch.assert_called_once_with(model.return_value, 18644, focals=None)
    server.serve_forever.assert_called_once_with()
    with pytest.raises(SystemExit, match="2"):
        cli.main(["perception", "depth", "--model", "unknown"])
    assert cli.main(["perception", "depth", "--port", "70000"]) == 1
    assert model.call_count == 1


def test_depth_cli_reports_missing_model_or_cuda(tmp_path, capsys, monkeypatch):
    import torch

    args = ["perception", "depth", "--openvo", str(tmp_path)]
    assert cli.main(args) == 1
    assert "processor/Metric3D/hubconf.py" in capsys.readouterr().err
    for filename in (
        "processor/Metric3D/hubconf.py",
        "weights/Metric3D/metric_depth_vit_large_800k.pth",
    ):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cli.main(args) == 1
    assert "CUDA" in capsys.readouterr().err


def test_rgb_request_uses_current_image_focal_and_rejects_bad_geometry():
    model = Metric3D.__new__(Metric3D)
    model.width = 384
    model._predict = Mock(return_value=np.full((308, 560), 2, np.float32))
    with service(model) as url:
        client = Metric3DClient(url)
        for h, w in [(240, 320), (360, 640), (640, 480)]:
            rgb = np.full((h, w, 3), [255, 30, 5], np.uint8)
            z = client(rgb, w / 2)
            assert z.shape == (h, w)
            assert np.isnan(z[0, 0])
            assert z[h // 2, w // 2] == pytest.approx(0.216 if h > w else 0.384)
            canvas = model._predict.call_args.args[0]
            assert canvas[154, 280].tolist() == [255, 30, 5]
        with pytest.raises(ValueError, match="focal"):
            client(rgb, np.nan)
        for headers in ({}, {"X-Width": "10", "X-Height": "20", "X-Fx": "0"}):
            with pytest.raises(HTTPError) as exc:
                urlopen(Request(url + "/metric3d", data=bytes(600), headers=headers), timeout=2)
            assert exc.value.code == 400
        with pytest.raises(HTTPError):
            rectified_depth(url, "forward", np.zeros((480, 640, 3), np.uint8))
        assert model._predict.call_count == 3


def test_navigation_uses_calibrated_focal_and_rectified_bgr():
    bgr = np.full((480, 640, 3), [7, 40, 210], np.uint8)
    infer = Mock(return_value=np.full((480, 640), 1.25, np.float32))
    camera = SimpleNamespace(
        decode=lambda data: bgr,
        K=np.eye(3),
        T=np.eye(4),
        excluded=None,
        source=None,
        view="generic",
    )
    mapper = Mock()
    mapper.update.return_value.accepted = False
    with service(infer, focals={"forward": 412.0}) as url:
        worker = SimpleNamespace(
            cameras={"forward": camera}, depth=url, mapper=mapper, config={"footprint_m": {}}
        )
        assert Perception._map(worker, "forward", b"", 0, None, 0) == (None, None)
        frame, fx = infer.call_args.args
        assert fx == 412.0
        np.testing.assert_array_equal(frame, bgr[:, :, ::-1])
        depth = mapper.update.call_args.args[0]
        np.testing.assert_array_equal(depth, infer.return_value)
        with pytest.raises(HTTPError):
            rectified_depth(url, "unknown", bgr)
        with pytest.raises(HTTPError):
            Metric3DClient(url)(bgr, 420.0)
        assert infer.call_count == 1
