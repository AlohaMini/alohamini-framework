"""Track per-frame masks and expose perception results to agent tools."""

import itertools
import math
from dataclasses import replace
from http.client import HTTPException

import numpy as np

from alohamini.perception.measurement import measure_object
from alohamini.perception.projection import CameraView, pixel_to_world, world_to_pixel
from alohamini.perception.segmentation import (
    UnsupportedColourPrompt,
    colour_segments,
    mask_bounds,
    segmentation_prompt,
)


class Vision:
    def __init__(self, sam3_url=None, *, estimator=None):
        self.estimator = estimator
        self._estimates = {}
        self._sam = None
        if sam3_url:
            from rua_harness.vision.sam3_client import Sam3Client

            self._sam = Sam3Client(sam3_url)
        self._ids = itertools.count(1)
        self._masks = {}
        self._views = {}

    def set_views(self, views: dict[str, CameraView]):
        self._estimates.clear()
        self._masks.clear()
        self._views = dict(views)

    def close(self):
        self.set_views({})
        if self._sam is not None:
            self._sam.close()
            self._sam = None

    def _view(self, cam, *, calibrated=True):
        if cam not in self._views:
            raise ValueError(f"No current image for camera {cam}")
        view = self._views[cam]
        if calibrated:
            view.require_calibration()
        return view

    def to_pixel(self, xyz, cam="head"):
        xy = world_to_pixel(self._view(cam), xyz)
        return None if xy is None else xy.tolist()

    def estimate_3d(self, cam="head", *, xy=None, target=None):
        """Monocular estimate for a point or a mask. Keep sensor data unchanged."""
        if self.estimator is None:
            raise ValueError("No monocular depth estimator configured")
        if (xy is None) == (target is None):
            raise ValueError("Specify either xy or target")
        view = self._view(cam)
        if xy is not None:
            xy = view.pixel(xy)
        else:
            matches = self._targets(target, [cam])
            if len(matches) != 1:
                raise ValueError("Expected one matching object")
            mask, pixels = self._mask(matches[0])
            if mask["cam"] != cam:
                raise ValueError("Mask belongs to another camera")
        if cam not in self._estimates:
            try:
                depth = self.estimator(view.rgb, view.K[0, 0])
            except (OSError, HTTPException) as exc:
                raise ValueError(f"Depth estimation unavailable: {exc}") from exc
            self._estimates[cam] = replace(view, depth=depth)
        estimated = self._estimates[cam]
        if xy is not None:
            result = dict(xyz=pixel_to_world(estimated, xy).tolist(), px=xy.tolist())
        else:
            result = measure_object([(estimated, pixels)])
            result["masks"] = {cam: mask}
        result.update(cam=cam, source=self.estimator.source, estimated=True)
        return result

    def to_world(self, cam, xy, *, z=None, pair=None):
        view = self._view(cam)
        if pair is not None:
            if z is not None or len(pair) != 2 or pair[0] == cam:
                raise ValueError("Provide a second camera and pixel as pair=[cam, xy] without z")
            pair = (self._view(pair[0]), pair[1])
        xyz = pixel_to_world(view, xy, z=z, pair=pair)
        source = "triangulation" if pair is not None else "plane" if z is not None else "depth"
        return {
            "xyz": xyz.tolist(),
            "source": source,
            "cam": cam,
            "px": np.asarray(xy, float).tolist(),
        }

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        view = self._view(cam, calibrated=False)
        if at is not None:
            if points is not None:
                raise ValueError("Choose at or points")
            points = [at]
        if self._sam is None:
            try:
                segments = colour_segments(view, text=text, points=points, labels=labels, box=box)
            except UnsupportedColourPrompt as exc:
                raise ValueError("Without SAM3, specify one colour or use a point or box") from exc
        else:
            prompt = segmentation_prompt(view, text=text, points=points, labels=labels, box=box)
            found = self._sam.segment(view.rgb, **prompt)
            segments = [(item.mask, item.score) for item in found]
        masks = []
        for pixels, score in segments:
            if not np.any(pixels) or not math.isfinite(score):
                continue
            center, area, bounds = mask_bounds(pixels)
            mask = dict(
                id=next(self._ids),
                cam=cam,
                label=text,
                score=float(score),
                center=center,
                centroid=center,
                area=area,
                box=bounds,
            )
            self._masks[mask["id"]] = (mask, pixels)
            masks.append(mask)
        return masks

    def _targets(self, target, cams):
        if isinstance(target, str):
            masks = []
            for cam in cams:
                matches = self.find(cam, target)
                if len(matches) > 1:
                    raise ValueError(f"Multiple matches in {cam}. Pass specific masks")
                masks.extend(matches)
            return masks
        if isinstance(target, (list, tuple)):
            if len(target) == 2 and isinstance(target[0], str):
                return self.find(target[0], at=target[1])[:1]
            return target
        return [target]

    def _mask(self, target):
        key = target.get("id") if isinstance(target, dict) else target
        if type(key) is not int or key not in self._masks:
            raise ValueError("Stale or unknown mask. Run find on the current frame")
        return self._masks[key]

    def outlines(self, cam, targets):
        result = []
        for target in targets:
            if isinstance(target, dict) and "masks" in target:
                if cam not in target["masks"]:
                    continue
                target = target["masks"][cam]
            elif (
                isinstance(target, dict)
                and "id" not in target
                and target.keys() <= self._views.keys()
            ):
                if cam not in target:
                    continue
                target = target[cam]
            mask, pixels = self._mask(target)
            if mask["cam"] == cam:
                result.append((pixels, mask["label"] or str(mask["id"])))
        return result

    def measure(self, target, *, cams="auto"):
        if cams == "auto":
            names = list(self._views)
        else:
            names = [cams] if isinstance(cams, str) else list(cams)
        selected = {}
        for target_mask in self._targets(target, names):
            mask, pixels = self._mask(target_mask)
            cam = mask["cam"]
            if cam not in names or cam in selected:
                raise ValueError("Provide one mask per selected camera")
            selected[cam] = (self._view(cam), mask, pixels)
        result = measure_object((view, pixels) for view, _, pixels in selected.values())
        return dict(
            found=True,
            **result,
            views=list(selected),
            masks={name: mask for name, (_, mask, _) in selected.items()},
        )
