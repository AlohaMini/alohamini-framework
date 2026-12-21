"""Track per-frame masks and expose perception results to agent tools."""

import itertools
import math
from dataclasses import dataclass, replace
from http.client import HTTPException

import numpy as np

from alohamini.agents.cells import NotFound
from alohamini.perception.measurement import matching_masks, measure_object
from alohamini.perception.projection import (
    CameraView,
    pixel_to_world,
    project_points,
    world_to_pixel,
)
from alohamini.perception.segmentation import (
    UnsupportedColourPrompt,
    colour_segments,
    mask_bounds,
    segmentation_prompt,
)


@dataclass
class _Observation:
    thing: dict
    colours: list[np.ndarray]


def _colour(view, pixels):
    # Compare chromaticity rather than brightness under changing illumination.
    rgb = np.median(view.rgb[pixels], axis=0)
    return rgb / max(float(rgb.sum()), 1.0)


def _triangulation_error_mm(selected, center):
    """One-pixel localization error scaled by the best available camera baseline."""
    rays = []
    for view, _, _ in selected.values():
        ray = center - view.world_from_camera[:3, 3]
        _, depth = project_points(view, center)
        scale = 1000 * depth / min(view.K[0, 0], view.K[1, 1])
        rays.append((ray / np.linalg.norm(ray), scale))
    errors = []
    for (first, a), (second, b) in itertools.combinations(rays, 2):
        sine = np.linalg.norm(np.cross(first, second))
        if sine > 1e-6:
            errors.append(math.hypot(a, b) / math.sqrt(2.0) / sine)
    return float(min(errors)) if errors else None


class Vision:
    def __init__(self, sam3_url=None, *, estimator=None):
        self.estimator = estimator
        self._estimates = {}
        self._sam = None
        if sam3_url:
            from alohamini.perception.sam3 import Sam3Client

            self._sam = Sam3Client(sam3_url)
        self._ids = itertools.count(1)
        self._masks = {}
        self._views = {}
        self._things = {}

    def set_views(self, views: dict[str, CameraView]):
        self._estimates.clear()
        self._masks.clear()
        self._views = dict(views)

    @property
    def supports_text_queries(self):
        return self._sam is not None

    def check_ready(self):
        if self._sam is not None and not self._sam.health().get("ok"):
            raise RuntimeError("The SAM3 service is not ready")

    def close(self):
        self.set_views({})
        self._things.clear()
        if self._sam is not None:
            self._sam.close()
            self._sam = None

    def camera_name(self, cam):
        if not isinstance(cam, str):
            raise ValueError("Expected a camera name")
        if cam not in self._views and cam in ("left", "right"):
            cam = f"{cam}_wrist"
        if cam not in self._views:
            raise ValueError(f"No current image for camera {cam}")
        return cam

    def _view(self, cam, *, calibrated=True):
        view = self._views[self.camera_name(cam)]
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
        cam = self.camera_name(cam)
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
            result = measure_object([(estimated, pixels)], detect_protrusion=False)
            result["masks"] = {cam: mask}
        result.update(cam=cam, source=self.estimator.source, estimated=True)
        return result

    def to_world(self, cam, xy, *, z=None, pair=None):
        cam = self.camera_name(cam)
        view = self._view(cam)
        if pair is not None:
            if z is not None or len(pair) != 2 or self.camera_name(pair[0]) == cam:
                raise ValueError("Provide a second camera and pixel as pair=[cam, xy] without z")
            pair = (self._view(pair[0]), pair[1])
        xyz = pixel_to_world(view, xy, z=z, pair=pair)
        source = "triangulation" if pair is not None else "plane" if z is not None else "depth"
        return {
            "xyz": xyz.tolist(),
            "source": source,
            "cam": cam,
            "px": np.asarray(xy, float).tolist(),
            "warning": None,
            "mm_per_px": float(project_points(view, xyz)[1] * 1000 / view.K[0, 0]),
        }

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        cam = self.camera_name(cam)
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
            from alohamini.perception.sam3 import Sam3Error

            prompt = segmentation_prompt(view, text=text, points=points, labels=labels, box=box)
            try:
                found = self._sam.segment(view.rgb, **prompt)
            except Sam3Error as exc:
                if exc.status == 400:
                    raise ValueError(f"SAM3 refused the prompt: {exc}") from exc
                raise
            segments = []
            for item in sorted(found, key=lambda x: -x.score):
                if not math.isfinite(item.score) or (text and item.score < 0.25):
                    continue
                # SAM3 may return several nearly identical outlines for a click.
                if any(
                    np.count_nonzero(item.mask & other) > 0.85 * np.count_nonzero(item.mask | other)
                    for other, _ in segments
                ):
                    continue
                segments.append((item.mask, item.score))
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
            masks, ambiguous = [], {}
            for cam in cams:
                matches = self.find(cam, target)
                if len(matches) > 1:
                    ambiguous[cam] = matches
                else:
                    masks.extend(matches)
            # Only a unique observation can anchor another camera's candidates.
            if ambiguous and not masks:
                raise NotFound(f"Multiple matches in {', '.join(ambiguous)}. Pass specific masks")
            for cam, matches in ambiguous.items():
                compatible = [
                    m
                    for m in matches
                    if all(
                        matching_masks(
                            (self._view(cam), self._mask(m)[1]),
                            (self._view(anchor["cam"]), self._mask(anchor)[1]),
                        )
                        for anchor in masks
                    )
                ]
                if len(compatible) > 1:
                    raise NotFound(f"Multiple matches in {cam}. Pass specific masks")
                masks.extend(compatible)
            return masks
        if isinstance(target, (list, tuple)):
            if len(target) == 2 and isinstance(target[0], str):
                return self.find(target[0], at=target[1])
            return target
        return [target]

    def _mask(self, target):
        if isinstance(target, dict) and "masks" in target:
            raise ValueError("Pass a mask from the current image")
        key = target.get("id") if isinstance(target, dict) else target
        if type(key) is not int or key not in self._masks:
            raise ValueError("Stale or unknown mask. Run find on the current frame")
        return self._masks[key]

    def outlines(self, cam, targets):
        cam = self.camera_name(cam)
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

    def things(self):
        """Return the latest successful observation of each measured Thing."""
        return [obs.thing for obs in self._things.values()]

    def _cameras(self, cams):
        if cams in (None, "auto", "all"):
            names = [
                name
                for name, view in self._views.items()
                if view.K is not None and view.world_from_camera is not None
            ]
            if not names:
                raise ValueError("Measurement requires camera intrinsics and an optical pose")
            return names
        if isinstance(cams, str):
            cams = [cams]
        if not isinstance(cams, (list, tuple)) or not cams:
            raise ValueError("Specify a camera or a nonempty list of cameras")
        return list(dict.fromkeys(self.camera_name(cam) for cam in cams))

    def _at_previous_position(self, previous, names):
        """An unlabelled click can only be reacquired at its observed position."""
        masks = []
        for cam in names:
            xy = self.to_pixel(previous["center"], cam)
            if xy is not None:
                masks.extend(self.find(cam, at=xy))
        return masks

    def _other_views(self, selected, names):
        view, mask, pixels = next(iter(selected.values()))
        label = mask["label"]
        if label is None:
            if view.depth is None:
                return
            center = measure_object([(view, pixels)], detect_protrusion=False)["center"]
        for cam in names:
            if cam in selected:
                continue
            if label:
                matches = self.find(cam, label)
            else:
                xy = self.to_pixel(center, cam)
                if xy is None:
                    continue
                matches = self.find(cam, at=xy)
            candidates = []
            for other in matches:
                other_mask, other_pixels = self._mask(other)
                other_view = self._view(cam)
                if all(
                    matching_masks((v, p), (other_view, other_pixels))
                    for v, _, p in selected.values()
                ):
                    candidates.append((other_view, other_mask, other_pixels))
            if len(candidates) > 1:
                raise NotFound(f"Multiple matches in {cam}. Pass specific masks")
            if candidates:
                selected[cam] = candidates[0]

    def measure(self, target, *, cams="auto"):
        """Measure fresh masks. A prior Thing retains identity, never old pixels."""
        names = self._cameras(cams)
        previous = None
        if isinstance(target, dict) and "masks" in target:
            key = target.get("id")
            if type(key) is not int or key not in self._things:
                raise ValueError("Unknown Thing. Measure a description, mask or pixel first")
            previous = self._things[key].thing
            target = previous["label"] or self._at_previous_position(previous, names)
        selected = {}
        for target_mask in self._targets(target, names):
            mask, pixels = self._mask(target_mask)
            cam = mask["cam"]
            view = self._view(cam)
            if cam not in names:
                raise ValueError(f"Mask from {cam} is not in the selected cameras")
            if cam in selected:
                raise NotFound(f"Multiple matches in {cam}. Pass one mask per selected camera")
            if not all(matching_masks((v, p), (view, pixels)) for v, _, p in selected.values()):
                raise NotFound("Inconsistent object positions across views. Pass matching masks")
            selected[cam] = (view, mask, pixels)
        if not selected:
            raise NotFound("No matching object. Inspect the current images and select a mask")
        try:
            if len(selected) == 1 and len(names) > 1 and not isinstance(target, str):
                self._other_views(selected, names)
            result = measure_object((view, pixels) for view, _, pixels in selected.values())
        except ValueError as exc:
            raise NotFound(str(exc)) from exc
        label = next(iter(selected.values()))[1]["label"]
        colours = [] if label else [_colour(view, p) for view, _, p in selected.values()]
        if previous and not label:
            distance = np.linalg.norm(np.subtract(previous["center"], result["center"]))
            span = max(previous["size"])
            # A different object might now occupy the same spot. Do not attach
            # the old identity if the size or appearance changed substantially.
            prior = self._things[previous["id"]].colours
            if (
                distance > span / 2
                or not span / 2 <= max(result["size"]) <= 1.5 * span
                or any(min(np.linalg.norm(c - p) for p in prior) > 0.2 for c in colours)
            ):
                raise NotFound("Object moved, changed or is occluded. Select a current mask")
        identifier = previous["id"] if previous else len(self._things) + 1
        error = None
        if result["source"] == "silhouettes":
            error = _triangulation_error_mm(selected, result["center"])
        thing = dict(
            id=identifier,
            label=label,
            found=True,
            **result,
            center_xyz=result["center"],
            xyz=result["center"],
            on=f"z {result['on_z']:.3f}",
            err_mm=error,
            warning="One view. The hidden side is not measured." if len(selected) == 1 else None,
            views=list(selected),
            masks={name: mask for name, (_, mask, _) in selected.items()},
        )
        self._things[identifier] = _Observation(thing, colours)
        return thing
