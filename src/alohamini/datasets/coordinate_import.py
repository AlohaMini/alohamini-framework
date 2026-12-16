"""Validate the provenance of imported LeRobot v3 action coordinates."""

import hashlib
import json

from alohamini.calibration.reference import reference_coordinates


def validate_coordinate_import(path, annotation):
    source = annotation["source_info"]
    if not path.is_file() or not path.resolve().is_relative_to(path.parent.parent.resolve()):
        raise ValueError("Imported coordinates require their conversion provenance")
    payload = path.read_bytes()
    conversion = json.loads(payload)
    contract = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (
        not isinstance(conversion, dict)
        or annotation.get("version") != 1
        or annotation.get("capture_metadata")
        != {"available": False, "reason": "not_recorded_in_source"}
        or source.get("format") != "alohamini-coordinate-import"
        or source.get("version") != 1
        or source.get("capture_metadata") != "not_recorded_in_source"
        or annotation.get("coordinate_conversion_sha256") != hashlib.sha256(payload).hexdigest()
        or conversion.get("format") != "alohamini-coordinate-conversion"
        or conversion.get("version") != 1
        or conversion.get("status") != "complete"
        or conversion.get("source_capture_metadata") != "unavailable"
        or conversion.get("source_info_sha256") != hashlib.sha256(contract).hexdigest()
    ):
        raise ValueError("Imported coordinate conversion provenance does not match")
    reference_coordinates(source["robot_metadata"])
