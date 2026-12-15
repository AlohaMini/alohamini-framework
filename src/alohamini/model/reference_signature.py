"""Identity of the arm coordinates used by reference calibration and stored samples."""

import hashlib
import json


def arm_signature(descriptor):
    """Changes to lift travel, sampling or asset provenance do not change arm coordinates."""
    fields = (
        "robot_model",
        "ticks_per_revolution",
        "reference_pose",
        "calibration_pose",
        "boundary_policy",
        "arm_joints",
        "gripper",
    )
    contract = {key: descriptor[key] for key in fields}
    value = json.dumps(contract, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


# Published whole-specification SHA-256 -> arm SHA-256. Freeze both sides so a
# future lift edit cannot invalidate old profiles or bless changed arm coordinates.
_LEGACY_ARM_SIGNATURES = {
    # alohamini2 v1
    "f22d84fbae00db99213d56303a04f5284e1aa09d569249e5eaead91e9dfe12ec": (
        "4ce68e58e2e54f4969ad616fcee90bdb19c244602fa0f4d74806eaf52f633b59"
    ),
    # alohamini2pro v1
    "f0d37e50527ffb871544bf638f7b4400ebb0a5e6c7e077c021f1bf2ac01bb712": (
        "c9a1410017402bbc39737fa7107d5af11cbbf452f4bbe69b6d059042549a3e8a"
    ),
    # alohamini2edu v1
    "d931866c46bae8a94876fb39788aa334d1061e78e1c118417e5c5ccfe37b25cd": (
        "dbe757598bf73e46251761bd17d78ce5c2f640a85446f40ba4c81a704674437a"
    ),
    # alohamini2 v2
    "c47a2d5495132b72edbefbf580eabca4c6296ca26fa4901c8f17ee41387e0e3f": (
        "ddba5d3404a5f718ad5167dad10df4394a0da50b621cba46a6203fdc61006397"
    ),
    # alohamini2pro v2
    "b8f12793ca0831ce539f7dde3235a7bb3af2e53fd8477bb84f010f12d4993224": (
        "a823345d536dc399ff6442ce52e7b93d03dff214cbf6bdf1084c8149201064a4"
    ),
    # alohamini2edu v2
    "75a2b991aade2020a39fe4e44cc7a626b7b54a622d0c0dafab321dd340c25c90": (
        "10698fa9a64b985aa77b260a71ecdbe0e986a59f63e8d1244d76189838114a4b"
    ),
}


def canonical_arm_signature(signature):
    """Normalize only exact published digests without loading model files."""
    if not isinstance(signature, str):
        return signature
    return _LEGACY_ARM_SIGNATURES.get(signature, signature)
