# BlackStudioBooth — EmbodiChain Environment Assets

Photorealistic dark-curtain tabletop studio booth environment assets for **EmbodiChain / DexSim** (work desk, spherical softbox paper lantern & stand, black velvet curtains, speckled studio carpet, aluminum booth frame, and studio weights).

The AlohaMini tangram demo loads the studio from the EmbodiChain package. With the tangram print kit prepared, run `alohamini sim demo tangram`. The print kit supplies the board and pieces.

Studio meshes, textures and light presets were contributed by [aaaaa272 in PR #18](https://github.com/AlohaMini/alohamini-framework/pull/18).

## Directory Layout

```text
simulation/embodichain/alohamini_embodichain/assets/black_studio_booth/
├── meshes/                   # 13 static studio environment meshes (.obj, Z-up, meters)
│   ├── booth_desk_top.obj
│   ├── booth_desk_frame.obj
│   ├── booth_desk_accessories.obj
│   ├── booth_lantern_shell.obj
│   ├── booth_lantern_ribs.obj
│   ├── booth_lantern_stand.obj
│   ├── booth_curtain_back.obj
│   ├── booth_curtain_left.obj
│   ├── booth_curtain_right.obj
│   ├── booth_curtain_rear.obj
│   ├── booth_carpet_floor.obj
│   ├── booth_frame_alu.obj
│   └── booth_weights_blue.obj
├── textures/
│   ├── pbr/                  # 36 unpacked PBR maps (RGB / Normal / ORM / AO / Roughness / Metallic)
│   └── photoreal/            # 8 ray-tracing calibrated maps + black_booth_studio.hdr
├── baked_cycles/             # Blender Cycles 96-spp 8-bounce baked GI lightmaps (12),
│                             # 6 Smart-UV meshes, hybrid desk indirect GI, and 360° HDRI probe
├── scene_manifest.json       # Coordinate system, desk collider bounds, cameras, and light presets
└── README.md
```

The tangram scene uses the PBR maps and three rectangular lights listed in the manifest. `tangram_intensity_scale` scales their output for the demo camera. The original baked-GI and photoreal maps are included for other render setups.

## Workspace & Coordinate System

- **Units / Axes**: Meters, `+Z` up, `+X` forward across the desk.
- **Work Desk Collider**: Box `[0.70, 1.40, 0.025]` centered at `(0.40, 0.0, 0.7375)` → tabletop surface at `Z = 0.75 m`.
- **Demo placement**: Place the desk-top mesh at the collider center. The desk frame and lamp use their exported coordinates. The demo translates the curtain enclosure, its frame and its weights together by 0.55 m along +X for camera orbit clearance.
- **Recommended Robot Base Pose**: `(-0.089, 0.0, 0.0)` facing `+X`.
- **Lighting Options**:
  - **OfflineRT PBR (`rt`)**: Use `meshes/` + `textures/pbr/` + `textures/photoreal/` (`black_booth_studio.hdr`).
  - **Real-Time Baked-GI Fusion (`fast-rt` + `DLSS_RR`)**: Use `baked_cycles/` lightmaps + `baked_booth_probe.hdr` + hybrid shadow-receiving desk for Cycles-like lighting at real-time frame rates.
