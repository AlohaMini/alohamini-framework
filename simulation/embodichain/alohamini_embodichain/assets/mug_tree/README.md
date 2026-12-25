# Mug Tree & Mug — EmbodiChain Task Assets

Bundled 3D-printed assets for the `mug-tree` active lift-axis tabletop task, aligned with the physical AlohaMini2 Pro `lift_axis_01` print kit.

## Provenance & Overrides

- **Bundled distribution**: Contributed by [aaaaa272 in PR #21](https://github.com/AlohaMini/alohamini-framework/pull/21) and shipped directly inside the `alohamini-embodichain` package (wheel `package-data`) so `mug-tree` runs out of the box without an external download step.
- **Custom print override**: To replace these meshes with local 3MF/STL prints (generating fresh CoACD collision hulls automatically), run `alohamini sim prepare-assets --mug-tree <tree.3mf> --mug <mug.3mf|stl|obj>`.

## Files & Dimensions

All meshes use metres, `+Z` up, with bottom resting on `Z = 0`:

- `mug_tree.obj`: assembled standing mug tree (base + 310 mm pole + 6 angled hexagonal pegs at exact CAD sockets), `0.150 × 0.150 × 0.312 m`, static `triangle_mesh` collision.
- `mug.obj`: watertight classic mug visual mesh, `0.122 × 0.082 × 0.0955 m` (5.05 mm wall thickness, handle opening `32.5 × 68.3 mm` along `+X`).
- `mug_collision/part_00.obj` .. `part_23.obj`: 24-part CoACD convex decomposition preserving both the open handle loop and hollow cup interior for physical peg-hanging contact.
