# %% Read current arm state and camera views without requiring any tabletop or camera YAML.
# ruff: noqa: F821
state = robot.state()
print("start:", state.left.xyz, state.right.xyz)
robot.look("all")

# %% Preview a small 2 cm relative lift on the left arm, execute, inspect and return home.
plan = robot.goto("left", by=[0.0, 0.0, 0.02], dry_run=True)
print("dry_run:", plan)
if plan.reachable:
    moved = robot.goto("left", by=[0.0, 0.0, 0.02])
    print("moved:", moved.xyz)
    robot.look("all")
    robot.home("left")
