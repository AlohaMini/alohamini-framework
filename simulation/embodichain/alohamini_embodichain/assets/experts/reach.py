# %% Locate the top face using the visible blue pixels and aligned depth.
# ruff: noqa: F821
cube = robot.measure("blue", cams="head")
target = [*cube.center[:2], cube.top + 0.07]
print(target)

# %% Approach horizontally and check the settled position.
robot.goto("right", target, pitch=0, yaw=-90, roll=180)
robot.wait(12)
print(robot.state().right.xyz)
