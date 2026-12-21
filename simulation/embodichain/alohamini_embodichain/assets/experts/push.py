# %% Localize the cube and pad before the right gripper covers them.
# ruff: noqa: F821
cube = robot.measure("blue", cams="head")
pad = robot.measure("orange", cams="head")
x, y = cube.center[:2]
print(cube.center, cube.top, pad.center)

# %% Sweep toward negative Y using the fixed finger, then lift away.
robot.gripper("right", 0.4393)
tip_x = x - 0.014
start = y + 0.08
end = pad.center[1] + 0.07
height = (cube.top + pad.top) / 2 - 0.003
robot.goto("right", [tip_x, start, 0.85], pitch=0, yaw=-90, roll=180)
robot.goto("right", [tip_x, start, height])
robot.goto("right", [tip_x, end, height])
robot.goto("right", [tip_x, end, 0.88])
robot.wait(12)
