# %% Find the two largest objects of each colour and measure their top faces.
# ruff: noqa: F821
camera = robot.camera("head")
pose = np.array(camera.world_from_camera)
depth = robot.depth("head")


def top_face(mask):
    left, top, right, bottom = mask.box
    row, col = np.mgrid[top : bottom + 1, left : right + 1].reshape(2, -1)
    rays = np.column_stack((col, row, np.ones(len(col)))) @ np.linalg.inv(camera.K).T
    points = rays * depth[row, col, None] @ pose[:3, :3].T + pose[:3, 3]
    # Exclude the rounded rim. A pixel on a flat horizontal face covers an
    # area proportional to optical depth cubed under perspective projection.
    on_top = np.abs(points[:, 2] - np.percentile(points[:, 2], 80)) < 0.0005
    face = points[on_top]
    low, high = np.percentile(face[:, :2], [2, 98], axis=0)
    return max(high - low), np.average(face[:, :2], axis=0, weights=depth[row, col][on_top] ** 3)


pickup, drop = {}, {}
for arm, color in (("left", "green"), ("right", "blue")):
    masks = sorted(robot.find("head", text=color), key=lambda mask: -mask.area)
    small, sample = sorted(top_face(mask) for mask in masks[:2])
    pickup[arm] = small[1]
    drop[arm] = sample[1] - [0.09, 0]
print(pickup, drop)


# %% Grasp the 45 mm cylinders and lift both over the basket rims.
def move(centers, height, seconds):
    poses = {}
    for arm, xy in centers.items():
        # Pad midpoint relative to the TCP at this wrist angle and grip width.
        tcp = np.array([*xy, height]) - [-0.00381, -0.0165, 0.00930]
        poses[arm] = dict(xyz=tcp, pitch=62, yaw=-90, roll=180)
    robot.move_arms(poses, seconds)


opened = {"left": 1, "right": 1}
robot.set_grippers(opened, 0.25)
move(pickup, 0.901, 1.05)
move(pickup, 0.7825, 0.90)
robot.set_grippers({"left": 0.513, "right": 0.513}, 0.55)
robot.wait(5)
move(pickup, 0.901, 0.95)
robot.wait(5)

# %% Place next to the matching samples, withdraw and return home.
move(drop, 0.901, 1.20)
robot.wait(6)
move(drop, 0.858, 0.52)
robot.wait(5)
robot.set_grippers(opened, 0.45)
robot.wait(9)
move(drop, 0.901, 0.55)
robot.home()
robot.wait(23)
