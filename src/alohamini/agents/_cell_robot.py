"""Robot proxy and feedback for code cells. The controller owns all state."""

import inspect


# The cell API keeps motion failures separate from invalid Python arguments.
# A cell handling ValueError must not silently continue after a failed move.
class RobotError(Exception):
    """Robot operation failed."""


class NotExecuted(RobotError):
    """Motion was refused."""


class Dropped(RobotError):
    """The gripped object slipped."""


class Blocked(RobotError):
    """An obstruction stopped the motion."""


class NotFound(Exception):
    """The requested object could not be located."""


ERRORS = {
    kind.__name__: kind
    for kind in (RobotError, NotExecuted, Dropped, Blocked, NotFound, TypeError, ValueError)
}


class Result(dict):
    """Keep replies serializable, with attribute access for Python cells."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class Views(Result):
    """An object's camera masks can be combined for a single look() call."""

    @staticmethod
    def _items(other):
        if isinstance(other, Views):
            return list(other.values())
        if isinstance(other, (list, tuple)):
            return list(other)
        return [other]

    def __add__(self, other):
        return list(self.values()) + self._items(other)

    def __radd__(self, other):
        return self._items(other) + list(self.values())


def feedback(name, value):
    """Keep mask collections composable in platform scripts."""
    if name in ("measure", "things"):
        for item in value if name == "things" else [value]:
            if isinstance(item, Result) and "masks" in item:
                item["masks"] = Views(item.masks)
    return value


class Robot:
    """Commands use world coordinates in metres, angles in degrees and image pixels (x,y)."""

    def __init__(self, call):
        self._call = call

    @property
    def task(self):
        return self._call("task")

    @property
    def things(self):
        return self._call("things")

    def state(self, arm=None):
        """Read both arms and the current step, or one arm's feedback."""
        if arm is not None and arm not in ("left", "right"):
            raise ValueError("Choose left or right")
        state = self._call("state")
        return state if arm is None else state[arm]

    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
        grasp_width_m=None,
        require_holding=False,
    ):
        """Move the TCP, or specify the intended pad midpoint and object width for a grasp."""
        return self._call(
            "goto",
            arm,
            xyz,
            by=by,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            grip=grip,
            path=path,
            dry_run=dry_run,
            contact=contact,
            gentle=gentle,
            grasp_width_m=grasp_width_m,
            require_holding=require_holding,
        )

    def gripper(self, arm, opening, *, grasp_width_m=None):
        """Use 'open', 'close', or a fraction from 0 to 1. Optionally close to a measured width."""
        return self._call("gripper", arm, opening, grasp_width_m=grasp_width_m)

    def home(self, arm="both"):
        """Return one arm or both arms to their initial pose."""
        return self._call("home", arm)

    def wait(self, n):
        """Hold for up to 200 steps."""
        return self._call("wait", n)

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        """Select masks by description, pixel, labelled points or bounding box."""
        return self._call("find", cam, text, at=at, points=points, labels=labels, box=box)

    def measure(self, target, *, cams="auto"):
        """Locate a description, mask, pixel or prior measurement in 3D."""
        return self._call("measure", target, cams=cams)

    def camera(self, cam="head"):
        return self._call("camera", cam)

    def image(self, cam="head"):
        return self._call("image", cam)

    def depth(self, cam="head"):
        return self._call("depth", cam)

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Use aligned depth, a plane height or the matching pixel in another view."""
        return self._call("to_world", cam, xy, z=z, pair=pair)

    def to_pixel(self, xyz, cam="head"):
        return self._call("to_pixel", xyz, cam)

    def look(
        self,
        cams="head",
        *,
        grid=False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile=False,
        note=None,
    ):
        """Attach fresh images to the reply. Use 'all' for every camera."""
        return self._call(
            "look",
            cams,
            grid=grid,
            marks=marks,
            masks=masks,
            crop=crop,
            zoom=zoom,
            tile=tile,
            note=note,
        )

    def estimate_3d(self, cam="head", *, xy=None, target=None):
        return self._call("estimate_3d", cam, xy=xy, target=target)

    def move_arms(self, poses, seconds=1.0, *, dry_run=False):
        kwargs = {"seconds": seconds}
        if dry_run:
            kwargs["dry_run"] = True
        return self._call("move_arms", poses, **kwargs)

    def set_grippers(self, openings, seconds=0.45):
        return self._call("set_grippers", openings, seconds=seconds)

    def set_lift(self, height_m, *, seconds=None, dry_run=False):
        """Move the vertical lift column to height_m (metres)."""
        return self._call("set_lift", height_m, seconds=seconds, dry_run=dry_run)

    def move_base(self, vx=0.0, vy=0.0, vtheta_deg=0.0, *, duration_s=0.5, dry_run=False):
        """Drive the omnidirectional base in body-frame m/s and deg/s, then stop."""
        return self._call(
            "move_base", vx, vy, vtheta_deg, duration_s=duration_s, dry_run=dry_run
        )

    def run_policy(self, name):
        return self._call("run_policy", name)


def cell_help(obj=None):
    """Provide local signatures without starting a pager."""
    if obj is None:
        print("Use help(robot) or help(robot.goto)")
    elif isinstance(obj, Robot):
        for name in vars(Robot):
            if not name.startswith("_"):
                if isinstance(vars(Robot)[name], property):
                    print(name)
                else:
                    cell_help(getattr(obj, name))
    else:
        name = getattr(obj, "__name__", type(obj).__name__)
        try:
            print(f"{name}{inspect.signature(obj)}")
        except (ValueError, TypeError):
            print(name)
        print(inspect.getdoc(obj) or "")
