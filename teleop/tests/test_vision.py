"""Camera teleoperation without a camera: a synthetic operator, the retargeting, the IK and the arm controller, on a
fake clock. The last tests run the real camera process on a picture."""
import os

import cv2
import numpy as np
import pytest

from human import DOWN, FORWARD, HANGING, SIDEWAYS, direction, landmarks, tilted
from r1d_teleop.clearance import MARGINS
from r1d_teleop.constants import ARM_SLOTS, READY_ARM
from r1d_teleop.ik import pose_error
from r1d_teleop.retarget import SIDES, HumanArms, RobotArms
from r1d_teleop.sources import vision
from r1d_teleop.sources.camera import MODEL, Tracker, draw
from r1d_teleop.sources.vision import Vision
from r1d_teleop.teleop import parse_args
from test_offline import READY, REST, ArmRig, clock, gap, model  # noqa: F401 (the last three are fixtures)


class FakeTracker:
    error = None

    def __init__(self):
        self.queue, self.views = [], []

    def poses(self):
        out, self.queue = self.queue, []
        return out

    def show(self, view):
        self.views.append(view)

    def close(self):
        pass


class Rig(ArmRig):
    """Operator, Vision and ArmController together: pictures at 30 Hz, main loop at 40 Hz, arm commands at 200 Hz."""

    def __init__(self, model, clock, arms=HANGING, pose=REST, allows=None, sides=SIDES, speed=1.0, **look):
        super().__init__(model, clock)
        self.model, self.arms, self.look, self.log, self.paused = model, arms, look, [], None
        self.c.max_speed = speed
        self.q[ARM_SLOTS] = pose
        self.state(), self.c.engage()
        self.c.allows = allows or self.c.allows
        self.c.start()
        self.tracker, self.t0, self.pictures, self.nobody = FakeTracker(), clock(), 0, False
        self.source = Vision(self.c, model, self.tracker, sides, clock, self.log.append)

    def go(self, seconds, arms=None):
        """arms: {side: (upper, fore)} or a function of the time in s. Returns the arm joints at 200 Hz."""
        path, start = [], self.clock()
        for _ in range(int(round(seconds * 40))):
            while self.t0 + self.pictures / 30 <= self.clock():
                self.pictures += 1
                if arms is not None:
                    self.arms = arms(self.clock() - start) if callable(arms) else arms
                rows = None if self.nobody else landmarks(self.arms, **self.look)
                self.tracker.queue.append((self.clock() - 0.02, rows))
            cmd = self.source.read()
            if cmd.pause:
                self.paused = cmd.pause
                self.c.hold()
                break
            path.append(self.run(0.025, cmd.arms, within=cmd.within))
        return np.vstack(path) if path else np.empty((0, 14))

    def begin(self, arms, seconds=12.0):
        self.go(vision.START_S + 0.1, arms)
        self.go(seconds, arms)
        assert self.source.following and all(self.source.caught_up[s] for s in self.source.sides)

    def error(self, arms):
        """Distance in m of each hand from where the operator's (true) pose wants it."""
        human, robot = HumanArms(), RobotArms(self.model)
        rows = landmarks(arms)
        poses, now = human(rows[:, :3], rows[:, 3], 0.0), self.model.forward(self.q[ARM_SLOTS])
        return [np.linalg.norm(pose_error(robot.target(s, poses[s]), now[k])[:3]) for k, s in enumerate(SIDES)]


def both(azimuth, elevation, azimuth2, elevation2):
    return {"left": (direction(azimuth, elevation), direction(azimuth2, elevation2)),
            "right": (direction(-azimuth, elevation), direction(-azimuth2, elevation2))}


# retargeting --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arms", [HANGING, FORWARD, SIDEWAYS, both(30, -40, -10, 40)])
def test_same_pose_from_any_camera_and_any_operator(arms):
    base = None
    for camera in (tilted(), tilted(yaw=35), tilted(yaw=-35), tilted(pitch=25), tilted(pitch=-20), tilted(roll=15)):
        for upper, fore in ((0.29, 0.25), (0.24, 0.20), (0.35, 0.30)):
            rows = landmarks(arms, camera, upper, fore)
            poses = HumanArms()(rows[:, :3], rows[:, 3], 0.0)
            now = np.concatenate([np.r_[poses[s].upper, poses[s].fore, poses[s].hinge] for s in SIDES])
            base = now if base is None else base
            assert np.allclose(now, base, atol=1e-6)
    for k, s in enumerate(SIDES):
        assert np.allclose(base[9 * k:9 * k + 6], np.concatenate(arms[s]), atol=1e-6)


def test_robot_target_uses_the_robots_own_arm(model):
    """The robot's own ready pose, described as a human pose, comes back as the robot's own hand pose."""
    rows = landmarks(FORWARD)
    poses, robot = HumanArms()(rows[:, :3], rows[:, 3], 0.0), RobotArms(model)
    zero = model.forward(np.zeros(14))  # upper arms down, forearms forward
    for k, s in enumerate(SIDES):
        points, fore = robot.points(s, poses[s])
        assert np.allclose(points[2], zero[k][:3, 3], atol=1e-6) and np.allclose(fore, np.eye(3), atol=1e-6)


def test_hands_stay_on_their_own_side(model):
    crossed = both(60, -60, -80, 10)
    rows = landmarks(crossed)
    poses, robot = HumanArms()(rows[:, :3], rows[:, 3], 0.0), RobotArms(model)
    assert robot.target("left", poses["left"])[1, 3] >= 0.16 and robot.target("right", poses["right"])[1, 3] <= -0.16


@pytest.mark.parametrize("change, side_lost", [
    ({"hidden": ("left_wrist",)}, ["left"]), ({"hidden": ("right_elbow",)}, ["right"]),
    ({"hidden": ("left_shoulder",)}, ["left", "right"]), ({"camera": tilted(yaw=80)}, ["left", "right"]),
    ({"camera": tilted(yaw=180)}, ["left", "right"]), ({"upper": 0.8}, ["left", "right"]), ({"hidden": ("left_hip",)}, [])])
def test_untrustworthy_landmarks_are_refused(change, side_lost):
    rows = landmarks(FORWARD, **change)
    human = HumanArms()
    found = human(rows[:, :3], rows[:, 3], 0.0)
    assert [s for s in SIDES if s not in found] == side_lost
    assert all(human.problem[s] for s in side_lost)


def test_single_wrong_picture_is_ignored_but_a_lasting_change_is_not():
    human, good, other = HumanArms(), landmarks(HANGING), landmarks(both(90, 60, 90, 60))
    for k in range(10):
        human(good[:, :3], good[:, 3], k / 30)
    assert human(other[:, :3], other[:, 3], 10 / 30) == {} and human.problem["left"] == "jump"
    assert np.allclose(human(good[:, :3], good[:, 3], 11 / 30)["left"].upper, DOWN, atol=1e-6)
    for k in range(12, 20):
        found = human(other[:, :3], other[:, 3], k / 30)
    assert np.allclose(found["left"].upper, direction(90, 60), atol=1e-6)


# motion ---------------------------------------------------------------------------------------------------------------
def test_nothing_moves_before_the_operator_was_seen_for_three_seconds(model, clock):
    rig = Rig(model, clock)
    before = rig.q[ARM_SLOTS].copy()
    rig.nobody = True
    rig.go(5.0)
    rig.nobody = False
    rig.go(2.0, FORWARD)
    rig.look = {"hidden": ("right_wrist",)}  # a break starts the count again
    rig.go(0.4)
    rig.look = {}
    rig.go(2.8, FORWARD)
    assert np.allclose(rig.q[ARM_SLOTS], before) and not rig.source.following and not rig.paused
    rig.go(1.5, FORWARD)
    assert rig.source.following and not np.allclose(rig.q[ARM_SLOTS], before, atol=0.05)


@pytest.mark.parametrize("arms", [FORWARD, SIDEWAYS, both(90, 0, 0, 90), both(0, -45, 0, -20), HANGING])
def test_robot_takes_the_operators_pose(model, clock, arms):
    rig = Rig(model, clock)
    path = rig.go(vision.START_S + 1.0, arms)
    assert np.abs(np.diff(path, axis=0)).max() <= vision.CATCH_UP_SPEED * 0.005 * 1.3 + 1e-9 or arms is HANGING
    rig.go(14.0, arms)
    assert max(rig.error(arms)) < 0.02 and not rig.paused


def swing(t):
    """Forearms and upper arms moving at up to about 1.3 rad/s."""
    a, b = 35 * np.sin(2 * np.pi * 0.33 * t), 30 * np.sin(2 * np.pi * 0.33 * t + 1)
    return both(35, -45 + 0.6 * a, 5, 10 + b)


def test_follows_smoothly_with_little_delay(model, clock):
    rng = np.random.default_rng(1)
    rig = Rig(model, clock, speed=2.0, noise=0.006, rng=rng)
    rig.begin(swing(0.0))
    path = rig.go(12.0, swing)
    hands = np.array([model.forward(q)[0][:3, 3] for q in path[::5]])  # at 40 Hz
    robot, human = RobotArms(model), []
    for k in range(len(hands)):
        rows = landmarks(swing(k / 40))
        human.append(robot.target("left", HumanArms()(rows[:, :3], rows[:, 3], 0.0)["left"])[:3, 3])
    human = np.array(human)
    delays = np.arange(0, 32)
    errors = [np.sqrt(np.mean(np.sum((hands[80 + d:400 + d] - human[80:400]) ** 2, axis=1))) for d in delays]
    delay, rest = delays[np.argmin(errors)] / 40, min(errors)
    size = np.sqrt(np.mean(np.sum((human - human.mean(axis=0)) ** 2, axis=1)))
    print(f"\ndelay {delay * 1000:.0f} ms (without camera and MediaPipe), rest of the error {rest * 1000:.0f} mm rms "
          f"of a {size * 1000:.0f} mm rms motion")
    assert delay <= 0.30 and rest < 0.03


def test_still_operator_gives_a_still_robot(model, clock):
    rig = Rig(model, clock, noise=0.006, rng=np.random.default_rng(2))
    rig.begin(FORWARD)
    path = rig.go(5.0, FORWARD)
    hands = np.array([model.forward(q)[0][:3, 3] for q in path[::5]])
    shake = np.linalg.norm(hands - hands.mean(axis=0), axis=1)
    print(f"\n6 mm (depth 12 mm) noise in the landmarks: robot hand moves {np.sqrt(np.mean(shake ** 2)) * 1000:.1f} mm rms, "
          f"fastest joint {np.abs(np.diff(path, axis=0)).max() / 0.005:.2f} rad/s")
    assert np.sqrt(np.mean(shake ** 2)) < 0.012


def test_lost_arm_stops_and_comes_back_slowly_while_the_other_goes_on(model, clock):
    rig = Rig(model, clock, speed=2.0)
    rig.begin(FORWARD)
    rig.look = {"hidden": ("left_wrist",)}
    rig.go(0.5, FORWARD)
    path = rig.go(3.0, both(0, -45, 0, 20))
    assert np.ptp(path[:, :7], axis=0).max() < 1e-3 and np.ptp(path[:, 7:], axis=0).max() > 0.3
    assert not rig.paused and "left arm holds" in rig.tracker.views[-1]["status"]
    rig.look = {}
    back = rig.go(0.3, both(0, -45, 0, 20))
    assert np.abs(np.diff(back[:, :7], axis=0)).max() <= vision.CATCH_UP_SPEED * 0.005 * 1.6
    rig.go(6.0, both(0, -45, 0, 20))
    assert max(rig.error(both(0, -45, 0, 20))) < 0.02


@pytest.mark.parametrize("how", ["nobody", "no pictures", "camera error", "turned away"])
def test_lost_operator_switches_the_arms_off(model, clock, how):
    rig = Rig(model, clock, speed=2.0)
    rig.begin(FORWARD)
    rig.go(0.5, both(0, -45, 0, 20))  # in the middle of a motion
    if how == "nobody":
        rig.nobody = True
    elif how == "no pictures":
        rig.t0 = clock() + 1e6
    elif how == "camera error":
        rig.tracker.error = "unplugged"
    else:
        rig.look = {"camera": tilted(yaw=180)}
    path = rig.go(2.0)
    assert rig.paused and len(path) / 200 <= vision.GONE_S + 0.1
    if len(path):  # standing still long before that
        assert np.abs(np.diff(path[90:], axis=0)).max() < 1e-6
    rig.tracker.error, rig.nobody, rig.look, rig.t0 = None, False, {}, clock() - rig.pictures / 30
    rig.paused = None
    still = rig.q[ARM_SLOTS].copy()
    rig.source.start()  # ENTER: the three seconds start again
    rig.go(2.5, FORWARD)
    assert np.allclose(rig.q[ARM_SLOTS], still, atol=1e-6)


def test_wild_operator_stays_within_all_limits(model, gap, clock):
    """Random poses, changing suddenly, with noise and gaps: speed, acceleration, joint limits and clearance hold."""
    rng = np.random.default_rng(7)
    rig = Rig(model, clock, speed=1.5, allows=lambda a, b: gap.allows(a, 0.45, b, 0.45), noise=0.01, rng=rng)
    rig.begin(FORWARD)
    path = []
    for _ in range(40):
        arms = {s: (direction(*rng.uniform([-180, -90], [180, 90])), direction(*rng.uniform([-180, -90], [180, 90])))
                for s in SIDES}
        rig.look["hidden"] = ("left_elbow",) if rng.random() < 0.15 else ()
        path.append(rig.go(1.0, arms))
        assert not rig.paused
    path = np.vstack(path)
    assert np.abs(np.diff(path, axis=0)).max() <= 1.5 * 0.005 + 1e-9
    assert np.all(path >= model.lower - 1e-6) and np.all(path <= model.upper + 1e-6)
    assert min((gap.gaps(q, 0.45) - MARGINS).min() for q in path[::20]) > -1e-3


def test_one_arm_in_the_way_does_not_stop_the_other(model, gap, clock):
    rig = Rig(model, clock, allows=lambda a, b: gap.allows(a, 0.45, b, 0.45), speed=2.0)
    rig.begin(FORWARD, 8.0)
    bad, good = both(-100, -30, -100, -10), both(0, -45, 0, 20)  # left hand through the own chest
    rig.go(6.0, {"left": bad["left"], "right": good["right"]})
    assert rig.error({"left": good["left"], "right": good["right"]})[1] < 0.02


def test_only_the_chosen_arm_moves(model, clock):
    rig = Rig(model, clock, sides=("right",), hidden=("left_wrist", "left_elbow"))
    rig.c.locked[:7] = True
    path = rig.go(8.0, FORWARD)
    assert np.ptp(path[:, :7], axis=0).max() == 0 and np.ptp(path[:, 7:], axis=0).max() > 0.5


# window and camera process ----------------------------------------------------------------------------------------------
def test_window_shows_robot_and_target(model, clock):
    rig = Rig(model, clock)
    rig.go(1.0, FORWARD)
    view = rig.tracker.views[-1]
    assert view["mode"] == "wait" and "STARTS IN" in view["status"]
    picture = draw(np.zeros((480, 640, 3), np.uint8), landmarks(FORWARD), view, "note")
    assert picture.shape == (480, 940, 3) and picture.any()


def test_refused_options():
    for bad in (["--input", "vision", "--camera", "film.mp4", "--real", "--interface", "x"],
                ["--input", "vision", "--arm-speed", "2"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_missing_camera_is_reported():
    t = Tracker("/nowhere.mp4", window=False)
    try:
        with pytest.raises(RuntimeError, match="cannot open"):
            t.wait()
    finally:
        t.close()


@pytest.mark.skipif(not os.path.exists(MODEL.format("lite")), reason="MediaPipe model not downloaded")
def test_camera_process_on_an_empty_picture(tmp_path):
    film = str(tmp_path / "film.avi")
    writer = cv2.VideoWriter(film, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(60):
        writer.write(np.full((240, 320, 3), 90, np.uint8))
    writer.release()
    t = Tracker(film, "lite", window=False)
    try:
        t.wait()
        poses = []
        while len(poses) < 5 and not t.error:
            poses += t.poses()
        assert all(rows is None for _, rows in poses) and not t.error
    finally:
        t.close()


def test_arms_slow_down_before_the_guard_stops_them(model, gap, clock):
    """An arm stopped at full speed swings on for a few cm, so it must be slow by then."""
    rig = Rig(model, clock, allows=lambda a, b: gap.allows(a, 0.45, b, 0.45), speed=1.5)
    ready = np.array(READY_ARM["left"] + READY_ARM["right"])
    apart = ready.copy()
    apart[[2, 9]] = [0.8, -0.8]
    rig.run(4.0, apart)
    into_each_other = ready.copy()
    into_each_other[[2, 9]] = [-1.2, 1.2]  # both forearms turn inwards
    path = np.vstack([rig.run(0.025, into_each_other) for _ in range(100)])
    speed = np.abs(np.diff(path, axis=0)).max(axis=1) / 0.005
    assert speed.max() > 1.4 and rig.c.blocked
    stop = np.flatnonzero(speed > 1e-6)[-1]
    assert speed[stop] < 0.2 and (gap.gaps(path[-1], 0.45) - MARGINS).min() > -1e-6
    assert (gap.gaps(path[-1], 0.45) - MARGINS).min() < 0.02  # but it does get close
