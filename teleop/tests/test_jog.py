"""Moving a hand with keyboard or SpaceMouse: Jog and ArmController together, without DDS, on a fake clock."""
import numpy as np
import pinocchio as pin
import pytest

from r1d_teleop.clearance import MARGIN, MARGINS
from r1d_teleop.constants import ARM_SLOTS
from r1d_teleop.sources.jog import Jog
from test_offline import READY, REST, ArmRig, clock, gap, model  # noqa: F401 (the last three are fixtures)


class JogRig(ArmRig):
    """Jog and ArmController together, at 40 and 200 Hz."""

    def __init__(self, model, clock, pose=READY, allows=None):
        super().__init__(model, clock)
        self.model = model
        self.q[ARM_SLOTS] = pose
        self.state(), self.c.engage()
        self.c.allows = allows or self.c.allows
        self.c.start()
        self.key = ("left", np.zeros(6), False)
        self.jog = lambda: self.key  # this rig is also the keyboard
        self.source = Jog(self.c, model, self, clock=clock, log=lambda text: None)
        self.go(0.025)

    def go(self, seconds, twist=(0,) * 6, side="left", ready=False):
        self.key = (side, np.array(twist, float), ready)
        return np.vstack([self.run(0.025, self.source.read().arms) for _ in range(int(seconds * 40))])

    def hand(self, side="left"):
        return self.model.forward(self.q[ARM_SLOTS])[side == "right"]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("sign", [1, -1])
def test_hand_moves_straight_and_stops(model, clock, side, axis, sign):
    rig = JogRig(model, clock)
    other = "right" if side == "left" else "left"
    before, untouched = rig.hand(side), rig.hand(other)
    rig.go(0.5, side=side)
    assert np.allclose(rig.hand(side), before, atol=1e-6)  # switching on moves nothing
    twist = np.zeros(6)
    twist[axis] = sign
    rig.go(1.0, twist, side)
    rig.go(0.3, side=side)
    after = rig.hand(side)
    moved = np.concatenate([after[:3, 3] - before[:3, 3], pin.log3(after[:3, :3] @ before[:3, :3].T)])
    full = np.array([0.1] * 3 + [0.4] * 3)  # distance after one second at full speed, less while speeding up
    assert 0.8 * full[axis] < sign * moved[axis] < 1.05 * full[axis]
    moved[axis] = 0
    assert np.abs(moved[:3]).max() < 0.004 and np.abs(moved[3:]).max() < 0.03, moved
    assert np.allclose(rig.hand(other), untouched, atol=1e-6)
    rig.go(1.0, side=side)
    assert np.allclose(rig.hand(side), after, atol=1e-5)  # and stays


def test_pushed_spacemouse_has_to_be_let_go_first(model, clock):
    rig = JogRig(model, clock)
    rig.source.start()  # switched on while the cap is already pushed
    before = rig.hand()
    rig.go(1.0, [1, 0, 0, 0, 0, 0])
    assert np.allclose(rig.hand(), before, atol=1e-6)
    rig.go(0.1)
    rig.go(1.0, [1, 0, 0, 0, 0, 0])
    assert rig.hand()[0, 3] > before[0, 3] + 0.07


def test_ready_pose_from_hanging_arms(model, clock):
    rig = JogRig(model, clock, REST)
    rig.go(1.0, ready=True)
    halfway = rig.q[ARM_SLOTS].copy()
    rig.go(0.5)
    assert np.allclose(rig.q[ARM_SLOTS], halfway, atol=0.02)  # only while the key is held
    path = rig.go(4.0, ready=True)
    assert np.allclose(path[-1], np.r_[READY[:7], REST[7:]], atol=1e-3)
    assert np.abs(np.diff(path, axis=0)).max() < 0.5 * 0.025  # no jump


def test_end_of_reach_does_not_wind_up(model, clock):
    rig = JogRig(model, clock)
    path = rig.go(8.0, [1, 0, 0, 0, 0, 0])  # 80 cm forward: out of reach
    assert np.all(path[-1] >= model.lower - 1e-6) and np.all(path[-1] <= model.upper + 1e-6)
    x = rig.hand()[0, 3]
    rig.go(1.0, [-1, 0, 0, 0, 0, 0])
    assert rig.hand()[0, 3] < x - 0.03  # comes back at once, though a stretched arm needs much joint motion for it


@pytest.mark.parametrize("axis, sign", [(0, 1), (1, 1), (1, -1), (2, 1), (2, -1)])
def test_no_sideways_sliding_at_the_end_of_reach(model, clock, axis, sign):
    rig = JogRig(model, clock)
    start, twist = rig.hand()[:3, 3], np.zeros(6)
    twist[axis] = sign
    off = 0.0
    for _ in range(32):
        rig.go(0.25, twist)
        moved = rig.hand()[:3, 3] - start
        moved[axis] = 0
        off = max(off, np.linalg.norm(moved))
    assert off < 0.03, off


@pytest.mark.parametrize("seed", range(5))
def test_random_keys_stay_safe(model, gap, clock, seed):
    """A minute of random driving each: no jump, limits kept, nothing closer to the robot's body than allowed."""
    rng, lift = np.random.default_rng(seed), 0.45
    rig = JogRig(model, clock, allows=lambda a, b: gap.allows(a, lift, b, lift))
    worst, blocked = 1.0, 0
    for _ in range(30):
        twist = np.zeros(6)
        twist[rng.integers(6)] = rng.choice([-1, 1])
        path = rig.go(2.0, twist, rng.choice(["left", "right"]))
        assert np.abs(np.diff(path, axis=0)).max() <= 0.005 + 1e-9  # 1 rad/s
        assert np.all(path >= model.lower - 1e-6) and np.all(path <= model.upper + 1e-6)
        worst = min(worst, min((gap.gaps(q, lift) - MARGINS).min() for q in path[::40]))
        blocked += rig.c.blocked
    assert worst > -1e-3 and blocked < 30, (worst, blocked)


def test_hand_cannot_be_pushed_into_the_chest(model, gap, clock):
    rig = JogRig(model, clock, allows=lambda a, b: gap.allows(a, 0.45, b, 0.45))
    rig.go(1.0, [0, 0, 1, 0, 0, 0])
    rig.go(6.0, [0, -1, 0, 0, 0, 0])
    assert gap.gaps(rig.q[ARM_SLOTS], 0.45)[4] >= MARGIN - 1e-3 and rig.c.blocked  # stopped by the other arm
    rig.go(0.2)
    y = rig.hand()[1, 3]
    rig.go(1.0, [0, 1, 0, 0, 0, 0])
    assert rig.hand()[1, 3] > y + 0.05 and not rig.c.blocked  # and free to leave
