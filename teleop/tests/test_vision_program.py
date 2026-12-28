"""The real program with camera input, against the simulator. Needs a video of a person whose arms and hips are visible:

    R1D_TEST_CLIP=/path/to/video.mp4 ./run.sh test tests/test_vision_program.py
"""
import os
import signal
import subprocess
import time

import pytest

import test_real_path
from test_program import Program, arm_angles, assert_clean

CLIP = os.environ.get("R1D_TEST_CLIP", "")
needs_clip = pytest.mark.skipif(not CLIP, reason="R1D_TEST_CLIP is not set")


def camera_process(p):
    out = subprocess.run(["pgrep", "-P", str(p.app.pid), "-f", "spawn_main"], capture_output=True, text=True).stdout.split()
    assert len(out) == 1, out
    return int(out[0])


def follow(p):
    p.expect("The arms hold still. ENTER")
    before = arm_angles()
    p.type("\n")
    p.expect("following the operator", 30)
    time.sleep(4.0)
    assert abs(arm_angles() - before).max() > 0.4
    return before


@needs_clip
def test_follow_pause_and_quit():
    with Program(0.45, "--input", "vision", "--camera", CLIP, "--no-window") as p:
        follow(p)
        p.type(" ")
        p.expect("paused: arms hold still")
        time.sleep(0.5)
        still = arm_angles()
        assert abs(arm_angles() - still).max() < 0.02
        p.type("q")
        assert p.app.wait(30) == 0
        assert arm_angles()[[3, 10]].min() > 1.2  # hanging
        assert "Traceback" not in p.text and "WARNING" not in p.text and "FAULT" not in p.text, p.text


@needs_clip
@pytest.mark.parametrize("how", [signal.SIGSTOP, signal.SIGKILL])
def test_camera_process_hangs_or_dies(how):
    with Program(0.45, "--input", "vision", "--camera", CLIP, "--no-window") as p:
        follow(p)
        os.kill(camera_process(p), how)
        p.expect("paused: ", 3)
        time.sleep(0.5)
        still = arm_angles()
        assert abs(arm_angles() - still).max() < 0.02
        p.type("q")
        assert p.app.wait(30) == 0  # lowers the arms as always
        assert arm_angles()[[3, 10]].min() > 1.2
        assert "Traceback" not in p.text and "FAULT" not in p.text, p.text


@needs_clip
def test_rehearsal_on_the_stand_in_robot(monkeypatch):
    """--real with one arm; only the camera itself is replaced by the video."""
    camera = f"import r1d_teleop.sources.camera as c; c.Tracker = lambda s, *a, T=c.Tracker, **k: T({CLIP!r}, *a, **k)\nsys.exit("
    monkeypatch.setattr(test_real_path, "PATCHED", test_real_path.PATCHED.replace("sys.exit(", camera))
    with test_real_path.Rehearsal("--input", "vision", "--no-window", "--arm", "right", "--arm-speed", "0.3") as p:
        p.expect("Type 'yes'")
        p.type("yes\n")
        before = follow_one(p)
        p.type("q")
        p.expect("Q again")
        p.type("q")
        assert p.app.wait(40) == 0, p.text
        assert abs(arm_angles() - before)[:7].max() < 0.05
        time.sleep(0.3)
        assert_clean(p)
        assert p.events() == ["released", "selected ai"]


def follow_one(p):
    p.expect("The arms hold still. ENTER")
    before = arm_angles()
    p.type("\n")
    p.expect("following the operator", 30)
    time.sleep(4.0)
    moved = abs(arm_angles() - before)
    assert moved[7:].max() > 0.4 and moved[:7].max() < 0.05, moved
    return before


def test_without_a_camera_nothing_is_touched():
    from r1d_teleop.sources.camera import RealSense
    try:
        RealSense().close()
    except RuntimeError:
        with test_real_path.Rehearsal("--input", "vision") as p:
            p.expect("Type 'yes'")
            p.type("yes\n")
            assert p.app.wait(30) == 1
            assert "no RealSense camera found" in p.text and "Traceback" not in p.text and "lowering" not in p.text, p.text
            assert p.events() == []
    else:
        pytest.skip("a RealSense camera is plugged in")
