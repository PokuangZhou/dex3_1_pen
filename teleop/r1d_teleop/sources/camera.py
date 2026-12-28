"""Watches the operator: camera -> MediaPipe Pose -> 3D landmarks, plus the window that shows it all.

Runs as a separate process (class Tracker), so that neither a slow picture nor a crash can disturb the arm commands.
Alone, to check the camera without any robot or simulator:

    ./run.sh camera
"""
import argparse
import multiprocessing
import os
import signal
import sys
import time

import numpy as np

from ..constants import ROOT
from ..retarget import NAMES

MODEL = os.path.join(ROOT, "assets", "models", "pose_landmarker_{}.task")
MEDIAPIPE_ROWS = (11, 12, 13, 14, 15, 16, 23, 24)  # NAMES in MediaPipe's list of 33 landmarks
WIDTH, HEIGHT = 640, 480
SILENT_S = 3.0  # a camera without pictures for this long has failed
BONES = (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
         ("right_shoulder", "right_hip"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
         ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"))
WINDOW_KEYS = {13: "\n", 10: "\n", 32: " ", ord("q"): "q"}  # the same as in the terminal
GREEN, RED, ORANGE, WHITE, GREY = (90, 210, 90), (70, 70, 235), (40, 160, 255), (240, 240, 240), (110, 110, 110)


# cameras: latest() -> (BGR picture, time it arrived), or None if there is no new one yet ------------------------------
class RealSense:
    """Colour stream only."""

    def __init__(self):
        import pyrealsense2 as rs
        devices = list(rs.context().query_devices())
        if not devices:
            raise RuntimeError("no RealSense camera found: is it plugged in, with its own USB 3 cable?")
        info = lambda d, what: d.get_info(what) if d.supports(what) else "?"
        self.pipe = rs.pipeline()
        for fps in (60, 30):  # 60 has less delay, but needs USB 3
            config = rs.config()
            config.enable_device(devices[0].get_info(rs.camera_info.serial_number))
            config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, fps)
            try:
                profile = self.pipe.start(config)
                break
            except RuntimeError as e:
                error = e
        else:
            if "busy" in str(error):
                raise RuntimeError("another program is using the camera. Close it first, for example the window of "
                                   "./run.sh camera (press Q in it)")
            raise RuntimeError(f"the RealSense camera does not start: {error}")
        self.name = (f"{info(devices[0], rs.camera_info.name)}, USB {info(devices[0], rs.camera_info.usb_type_descriptor)}, "
                     f"{fps} pictures/s")
        for sensor in profile.get_device().query_sensors():  # keep the rate up in dim light
            if sensor.is_color_sensor() and sensor.supports(rs.option.auto_exposure_priority):
                sensor.set_option(rs.option.auto_exposure_priority, 0)

    def latest(self):
        frames = self.pipe.poll_for_frames()
        newest = None
        while frames:
            newest, frames = frames, self.pipe.poll_for_frames()
        color = newest.get_color_frame() if newest else None
        return (np.asanyarray(color.get_data()).copy(), time.monotonic()) if color else None

    def close(self):
        self.pipe.stop()


class Video:
    """Another webcam (number) or a video file, which plays at its own speed."""

    def __init__(self, source):
        import cv2
        self.live = source.isdigit()
        self.cap = cv2.VideoCapture(int(source) if self.live else source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera or video {source!r}")
        self.name = f"camera {source}" if self.live else source
        self.period = 0 if self.live else 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.start, self.count = None, 0

    def latest(self):
        if not self.live:
            self.start = self.start or time.monotonic()  # play from the first time somebody looks
            due = int((time.monotonic() - self.start) / self.period)
            if due < self.count:
                return None
            while self.count < due and self.cap.grab():  # too late for these
                self.count += 1
        ok, picture = self.cap.read()
        self.count += 1
        return (picture, time.monotonic()) if ok else None

    def close(self):
        self.cap.release()


# MediaPipe ------------------------------------------------------------------------------------------------------------
class Pose:
    def __init__(self, model):
        path = MODEL.format(model)
        if not os.path.exists(path):
            raise RuntimeError(f"{path} is missing; ./setup.sh downloads it")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path), running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.6, min_pose_presence_confidence=0.6, min_tracking_confidence=0.6))
        self._stamp = -1

    def __call__(self, bgr, t):
        """8x6: x, y, z in m (camera axes), visibility, x, y in the picture (0 to 1). None if nobody is seen."""
        self._stamp = max(self._stamp + 1, int(t * 1000))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1]))
        found = self.landmarker.detect_for_video(image, self._stamp)
        if not found.pose_world_landmarks:
            return None
        rows = []
        for i in MEDIAPIPE_ROWS:
            w, p = found.pose_world_landmarks[0][i], found.pose_landmarks[0][i]
            inside = 0 <= p.x <= 1 and 0 <= p.y <= 1  # MediaPipe also guesses what is outside the picture
            rows.append((w.x, w.y, w.z, p.visibility if inside else 0.0, p.x, p.y))
        return np.array(rows)

    def close(self):
        self.landmarker.close()


# the window -----------------------------------------------------------------------------------------------------------
def draw(picture, pose, view, note):
    """Left: the picture with the skeleton. Right: robot from the front and from its left side, target in orange."""
    import cv2
    scale = HEIGHT / picture.shape[0]
    picture = cv2.resize(picture, None, fx=scale, fy=scale) if scale != 1 else picture
    h, w = picture.shape[:2]
    text = lambda img, s, at, color=WHITE, size=0.5: cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1,
                                                                 cv2.LINE_AA)
    if pose is not None:
        at = {n: (int(r[4] * w), int(r[5] * h)) for n, r in zip(NAMES, pose)}
        good = {n: r[3] > 0.5 for n, r in zip(NAMES, pose)}
        for a, b in BONES:
            cv2.line(picture, at[a], at[b], GREEN if good[a] and good[b] else RED, 3, cv2.LINE_AA)
        for n in NAMES:
            cv2.circle(picture, at[n], 5, WHITE if good[n] else RED, -1, cv2.LINE_AA)
    panel = np.full((h, 300, 3), 30, np.uint8)
    text(panel, "robot (white), target (orange)", (10, 20))
    if view:
        px = 210.0  # pixels per m
        for (cx, cy), axis, title in (((150, 145), 1, "from the front"), ((110, 370), 0, "from its left side")):
            spot = lambda p, axis=axis, cx=cx, cy=cy: (int(cx + px * p[axis]), int(cy - px * (p[2] - 0.1)))
            text(panel, title, (10, cy - 95), GREY, 0.45)
            half = 0.1 if axis else 0.07
            cv2.rectangle(panel, spot((-half, -half, 0.26)), spot((half, half, -0.05)), GREY, 1)
            cv2.circle(panel, spot((0, 0, 0.36)), 14, GREY, 1, cv2.LINE_AA)
            for arms, color, thick in ((view["target"], ORANGE, 5), (view["robot"], WHITE, 2)):
                for arm in arms:
                    if arm is not None:
                        for a, b in zip(arm, arm[1:]):
                            cv2.line(panel, spot(a), spot(b), color, thick, cv2.LINE_AA)
                        cv2.circle(panel, spot(arm[-1]), thick + 2, color, -1, cv2.LINE_AA)
        color = {"on": GREEN, "off": RED}.get(view["mode"], ORANGE)
        cv2.rectangle(picture, (0, 0), (w, 34), (0, 0, 0), -1)
        text(picture, view["status"], (10, 23), color, 0.6)
        for k, line in enumerate(view["lines"]):
            text(picture, line, (10, 56 + 20 * k), ORANGE)
    text(picture, note, (10, h - 12), WHITE, 0.45)
    return np.hstack([picture, panel])


# the process ----------------------------------------------------------------------------------------------------------
def watch(out, views, source, model, window):
    """Body of the tracker process. Sends ("ready", name), ("pose", time, rows or None), ("key", key), ("error", text)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the main program, which still needs to lower the arms
    camera = estimate = None
    try:
        camera = RealSense() if source == "realsense" else Video(source)
        noise = os.dup(2)  # MediaPipe reports its start in many lines
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        estimate = Pose(model)
        estimate(np.zeros((HEIGHT, WIDTH, 3), np.uint8), 0.0)
        os.dup2(noise, 2)
        out.send(("ready", camera.name))
        view, heard, times = None, time.monotonic(), [time.monotonic()]
        while True:
            taken = camera.latest()
            if taken is None:
                if time.monotonic() - heard > SILENT_S:
                    raise RuntimeError("the camera sends no pictures any more")
                if views.poll(0.002):
                    view = views.recv()
                    if view == "stop":
                        return
                continue
            picture, heard = taken
            pose = estimate(picture, heard)
            out.send(("pose", heard, pose))
            while views.poll():
                view = views.recv()
                if view == "stop":
                    return
            times = times[-30:] + [time.monotonic()]
            if window:
                import cv2
                note = (f"{(len(times) - 1) / (times[-1] - times[0]):.0f} pictures/s, "
                        f"{(times[-1] - heard) * 1000:.0f} ms to find the pose   ENTER on/off   SPACE stop   Q quit")
                cv2.imshow("R1-D camera teleoperation", draw(picture, pose, view, note))
                key = WINDOW_KEYS.get(cv2.waitKey(1) & 0xFF)
                if key:
                    out.send(("key", key))
    except (BrokenPipeError, EOFError, ConnectionResetError):
        pass  # the main program is gone
    except Exception as e:  # noqa: BLE001 - whatever it is, the main program must hear about it and stop the arms
        try:
            out.send(("error", str(e) or type(e).__name__))
        except OSError:
            pass
    finally:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # MediaPipe also reports its end
        for part in (estimate, camera):
            if part:
                part.close()


class Tracker:
    """The tracker process, seen from the main program."""

    def __init__(self, source="realsense", model="full", window=True, on_key=lambda key: None):
        context = multiprocessing.get_context("spawn")
        self._in, out = context.Pipe(duplex=False)
        views, self._views = context.Pipe(duplex=False)
        self.on_key, self.error, self.name = on_key, None, None
        self._listening = False
        self._process = context.Process(target=watch, args=(out, views, source, model, window), daemon=True)
        self._process.start()
        out.close(), views.close()

    def wait(self, timeout=20.0):
        """Until the camera and MediaPipe are running."""
        end = time.monotonic() + timeout
        while self.name is None:
            self.poses()
            if self.error or time.monotonic() > end:
                raise RuntimeError(self.error or "the camera does not start")
            time.sleep(0.02)

    def poses(self):
        """New results since the last call: [(time, rows or None)]."""
        out = []
        try:
            while self.error is None and self._in.poll():
                kind, *rest = self._in.recv()
                self._listening = True
                if kind == "pose":
                    out.append(tuple(rest))
                elif kind == "key":
                    self.on_key(rest[0])
                elif kind == "ready":
                    self.name = rest[0]
                else:
                    self.error = rest[0]
        except (EOFError, OSError):
            self.error = self.error or "the camera program has stopped"
        return out

    def show(self, view):
        """At most one view per message from the process: if it hangs, sending must not hang the main program too."""
        if not self._listening and view != "stop":
            return
        self._listening = False
        try:
            self._views.send(view)
        except OSError:
            pass

    def close(self):
        self.show("stop")
        self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.kill()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="realsense", help="realsense (default), a webcam number, or a video file")
    p.add_argument("--pose-model", choices=["lite", "full"], default="full")
    args = p.parse_args()
    keys = []
    tracker = Tracker(args.camera, args.pose_model, on_key=keys.append)
    try:
        tracker.wait()
        print(f"{tracker.name}. Q in the window or Ctrl+C here to stop.")
        while "q" not in keys and not tracker.error:
            tracker.poses()
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    except RuntimeError:
        pass
    finally:
        tracker.close()
    if tracker.error:
        print(f"error: {tracker.error}")
    return 1 if tracker.error else 0


if __name__ == "__main__":
    sys.exit(main())
