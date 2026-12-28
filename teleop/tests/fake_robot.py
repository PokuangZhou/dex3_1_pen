"""The simulator plus a stand-in for the robot's own motion service: while its mode is "ai", it holds the arms itself."""
import json
import threading
import time

from unitree_sdk2py.comm.motion_switcher.motion_switcher_api import (MOTION_SWITCHER_API_ID_CHECK_MODE,
                                                                     MOTION_SWITCHER_API_ID_RELEASE_MODE,
                                                                     MOTION_SWITCHER_API_ID_SELECT_MODE,
                                                                     MOTION_SWITCHER_API_VERSION,
                                                                     MOTION_SWITCHER_SERVICE_NAME)
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.rpc.server import Server
from unitree_sdk2py.utils.crc import CRC

from r1d_teleop.constants import COMMANDED_SLOTS
from r1d_teleop.robot import lowcmd_message
from r1d_teleop.sim import MODE_MACHINE, Sim, SimBridge


class MotionService(Server):
    def __init__(self):
        super().__init__(MOTION_SWITCHER_SERVICE_NAME)
        self.mode = "ai"
        self._SetApiVersion(MOTION_SWITCHER_API_VERSION)
        for api, handler in ((MOTION_SWITCHER_API_ID_CHECK_MODE, lambda _: (0, json.dumps({"form": "0", "name": self.mode}))),
                             (MOTION_SWITCHER_API_ID_RELEASE_MODE, lambda _: self.change("", "released")),
                             (MOTION_SWITCHER_API_ID_SELECT_MODE,
                              lambda p: self.change(json.loads(p)["name"], "selected " + json.loads(p)["name"]))):
            self._RegistHandler(api, handler, False)

    def change(self, mode, text):
        self.mode = mode
        print(text, flush=True)
        return 0, ""


sim = Sim(0.45)
bridge = SimBridge(sim)
service = MotionService()
service.Start()
pub = ChannelPublisher("rt/lowcmd", LowCmd_)
pub.Init()
hold = sim.data.qpos[sim.q_body].copy()


def vendor():
    crc = CRC()
    while True:
        if service.mode:
            pub.Write(lowcmd_message(hold, [0.0] * len(COMMANDED_SLOTS), MODE_MACHINE, crc))
        time.sleep(0.01)


threading.Thread(target=vendor, daemon=True).start()
print("running", flush=True)
bridge.run()
