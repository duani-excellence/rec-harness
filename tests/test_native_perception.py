import mujoco
import numpy as np

from recoverability.native.perception import Cameras, png


def test_calibrated_camera_reads_visible_surfaces():
    xml = """<mujoco><worldbody>
        <camera name="overhead" pos="0 0 1"/>
        <camera name="front" pos="0.05 -0.05 1"/>
        <camera name="side" pos="-0.05 0.05 1"/>
        <geom type="plane" size="2 2 .01" rgba="0.5 0.5 0.5 1"/>
        <body pos=".12 -.06 .02"><geom type="box" size=".02 .02 .02" rgba="1 .1 .1 1"/></body>
        </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cameras = Cameras(m, d, {"camera": {"resolution": 128}}, 0.04)
    assert np.allclose(cameras.locate("red"), [0.12, -0.06, 0.02], atol=0.004)
    assert cameras.locate("green") is None
    assert png(cameras.frame("front").rgb).startswith(b"\x89PNG\r\n\x1a\n")
