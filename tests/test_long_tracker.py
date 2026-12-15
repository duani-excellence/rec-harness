"""Headless MuJoCo RGB-D regressions for the long-horizon tracker."""

import json
from hashlib import sha256

import mujoco
import numpy as np
import pytest

from recoverability.native.long_horizon.tracker import MultiObjectTracker
from recoverability.native.perception import Cameras

SIDE = 0.04
TABLE = 0.18
PALETTE = {
    "red": (0.92, 0.06, 0.055, 1),
    "green": (0.04, 0.86, 0.10, 1),
    "blue": (0.05, 0.20, 0.95, 1),
    "yellow": (0.95, 0.85, 0.05, 1),
    "purple": (0.63, 0.07, 0.80, 1),
    "orange": (0.97, 0.48, 0.06, 1),
}
INITIAL = (
    ("red", 0.36, -0.17),
    ("red", 0.63, -0.17),
    ("green", 0.36, 0.0),
    ("blue", 0.63, 0.0),
    ("yellow", 0.37, 0.17),
    ("purple", 0.63, 0.17),
    ("orange", 0.50, 0.085),
)


def _look_at(position):
    back = np.asarray(position) - [0.48, 0, TABLE + 0.03]
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return " ".join(str(v) for v in [*right, *up])


def _xyz(values):
    return " ".join(str(v) for v in values)


def _advance(model, data, count=30):
    for _ in range(count):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)


@pytest.fixture
def scene():
    front = [0.92, -0.45, TABLE + 0.46]
    side = [0.81, 0.47, TABLE + 0.44]
    blocks = "".join(
        f'<body name="block_{index}" pos="{x} {y} {TABLE + SIDE / 2}"><freejoint/>'
        f'<geom type="box" size=".02 .02 .02" mass=".04" '
        f'rgba="{_xyz(PALETTE[color])}" friction=".6 .002 .001"/></body>'
        for index, (color, x, y) in enumerate(INITIAL)
    )
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco model="rgbd_tracker_fixture">
          <option timestep=".002"/>
          <worldbody>
            <geom type="box" pos=".5 0 .09" size=".32 .30 .09" rgba=".48 .50 .53 1"/>
            <camera name="overhead" pos=".48 0 1.10" xyaxes="1 0 0 0 1 0" fovy="42"/>
            <camera name="front" pos="{_xyz(front)}" xyaxes="{_look_at(front)}" fovy="46"/>
            <camera name="side" pos="{_xyz(side)}" xyaxes="{_look_at(side)}" fovy="46"/>
            {blocks}
            <body name="shade" mocap="true" pos="2 2 2">
              <geom type="box" pos="0 0 .064" size=".045 .045 .006" rgba=".18 .20 .22 1"
                    contype="0" conaffinity="0"/>
              <geom type="box" pos=".040 0 .030" size=".005 .045 .034" rgba=".18 .20 .22 1"
                    contype="0" conaffinity="0"/>
              <geom type="box" pos="-.040 0 .030" size=".005 .045 .034" rgba=".18 .20 .22 1"
                    contype="0" conaffinity="0"/>
              <geom type="box" pos="0 .040 .030" size=".045 .005 .034" rgba=".18 .20 .22 1"
                    contype="0" conaffinity="0"/>
              <geom type="box" pos="0 -.040 .030" size=".045 .005 .034" rgba=".18 .20 .22 1"
                    contype="0" conaffinity="0"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    _advance(model, data, 90)
    return model, data, Cameras(model, data, {"camera": {"resolution": 128}}, SIDE)


def _by_id(objects):
    return {obj["track_id"]: obj for obj in objects}


def test_six_colors_two_same_color_cubes_and_deterministic_rgbd(scene):
    _, data, cameras = scene
    first = MultiObjectTracker(cameras, PALETTE, SIDE).observe(data.time)
    second = MultiObjectTracker(cameras, dict(reversed(list(PALETTE.items()))), SIDE).observe(
        data.time
    )
    first_bytes = json.dumps(first, sort_keys=True, allow_nan=False).encode()
    second_bytes = json.dumps(second, sort_keys=True, allow_nan=False).encode()
    assert sha256(first_bytes).digest() == sha256(second_bytes).digest()
    assert len(first) == 7 and len(_by_id(first)) == 7
    assert list(_by_id(first)) == sorted(_by_id(first))
    assert {obj["color"] for obj in first} == set(PALETTE)
    for color, x, y in INITIAL:
        objects = [obj for obj in first if obj["color"] == color]
        hit = min(objects, key=lambda obj: np.linalg.norm(np.asarray(obj["position"])[:2] - [x, y]))
        assert hit["visibility"] == "VISIBLE"
        assert hit["position"] == pytest.approx([x, y, TABLE + SIDE / 2], abs=0.007)
        assert hit["orientation"] is None
        assert hit["class_label"] == "cube"
        assert hit["observation_source"].startswith("rgbd:")


def test_real_occlusion_then_same_identity_and_physical_displacement(scene):
    model, data, cameras = scene
    tracker = MultiObjectTracker(cameras, PALETTE, SIDE)
    original = tracker.observe(data.time)
    left, right = sorted(
        (cube for cube in original if cube["color"] == "red"), key=lambda cube: cube["position"][0]
    )
    left_id, right_id = left["track_id"], right["track_id"]
    data.mocap_pos[model.body("shade").mocapid[0]] = [0.36, -0.17, TABLE]
    _advance(model, data)
    hidden = _by_id(
        tracker.observe(
            data.time, robot_state={"tcp_xyz": [0.36, -0.17, 0.60]}, held_track_id=left_id
        )
    )
    assert hidden[left_id]["visibility"] == "UNKNOWN"
    assert hidden[left_id]["position"] is None and hidden[left_id]["confidence"] == 0
    assert hidden[right_id]["visibility"] == "VISIBLE"

    # Move the tracked free body using an applied wrench while its RGB-D view is blocked.
    source = model.body("block_0").id
    data.xfrc_applied[source, 0] = 0.52
    _advance(model, data, 80)
    data.xfrc_applied[source, 0] = 0.0
    _advance(model, data, 60)
    data.mocap_pos[model.body("shade").mocapid[0]] = [2, 2, 2]
    _advance(model, data)
    found = _by_id(
        tracker.observe(
            data.time, robot_state={"tcp_xyz": [0.42, -0.17, 0.60]}, held_track_id=left_id
        )
    )
    assert set(found) == set(_by_id(original))
    assert found[left_id]["visibility"] == "VISIBLE"
    assert found[left_id]["position"][0] > left["position"][0] + 0.025
    assert found[right_id]["position"] == pytest.approx(right["position"], abs=0.004)


def test_occluded_hold_prediction_does_not_become_an_observation(scene):
    model, data, cameras = scene
    tracker = MultiObjectTracker(cameras, PALETTE, SIDE)
    initial = tracker.observe(data.time)
    left = min(
        (obj for obj in initial if obj["color"] == "red"), key=lambda obj: obj["position"][0]
    )
    track_id = left["track_id"]
    tracker.observe(data.time, robot_state={"tcp_xyz": [0.36, -0.17, 0.60]}, held_track_id=track_id)
    data.mocap_pos[model.body("shade").mocapid[0]] = [0.36, -0.17, TABLE]
    _advance(model, data)
    hidden = _by_id(
        tracker.observe(
            data.time, robot_state={"tcp_xyz": [0.56, -0.17, 0.70]}, held_track_id=track_id
        )
    )
    assert hidden[track_id]["visibility"] == "UNKNOWN"
    assert hidden[track_id]["position"] is None and hidden[track_id]["confidence"] == 0
