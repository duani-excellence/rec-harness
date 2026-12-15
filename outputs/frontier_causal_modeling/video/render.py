"""Render synchronized views of recorded poses and the native per-frame layer test."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from recoverability.native.long_horizon import score
from recoverability.native.long_horizon.specs import load_task_config, setup
from recoverability.native.long_horizon.world import TabletopWorld

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    bundle = (
        Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/python"
    )
    sys.path.append(str(bundle / "lib/python3.12/site-packages"))
    from PIL import Image, ImageDraw, ImageFont

CONFIG = load_task_config("ordered_tower")
ORDER = CONFIG["goal"]["stacks"]["tower"]["bottom_to_top"]
W, H = 1920, 1080
PAN_W, PAN_H = 1196, 852
DETAIL_W = W - PAN_W - 6
FPS = 40
SPEED = 2
INK = "#102334"
WHITE = "#eef4f6"
DIM = "#a8bec9"
ACCENT = "#88d9c4"
COLORS = ["#ee5449", "#49ce72", "#568ee5", "#f4d447", "#bc87f0", "#ff9953"]


def camera(target, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = target
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def style(model):
    """Only presentation settings in a separate, render-only scene."""
    model.vis.global_.offwidth = PAN_W
    model.vis.global_.offheight = PAN_H
    model.vis.quality.offsamples = 4
    model.vis.quality.shadowsize = 2048
    model.geom_matid[model.geom("floor").id] = -1
    model.geom_rgba[model.geom("floor").id] = [0.17, 0.23, 0.29, 1.0]
    model.geom_rgba[model.geom("tabletop").id] = [0.48, 0.55, 0.59, 1.0]
    model.light_castshadow[:] = 0
    model.light_castshadow[0] = 1
    model.light_pos[0] = [0.15, -0.85, 1.7]
    model.light_dir[0] = [0.12, 0.39, -0.91]
    model.light_diffuse[0] = [0.65, 0.64, 0.60]
    model.light_diffuse[1:] = [0.19, 0.22, 0.26]
    model.light_specular[:] = [0.06, 0.06, 0.06]
    model.vis.headlight.diffuse[:] = [0.35, 0.35, 0.35]
    model.vis.headlight.ambient[:] = [0.30, 0.30, 0.30]


def views(renderer, data, opt):
    wide = camera([0.340, 0.0, 0.365], 1.26, 132, -23)
    detail = camera([0.480, 0.0, 0.329], 0.516, 248, -12)
    frames = []
    for cam in (wide, detail):
        renderer.update_scene(data, camera=cam, scene_option=opt)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        frames.append(Image.fromarray(renderer.render()))
    left = (PAN_W - DETAIL_W) // 2
    return frames[0], frames[1].crop((left, 0, left + DETAIL_W, PAN_H))


class Monitor:
    def __init__(self, seed, status, plan, records):
        family = "/System/Library/Fonts/Hiragino Sans GB.ttc"
        self.title = ImageFont.truetype(family, 38, index=1)
        self.regular = ImageFont.truetype(family, 27)
        self.bold = ImageFont.truetype(family, 29, index=1)
        self.mono = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", 27)
        self.badge = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf", 22)
        self.seed = seed
        self.status = status
        self.shift = (
            "    ".join(
                f"第{layer}层 {axis} {value:+g} mm"
                for layer, offsets in enumerate(plan, 1)
                for axis, value in zip("XYZ", offsets, strict=True)
                if value
            )
            or "原定计划"
        )
        self.stages = []
        now = 0.0
        for entry in records:
            if entry["name"] == "phase":
                label, meta = entry["args"]
                if label == "pick":
                    self.stages.append((now, f"搬运第{meta['index']}层"))
                elif label in ("failed", "policy_completed"):
                    self.stages.append((now, "末态观测"))
            else:
                result = entry["result"]
                now = result.get("observation", result)["sim_time"]

    def overlay(self, images, instant, elapsed, layers, final):
        frame = Image.new("RGB", (W, H), INK)
        frame.paste(images[0], (0, 104))
        frame.paste(images[1], (PAN_W + 6, 104))
        d = ImageDraw.Draw(frame)
        d.text((36, 50), "六层有序塔", font=self.title, fill=WHITE, anchor="lm")
        phase = next(
            (name for t, name in reversed(self.stages) if t <= instant + 1e-8), "初态"
        )
        d.text((268, 50), phase, font=self.regular, fill=ACCENT, anchor="lm")
        d.text(
            (PAN_W - 36, 50),
            "放置指令偏移    " + self.shift,
            font=self.regular,
            fill=WHITE,
            anchor="rm",
        )
        d.text((PAN_W + 38, 50), "塔身特写", font=self.bold, fill=WHITE, anchor="lm")
        d.text(
            (W - 40, 50),
            f"SEED {self.seed}    {SPEED}×",
            font=self.mono,
            fill=DIM,
            anchor="rm",
        )
        margin = 36
        d.text((margin, 1007), "仿真时间", font=self.regular, fill=DIM, anchor="lm")
        d.text(
            (margin + 150, 1007),
            f"{instant:06.3f} s",
            font=self.mono,
            fill=WHITE,
            anchor="lm",
        )
        d.text(
            (510, 1007), "当前满足层位与支撑", font=self.regular, fill=DIM, anchor="lm"
        )
        d.text(
            (800, 1007), f"{sum(layers)} / 6", font=self.mono, fill=WHITE, anchor="lm"
        )
        for i, valid in enumerate(layers):
            x = 955 + i * 68
            d.rounded_rectangle(
                (x, 987, x + 52, 1028), 8, fill=COLORS[i] if valid else "#253c4f"
            )
            d.text(
                (x + 26, 1006),
                str(i + 1),
                font=self.badge,
                fill=INK if valid else DIM,
                anchor="mm",
            )
        if final:
            label = "严格评分通过" if self.status else "严格评分未通过"
            d.text(
                (W - 40, 1007),
                label,
                font=self.bold,
                fill=ACCENT if self.status else "#ffaf8e",
                anchor="rm",
            )
        else:
            d.text(
                (W - 40, 1007), "由底层至顶层", font=self.regular, fill=DIM, anchor="rm"
            )
        d.rectangle((margin, 1058, W - margin, 1063), fill="#36556b")
        d.rectangle(
            (margin, 1058, margin + int((W - 2 * margin) * elapsed), 1063), fill=ACCENT
        )
        return frame


def load(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def render(source, dest, preview):
    spec = json.loads((source / "spec.json").read_bytes())
    seed = spec["seed"]
    physics = source / "trajectories/trial/physics.jsonl.gz"
    rows = load(physics)
    recorded = json.loads((source / "result.json").read_bytes())
    samples = score._samples(CONFIG, rows)
    result = score.evaluate(CONFIG, rows)
    assert result == recorded["score"] and len(rows) == len(samples)
    times = np.array([s.time for s in samples])
    seconds = times[-1] - times[0]
    schedule = np.linspace(times[0], times[-1], round(seconds * FPS / SPEED) + 1)
    ids = [int(np.abs(times - t).argmin()) for t in schedule]
    if preview:
        ids = [ids[0], ids[len(ids) // 2], ids[-1]]
    monitor = Monitor(
        seed, result["success"], spec["plan"], load(source / "calls.jsonl.gz")
    )
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    source_layout = setup(CONFIG, seed)
    # No robot commands or rollouts. Start from the first recorded frame.
    with TabletopWorld(
        "ordered_tower",
        seed,
        dict(CONFIG, settle_seconds=0.0),
        source_layout,
        CONFIG["palette"],
    ) as world:
        style(world.model)
        data = world.data
        mapping = []
        max_error = 0.0
        with mujoco.Renderer(world.model, height=PAN_H, width=PAN_W) as renderer:
            if not preview:
                command = [
                    shutil.which("ffmpeg"),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{W}x{H}",
                    "-r",
                    str(FPS),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(dest),
                ]
                process = subprocess.Popen(command, stdin=subprocess.PIPE)
            try:
                for frame_no, idx in enumerate(ids):
                    row = rows[idx]
                    data.qpos[:] = row["qpos"]
                    data.qvel[:] = row["qvel"]
                    data.ctrl[:] = row["ctrl"]
                    data.time = row["sim_time"]
                    mujoco.mj_forward(world.model, data)
                    for obj, obj_state in row["objects"].items():
                        pos = data.body(obj).xpos
                        max_error = max(
                            max_error,
                            float(np.max(np.abs(pos - obj_state["position"]))),
                        )
                    if max_error > 1e-7:
                        raise ValueError(
                            f"Pose mismatch greater than 100 nm at {data.time}"
                        )
                    current = score._stack_layers(
                        samples[idx], CONFIG["goal"]["stacks"], CONFIG
                    )
                    ordered = [current[k] for k in ORDER]
                    image = monitor.overlay(
                        views(renderer, data, options),
                        data.time,
                        (data.time - times[0]) / seconds,
                        ordered,
                        idx == ids[-1],
                    )
                    if preview:
                        image.save(dest.with_name(f"{dest.stem}-{frame_no}.png"))
                    else:
                        process.stdin.write(image.tobytes())
                    mapping.append([idx, data.time, sum(ordered)])
                if not preview:
                    for _ in range(FPS * 2):
                        process.stdin.write(image.tobytes())
                        mapping.append(mapping[-1])
            finally:
                if not preview:
                    process.stdin.close()
                    if process.wait():
                        raise RuntimeError("Failed to encode video")
    if preview:
        return
    metadata = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,duration,nb_frames",
            "-of",
            "json",
            str(dest),
        ]
    )
    video = json.loads(metadata)["streams"][0]
    assert int(video["nb_frames"]) == len(mapping) and (
        video["width"],
        video["height"],
    ) == (W, H)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(dest), "-f", "null", "-"],
        check=True,
    )
    return dict(
        source=spec["name"],
        seed=seed,
        command_offsets_mm=spec["plan"],
        source_sha256=hashlib.sha256(physics.read_bytes()).hexdigest(),
        strict_score=result,
        sim_start_s=times[0],
        sim_end_s=times[-1],
        playback_speed=SPEED,
        terminal_hold_s=2,
        encoded=video,
        decoded=True,
        max_abs_body_position_error_m=max_error,
        frame_fields=["physics_row_0_based", "sim_time_s", "valid_layers"],
        frame_sources=mapping,
        video_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    meta = render(args.source, args.output, args.preview)
    if meta:
        with args.output.with_suffix(".json").open("x") as output:
            print(json.dumps(meta, ensure_ascii=False, indent=2), file=output)
