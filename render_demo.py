"""Render the 19.9 s silent demo from fresh MuJoCo simulations. Requires ffmpeg."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

import five_eval as rig
import robot
import social

W, H, FPS, STRIDE, HZ = social.W, social.H, social.FPS, social.STRIDE, social.HZ
# (group, seed, frames in clip, frames before impact, eye, target, field of view)
CLIPS = (
    ("full", 918240611, 154, 32, (0.11, -1.18, 1.51), (-0.015, 0.10, 0.115), 33.1),
    ("full", 918240711, 172, 31, (-1.65, -0.19, 1.86), (-0.137, 0.058, 0.13), 28),
    ("dense", 918240612, 148, 34, (-0.21, -1.09, 1.63), (-0.015, 0.095, 0.188), 36.8),
)


def title(rows):
    wins = sum(int(r["ok"]) for r in rows)
    card = Image.new("RGB", (W * 2, H * 2), "white")
    draw = ImageDraw.Draw(card)

    def label(y, size, message, color, bold=False):
        font = "arialbd.ttf" if bold else "arial.ttf"
        try:
            f = ImageFont.truetype(font, size * 2)
        except OSError:
            f = ImageFont.truetype(
                "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size * 2
            )
        social.center(draw, W, y * 2, message, f, color)

    label(235, 141, f"{len(rig.SOURCE):,} bytes", "#161617", True)
    label(
        360,
        39,
        f"{len(rig.SOURCE.splitlines())} lines of Python    ·    Single RGB frame    ·    MuJoCo",
        "#505053",
    )
    label(574, 132, f"{wins / len(rows):.2%}", "#c43813", True)
    label(697, 41, f"{wins} / {len(rows)} randomized shots", "#505053")
    return card.resize((W, H), Image.Resampling.LANCZOS).tobytes()


def frames(rows):
    intro = title(rows)
    for _ in range(2 * FPS):
        yield intro

    # The four opening shots use the separate director in social.py.
    for i, path, events in social.sequence():
        model = social.display_model(i)
        data = mj.MjData(model)
        with mj.Renderer(model, H, W) as camera:
            for t, view in social.timeline(i, events):
                data.qpos[:] = path[round(t * HZ)]
                mj.mj_forward(model, data)
                yield robot.draw(camera, data, view).tobytes()

    for group, seed, length, lead, eye, target, fov in CLIPS:
        model = robot.model(7 if group == "dense" else 4)
        with mj.Renderer(model, 500, 1000) as camera:
            row, run = rig.trial(model, camera, group, seed)
        ref = next(r for r in rows if r["group"] == group and int(r["seed"]) == seed)
        diff = [k for k in ref if ref[k] != str(row[k])]
        if diff:
            raise ValueError(f"{group} {seed} differs from the published run in {diff}")
        print(group, seed, row["reason"], flush=True)
        hit = json.loads(row["events"])["tip/orb0"]
        impact = round((hit - robot.STEP) * HZ)
        # Replay the recorded poses. Only the display camera and background change.
        model.geom("workbench").size[:2] = [7, 7]
        data = robot.initialize(model, json.loads(row["xy"]), robot.PARK)
        social.pose(model.cam("high"), eye, target, fov, True)
        with mj.Renderer(model, H, W) as camera:
            for j in range(length):
                data.qpos[:] = run["qpos"][impact + (j - lead) * STRIDE]
                mj.mj_forward(model, data)
                yield robot.draw(camera, data, "high").tobytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", default=Path("rendered.mp4"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose an unused output path")
    with (robot.ROOT / "five_trials.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    rig.check(rows)
    cmd = [
        "ffmpeg",
        "-v",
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
        "-vcodec",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "13",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as pipe:
            for count, image in enumerate(frames(rows), 1):
                pipe.write(image)
    if proc.returncode or count != 1194:
        raise RuntimeError(f"Unexpected render result: {proc.returncode=}, {count=}")
    print(args.output, count, "frames")


if __name__ == "__main__":
    main()
