"""Play one shot with the five-line policy and a simulated Panda arm."""

import argparse
import cmath
from math import cos, sin
from pathlib import Path
from random import Random
import sys

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import reach
import robot
from solution import play

GROUPS = ("center", "full", "dense")


def layout(key, seed):
    if key not in GROUPS or not 0 <= seed <= 2147483647:
        raise ValueError("Invalid group or seed")
    generator = Random(seed)
    balls = []
    for i in range(7 if key == "dense" else 4):
        while True:
            if i == 0 and key != "full":
                p = [generator.uniform(620, 1350), generator.uniform(240, 720)]
            else:
                p = [generator.uniform(85, 1915), generator.uniform(85, 915)]
            if all(np.hypot(p[0] - x, p[1] - y) >= 90 for x, y in balls):
                balls.append(p)
                break
    return balls


def transfer(m, motion, yaw, pitch):
    # Approximate lateral deflection from the inverse operational-space
    # inertia J M^-1 J^T at impact. No simulated shot is taken by the planner.
    ref, hit, _ = motion
    d = robot.initialize(m, [], ref(hit))
    j = np.zeros((3, m.nv))
    cue = d.body("cue")
    face = cue.xpos + robot.LENGTH * cue.xmat.reshape(3, 3)[:, 0]
    mj.mj_jac(m, d, j, None, face, cue.id)
    c, s = cos(yaw), sin(yaw)
    j = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ j
    h = np.empty_like(j)
    mj.mj_solveM(m, d, h, j)
    xy, _, yz = h @ j[1]
    # Coupling varies by face / rim contact. For rolling range, project
    # linear velocity and forward spin onto the equivalent zero-spin shot.
    if ref.cue[5]:
        slope = getattr(ref, "slope", 0.0)
        ratio = 0.806 if not slope else 0.78 + 0.9 * slope * (1.52 - pitch)
        return (-6.6 * xy + 3.2 * yz) * 0.001, ratio
    if pitch > 0.4:
        return (-8.8 * xy - 0.3 * yz) * 0.001, 0.754
    if pitch > 0.3:
        return (-3.4 * xy + 2.5 * yz) * 0.001, 0.795
    if pitch > 0.1:
        return (-5.7 * xy + 2 * yz) * 0.001, 0.781
    return (-13 * xy + yz) * 0.001, 0.755


def stroke(model, centers, velocity):
    """Convert a single specified velocity into a feasible joint trajectory or fail."""
    if not velocity:
        return None
    obs = [[z.real, z.imag] for z in centers]
    speed, yaw = abs(velocity), -cmath.phase(velocity)
    drive = speed / 0.775
    fit = reach.find(model, obs, yaw, drive)
    if fit is None:
        return None
    offset, ratio = transfer(model, fit[0], yaw, fit[1][0])
    refined = reach.adjust(model, obs, yaw - offset, speed / ratio, fit)
    return fit[0] if refined is None else refined[0]


def shoot(group="dense", seed=918240612):
    balls = layout(group, seed)
    model = robot.model(len(balls))
    data = robot.initialize(model, balls, robot.PARK)
    with mj.Renderer(model, 500, 1000) as camera:
        frame = robot.draw(camera, data, "top")
    centers, velocity = play(frame)
    motion = stroke(model, centers, velocity)
    if motion is None:
        raise RuntimeError("The robot could not reach this shot.")
    return model, velocity, robot.execute(model, balls, motion)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="dense")
    parser.add_argument("--seed", type=int, default=918240612)
    args = parser.parse_args()
    _, _, shot = shoot(args.group, args.seed)
    print("Red potted" if shot["ok"] else "Miss")
