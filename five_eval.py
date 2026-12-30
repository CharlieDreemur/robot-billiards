"""Run one unchanged Panda/MuJoCo stroke per layout with the five-line RGB policy."""
import argparse
import cmath
import csv
import hashlib
import json
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco

import five
import generalize as bench
import reach
import robot
from aim import transfer  # Existing cue inertia calibration. Never calls aim.plan.

FIRST, N = 918240600, 200
GROUPS = ("center", "full", "dense")
SOURCE = Path(five.__file__).read_bytes()
POLICY = hashlib.sha256(SOURCE).hexdigest()
RIG = hashlib.sha256(bench.CODE.encode() + Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stroke(model, rgb, centers, velocity):
    """Convert a single specified velocity into a feasible joint trajectory or fail."""
    if not velocity:
        return None
    obs = [[z.real, z.imag] for z in centers]
    speed, yaw = abs(velocity), -cmath.phase(velocity)
    drive = speed / .775
    fit = reach.find(model, obs, yaw, drive)
    if fit is None:
        return None
    offset, ratio = transfer(model, fit[0], yaw, fit[1][0])
    refined = reach.adjust(model, obs, yaw - offset, speed / ratio, fit)
    if refined is not None:
        yaw, drive, fit = yaw - offset, speed / ratio, refined
    return robot.point(*obs[0]), yaw, drive, "five", rgb, *fit


def trial(model, camera, group, seed):
    balls = bench.layout(group, seed)
    frame = robot.draw(camera, robot.initialize(model, balls, robot.PARK), "top")
    failure = "无法出杆"
    try:
        centers, v = five.play(frame)
    except (ValueError, ArithmeticError, IndexError) as exc:
        # A bad observation or unsolved numerical case is still a trial.
        failure, centers, v = f"策略失败 {type(exc).__name__}", [], 0j
    cmd = stroke(model, frame, centers, v)
    run = robot.execute(model, balls, cmd) if cmd is not None else None
    row = dict(group=group, seed=seed, ok=int(bool(run and run["ok"])),
               reason=bench.verdict(run) if run else failure,
               vx=v.real, vy=v.imag, yaw=cmd[1] if cmd else "", drive=cmd[2] if cmd else "",
               pitch=cmd[-1][0] if cmd else "", roll=cmd[-1][1] if cmd else "",
               before=run["prehit"] if run else "", peak=run["peak"] if run else "",
               bad=int(bool(run and run["unexpected"])),
               events=json.dumps({"/".join(k): t for k, t in run["contacts"].items()} if run else {}),
               drop=json.dumps(run["dropped"] if run else {}), sunk=json.dumps(run["sunk"] if run else []),
               xy=json.dumps(balls), policy=POLICY, rig=RIG)
    return row, run


def batch(args):
    group, start, count = args
    model = robot.model(7 if group == "dense" else 4)
    with mujoco.Renderer(model, 500, 1000) as camera:
        return [trial(model, camera, group, s)[0] for s in range(start, start + count)]


def check(rows, first=FIRST, n=N):
    """Check coverage, source identity and score from events without replaying physics."""
    expected = {(g, s) for g in GROUPS for s in range(first, first + n)}
    for row in rows:
        key = row["group"], int(row["seed"])
        if key not in expected or row["policy"] != POLICY or row["rig"] != RIG:
            raise ValueError(f"Unexpected case, duplicate or changed source: {key}")
        expected.remove(key)
        if json.loads(row["xy"]) != bench.layout(*key):
            raise ValueError(f"Layout mismatch: {key}")
        events = json.loads(row["events"])
        ok = ("tip/orb0" in events and float(row["before"]) < 1e-4
              and not int(row["bad"]) and json.loads(row["sunk"]) == [1])
        if ok != int(row["ok"]) or ok != (row["reason"] == "红球入袋"):
            raise ValueError(f"Score mismatch: {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} cases")
    for group in (*GROUPS, "total"):
        scores = [int(r["ok"]) for r in rows if group == "total" or r["group"] == group]
        print(f"{group:>6}  {sum(scores)}/{len(scores)}  {sum(scores)/len(scores):.2%}")


def benchmark(path, jobs):
    blocks = [(g, s, min(10, FIRST + N - s)) for g in GROUPS for s in range(FIRST, FIRST + N, 10)]
    rows = []
    pool = ProcessPoolExecutor(jobs) if jobs > 1 else nullcontext()
    with path.open("x", encoding="utf-8", newline="") as file, pool as executor:
        dispatch = executor.map if executor else map
        for chunk in dispatch(batch, blocks):
            if not rows:
                writer = csv.DictWriter(file, fieldnames=chunk[0].keys())
                writer.writeheader()
            writer.writerows(chunk)
            file.flush()
            rows.extend(chunk)
            print(f"{len(rows)}/{len(GROUPS)*N}   {sum(r['ok'] for r in rows)} passed", flush=True)
    check(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", type=Path, metavar="NEW_CSV")
    mode.add_argument("--check", type=Path, metavar="CSV")
    mode.add_argument("--case", nargs=2, metavar=("GROUP", "SEED"))
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    print(f"five.py  {len(SOURCE)} B  {len(SOURCE.splitlines())} lines  sha256 {POLICY}")
    if args.benchmark:
        benchmark(args.benchmark, args.jobs)
    elif args.check:
        with args.check.open(encoding="utf-8-sig", newline="") as f:
            check(list(csv.DictReader(f)))
    else:
        group, seed = args.case or ("dense", 827340001)
        row = batch((group, int(seed), 1))[0]
        print(group, seed, row["reason"], row["events"], row["drop"])


if __name__ == "__main__":
    main()
