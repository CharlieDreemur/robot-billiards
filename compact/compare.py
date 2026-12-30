"""Check the published runs or replay any policy with the same robot and physics."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import five_eval as rig

FILES = {
    4494: (ROOT / "five.py", ROOT / "five_trials.csv"),
    4233: (HERE / "five_4233.py", HERE / "five_4233_trials.csv"),
    3886: (HERE / "five_3886.py", HERE / "five_3886_trials.csv"),
}


def select(size):
    src = FILES[size][0]
    data = src.read_bytes()
    if len(data) != size or len(data.splitlines()) != 5 or not data.isascii() or b"\r" in data:
        raise ValueError(f"Wrong size or line endings in {src}")
    spec = importlib.util.spec_from_file_location("policy_" + str(size), src)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    rig.five = policy
    rig.SOURCE = data
    rig.POLICY = hashlib.sha256(data).hexdigest()
    return rig.POLICY


def read(size):
    select(size)
    with FILES[size][1].open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    print(f"\n{size} bytes   {rig.FIRST}..{rig.FIRST + rig.N - 1}   {rig.POLICY}")
    rig.check(rows)
    for row in rows:
        if sorted(map(int, json.loads(row["drop"]))) != sorted(json.loads(row["sunk"])):
            raise ValueError(f"Drop and sink counts disagree at {row['seed']}")
    return {(r["group"], int(r["seed"])): r for r in rows}


def shot_type(row):
    """Classify the recorded route to the pocket, ignoring cue motion after impact."""
    if not int(row["ok"]):
        return "miss"
    events = json.loads(row["events"])
    drop = json.loads(row["drop"])["1"]
    hits = sorted((t, key.split("/")) for key, t in events.items() if t < drop)
    cue, pair = next((t, p) for t, p in hits if "orb0" in p and "tip" not in p
                     and all(x.startswith("orb") for x in p))
    red, contact = next((t, p) for t, p in hits if "orb1" in p)
    kick = any(t < cue and "orb0" in p and p[0].startswith("rail_") for t, p in hits)
    bank = any(t > red and "orb1" in p and p[0].startswith("rail_") for t, p in hits)
    combo = "orb0" not in contact
    if combo:
        via = next(x for x in contact if x != "orb1")
        if not (via in pair and cue < red and via.startswith("orb")):
            raise ValueError(f"Unverified combination at {row['seed']}")
    direct_contact = any(set(k.split("/")) == {"orb0", "orb1"} for k in events)
    if direct_contact == combo:
        raise ValueError(f"Check cue-to-red contact at {row['seed']}")
    return "+".join(label for label, hit in (("kick", kick), ("combo", combo), ("bank", bank))
                    if hit) or "direct"


def compare():
    runs = {n: read(n) for n in FILES}
    if len({r["xy"] for r in runs[4494].values()}) != len(runs[4494]):
        raise ValueError("Repeated starting layout")
    routes = Counter(map(shot_type, runs[4494].values()))
    print("4494 B shot types", dict(routes))
    print("Wins without cue-to-red contact", sum(v for k, v in routes.items() if "combo" in k))
    diffs = Counter()
    for key, old in runs[4494].items():
        new, small = runs[4233][key], runs[3886][key]
        if any(old[k] != new[k] for k in old if k != "policy"):
            raise ValueError(f"4233 differs from original at {key}")
        if old["xy"] != small["xy"] or old["rig"] != small["rig"]:
            raise ValueError(f"Unpaired case at {key}")
        diffs["commands"] += int((old["vx"], old["vy"]) != (small["vx"], small["vy"]))
        diffs["lost"] += int(old["ok"] > small["ok"])
        diffs["gained"] += int(old["ok"] < small["ok"])
    print("\n4494 and 4233 have identical trial records apart from the source hash.")
    print("4494 -> 3886", dict(diffs))
    for n, rows in runs.items():
        wins = sum(int(r["ok"]) for r in rows.values())
        print(f"{n} bytes   {wins}/{len(rows)}   {wins / len(rows):.2%}")


def rerun(args):
    jobs = [(g, s, 10) for g in rig.GROUPS for s in range(args.first, args.first + 200, 10)]
    rows = []
    with args.benchmark.open("x", encoding="utf8", newline="") as file, ProcessPoolExecutor(
            args.jobs, initializer=select, initargs=(args.size,)) as pool:
        for part in pool.map(rig.batch, jobs):
            if not rows:
                writer = csv.DictWriter(file, fieldnames=part[0].keys())
                writer.writeheader()
            writer.writerows(part)
            file.flush()
            rows.extend(part)
            print(f"{len(rows)}/600", flush=True)
    rig.check(rows, args.first)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--size", type=int, choices=FILES, default=4494)
    cli.add_argument("--first", type=int, default=rig.FIRST)
    cli.add_argument("--jobs", type=int, default=2)
    task = cli.add_mutually_exclusive_group()
    task.add_argument("--case", nargs=2, metavar=("GROUP", "SEED"))
    task.add_argument("--benchmark", type=Path, metavar="NEW_CSV")
    args = cli.parse_args()
    if args.case:
        group, seed = args.case[0], int(args.case[1])
        if group not in rig.GROUPS:
            cli.error("group must be center, full or dense")
        select(args.size)
        row = rig.batch((group, seed, 1))[0]
        if rig.FIRST <= seed < rig.FIRST + rig.N:
            ref = read(args.size)[group, seed]
            mismatches = [k for k in ref if str(row[k]) != ref[k]]
            if mismatches:
                raise ValueError(f"Replay differs in {mismatches}")
            print("Replay matches all logged fields.")
        print(row["group"], seed, row["reason"], row["events"], row["drop"])
    elif args.benchmark:
        select(args.size)
        rerun(args)
    else:
        compare()


if __name__ == "__main__":
    main()
