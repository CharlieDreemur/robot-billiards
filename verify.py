"""Verify the published policy and benchmark files with just the Python standard library."""

import ast
import csv
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tokenize import NEWLINE, tokenize

ROOT = Path(__file__).resolve().parent
DIGEST = "cae2a4e697188682119134cbb182c7814fab2144e97d17940ed45f6f1b4d4764"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    src = (ROOT / "five.py").read_bytes()
    other = (ROOT / "five_readable.py").read_bytes()
    tree = ast.parse(src)
    lengths = list(map(len, src.splitlines()))
    tokens = list(tokenize(BytesIO(src).readline))
    logical = sum(t.type == NEWLINE for t in tokens)
    semis = sum(t.string == ";" for t in tokens)
    statements = sum(isinstance(n, ast.stmt) for n in ast.walk(tree))
    print(f"{len(src):,} bytes, {len(lengths)} physical lines, {logical} logical lines")
    print(f"Line lengths {lengths}, {semis} semicolons, {statements} AST statements")
    print("SHA-256", sha256(src).hexdigest())
    check(sha256(src).hexdigest() == DIGEST, "Policy differs from the benchmark file")
    check(
        ast.dump(tree) == ast.dump(ast.parse(other)),
        "Readable version has a different AST",
    )
    print(
        f"Matching syntax trees. Readable version has {len(other.splitlines())} lines."
    )

    with (ROOT / "five_trials.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {
        (group, seed)
        for group in ("center", "full", "dense")
        for seed in range(918240600, 918240800)
    }
    layouts, wins = set(), Counter()
    combinations = 0
    for row in rows:
        key = row["group"], int(row["seed"])
        check(key in keys, f"Unexpected or duplicate layout ID {key}")
        keys.remove(key)
        check(row["policy"] == DIGEST, f"Different policy hash at {key}")
        layouts.add(tuple(sorted(map(tuple, json.loads(row["xy"])))))
        events = json.loads(row["events"])
        ok = (
            "tip/orb0" in events
            and float(row["before"]) < 1e-4
            and not int(row["bad"])
            and json.loads(row["sunk"]) == [1]
        )
        check(int(row["ok"]) == ok, f"Score mismatch at {key}")
        if ok:
            wins[row["group"]] += 1
            combinations += not any(
                set(pair.split("/")) == {"orb0", "orb1"} for pair in events
            )
    check(not keys and len(layouts) == 600, "Missing or repeated physical layout")
    check(wins == {"center": 198, "full": 198, "dense": 197}, "Unexpected scores")
    check(combinations == 35, "Unexpected contact count")
    print(
        f"{sum(wins.values())}/{len(rows)} successful ({sum(wins.values()) / len(rows):.2%})"
    )
    print(f"{combinations} successes without cue-ball contact with the red")
    print("Checked saved records only. Run five_eval.py to simulate shots.")


if __name__ == "__main__":
    main()
