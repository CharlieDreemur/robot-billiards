# Robot Billiards

**593 of 600 layouts solved (98.83%)** on the original MuJoCo benchmark. A Franka Panda gets one calibrated overhead RGB frame and one shot to pocket the red ball while keeping every other ball on the table.

[▶ Watch the 20-second demo with sound](https://github.com/CharlieDreemur/robot-billiards/raw/refs/heads/main/jepa_20s.mp4) · [4,494-byte policy](five.py) · [Readable Python](five_readable.py) · [All 600 trials](five_trials.csv) · [Replay viewer](compact/compare.html)

The [video](jepa_20s.mp4) opens with four choreographed JEPA shots, followed by six scored layouts shown in three synchronized pairs. The title card and all six benchmark shots use the [4,494-byte release](five.py). The [4,233-byte comparison version](compact/five_4233.py) reproduced the same stroke commands and outcomes across all 600 layouts.

**35 successful shots without touching the red.** In four of them the cue ball hit a yellow ball, the yellow hit the red, and the red banked off a cushion into a pocket. Watch the right table at 15.65 s or replay `dense 918240612`.

## What fits in five lines?

The [policy](five.py) is **code-golfed into five physical lines**. It imports OpenCV, NumPy and Python's `cmath`, locates the balls and chooses the shot direction and speed. It uses no training data or demonstrations. Its input is a 1000 × 500 RGB image. It cannot see the random seed, simulator coordinates or future trajectories.

The file contains 4,494 ASCII bytes, including five LF characters (one at the end of each line). The lines contain 1,135, 220, 819, 1,659 and 656 characters. There are 42 semicolons and 50 Python statements when counting nested statements. [The 288-line formatted version](five_readable.py) has the same Python syntax tree. The evaluator imports the five-line file.

Run this check with Python alone, without installing MuJoCo. It compares the syntax trees and checks the saved scores, layout counts and cue-to-red contacts.

```sh
python verify.py
```

The five-line count covers the policy only. [The adapter](five_eval.py) converts its requested cue-ball velocity to a reachable stroke with [inverse kinematics](reach.py) and [cue calibration](aim.py). [The robot](robot.py), [table](billiards_table.py), physics engine, dependencies and evaluator are separate. The cue is rigidly attached to the gripper. The simulation models the actual impact between the tip and the ball.

## Reproduce a shot

Tested on Windows with Python 3.13.9 and MuJoCo 4.2.0. A working OpenGL context is required to render the overhead camera. In a Python 3.13 environment, run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest test_five
python compact/compare.py --case dense 918240612
```

The replay compares all saved fields for this shot, including the contact sequence and pocket times. Different rendering drivers or floating-point behavior can affect close shots.

| Command | What it does |
| --- | --- |
| `python five_eval.py --check five_trials.csv` | Verify recorded layouts, policy and rig fingerprints, and scoring without resimulation |
| `python compact/compare.py` | Compare the three policy sizes and count successful shot types |
| `python five_eval.py --benchmark rerun.csv --jobs 2` | Simulate all 600 layouts again and write a new CSV |
| `python render_demo.py` | Render a separate silent, single-table demonstration using FFmpeg with libx264 and Arial or DejaVu fonts |

To inspect individual trajectories, open [compact/compare.html](compact/compare.html) locally after cloning. The video button plays `jepa_20s.mp4` from the repository root. The viewer also includes offline trajectory playback, CSV export and all three policy files. The controls are in Chinese. The left table shows the released policy. The right table shows the smaller 3,886-byte variant. The 2D playback interpolates recorded ball positions.

## The benchmark

The original test set uses 200 seeds (918240600–918240799) in each of three configurations. The resulting 600 complete layouts are distinct. Configurations share seeds and can share individual ball positions. They test a single objective with randomized placements. The score describes this fixed set, with camera, table and physical parameters held constant. Real robots, camera shifts and friction changes have not been tested.

| Setup | Cue ball | Yellow balls | Successes |
| --- | --- | ---: | ---: |
| Center | Central region | 2 | 198/200 |
| Full | Across the table | 2 | 198/200 |
| Dense | Central region | 5 | 197/200 |
| **Total** | | | **593/600** |

The cue tip must strike the white ball cleanly. Pre-impact cue-ball motion must stay below the evaluator threshold, the robot and cue must avoid unintended contact, and only the red may drop. Failed detections and infeasible shots count as failures. In four attempts the red stayed on the table, two pocketed a yellow ball and one pocketed the white ball.

The [recorded contacts](five_trials.csv) break down into **534 direct shots, 31 combinations, 16 banks, 8 kicks and 4 combination banks** among the successes. [Per-shot comparison](compact/paired.csv) includes the route label for every layout.

### How the policy works

1. [Locate the balls](five_readable.py#L55) from connected components and color-weighted centroids in the calibrated image.
2. [Work backward from the pockets](five_readable.py#L21) to find impact points and feasible velocities. Score direct shots, [banks and kicks](five_readable.py#L129), and combinations through a yellow ball.
3. [Estimate post-contact risk](five_readable.py#L66), including scratches and incidental collisions. [Select a velocity](five_readable.py#L234) and pass it to the arm controller.

The [3,886-byte variant](compact/five_3886.py) achieved 578/600.

### Shots in the video

The [20-second MP4](jepa_20s.mp4) is 1080p at 60 fps with stereo impact sounds timed to the simulated contacts. The paired shots play at 1.5× and are aligned at cue impact. The [JEPA opener](social.py) uses prescribed shot families and is excluded from the score.

| Start | Left table | Right table |
| --- | --- | --- |
| 10.08 s | Long kick · `full 918240611` | Side-pocket bank · `full 918240604` |
| 12.72 s | Split paths · `full 918240711` | Cross-table bank · `dense 918240696` |
| 15.65 s | Bank · `full 918240612` | Combination bank · `dense 918240612` |

In the last pair the red ball starts in the same spot and ends up in the same pocket. On the left the cue ball hits the red directly. On the right an intervening yellow ball does the work. Run `python compact/compare.py --case GROUP SEED` with either table's group and seed to check it.

## Credits

Inspired by Jiayi Weng's [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/) and [small-policy challenge](https://x.com/Trinkle23897/status/2137792253796175998). The Franka Panda model comes from Google DeepMind's MuJoCo Menagerie. Its [source information](panda/SOURCE.md) and [license](panda/LICENSE) are included.
