# Robot Billiards

**593 of 600 layouts solved (98.83%)** on the original MuJoCo benchmark. A Franka Panda gets one calibrated overhead RGB frame and one shot to pocket the red ball while keeping every other ball on the table.

[4,233-byte policy](five.py) · [Readable Python](five_readable.py) · [19.9 s demo](compact/jepa_4233.mp4) · [All 600 trials](five_trials.csv) · [Replay viewer](compact/compare.html)

![A simulated Franka Panda hits the cue ball into a yellow ball, which sends the red off the cushion into a pocket.](compact/last-shot.gif)

*In 35 successful trials the cue ball never touched the red. This is one of four combination banks. To replay it, use `dense 918240612`.*

## What fits in five lines?

The [policy](five.py) is **code-golfed into five physical lines**. It imports OpenCV, NumPy and Python's `cmath`, locates the balls and chooses the shot direction and speed. It uses no training data or demonstrations. Its input is a 1000 × 500 RGB image. It cannot see the random seed, simulator coordinates or future trajectories.

The file contains 4,233 ASCII bytes, including four LF separators and no final newline. The lines contain 1,111, 217, 743, 1,566 and 592 characters. There are 37 semicolons and 45 Python statements when counting nested statements. [The 303-line formatted version](five_readable.py) has the same Python syntax tree. The evaluator imports the five-line file.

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
| `python render_demo.py` | Render the seven-shot film to `rendered.mp4` using FFmpeg with libx264 and Arial or DejaVu fonts |

To inspect individual trajectories, open [compact/compare.html](compact/compare.html) locally after cloning. It includes the video, offline playback, CSV export and all three policy files. The controls are in Chinese. The left table shows the released policy. The right table shows the smaller 3,886-byte variant. The 2D playback interpolates recorded ball positions. The film shows rendered MuJoCo states at 1.5× speed.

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

1. [Locate the balls](five_readable.py#L73) from connected components and color-weighted centroids in the calibrated image.
2. [Work backward from the pockets](five_readable.py#L21) to find impact points and feasible velocities. Score direct shots, [banks and kicks](five_readable.py#L148), and combinations through a yellow ball.
3. [Estimate post-contact risk](five_readable.py#L85), including scratches and incidental collisions. [Select a velocity](five_readable.py#L251) and pass it to the arm controller.

The [4,494-byte reference](compact/five_4494.py) and the released 4,233-byte policy produced identical stroke commands and outcomes on all 600 layouts. The [3,886-byte variant](compact/five_3886.py) achieved 578/600.

### Which shots are scored?

The opening J, E, P and A shots are [a separate choreographed sequence](social.py) with prescribed shot families. They do not contribute to the benchmark. The final three clips use `five.py` and come from successful trials in the original set.

| Video start | Group and seed | Route |
| --- | --- | --- |
| 12.00 s | `full 918240611` | Cue ball hits the cushion first |
| 14.57 s | `full 918240711` | Red ball banks off a cushion |
| 17.43 s | `dense 918240612` | Yellow sends the red off the cushion into a pocket |

## Credits

Inspired by Jiayi Weng's [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/) and [small-policy challenge](https://x.com/Trinkle23897/status/2137792253796175998). The Franka Panda model comes from Google DeepMind's MuJoCo Menagerie. Its [source information](panda/SOURCE.md) and [license](panda/LICENSE) are included.
