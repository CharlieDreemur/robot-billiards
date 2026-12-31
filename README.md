# Robot Billiards in 5 Lines of Python

**98.83% success across 600 randomized layouts.** A Franka Panda in MuJoCo gets one overhead RGB frame and one shot to pocket the red ball while keeping every other ball on the table.

**Live demo** · <https://cuelab-robotics.github.io/> — Drag the balls and click **Take the shot**.

[**Read the 4,494-byte policy**](solution.py) · [**Download the 20-second demo with sound**](https://raw.githubusercontent.com/CharlieDreemur/robot-billiards/main/env/jepa_20s.mp4) · [All 600 shot records](https://github.com/CharlieDreemur/robot-billiards/blob/80e161f1d43ba98a819a179b86bdaf2e2de72d35/five_trials.csv)

[![A simulated Panda arm plays pool. The final pair shows two ways to bank the same red ball into the same pocket.](env/demo.webp)](https://raw.githubusercontent.com/CharlieDreemur/robot-billiards/main/env/jepa_20s.mp4)

**Watch the right table at 15.65 seconds.** The cue ball never touches the red. It hits a yellow ball, which sends the red off the cushion into the same pocket as on the left. The robot pulled off this combination bank four times in 600 attempts.

## How it picks a shot

1. **Find the balls.** `play(rgb)` uses color and geometry to locate ball centers in a single 1000 × 500 image.
2. **Work backward from each pocket.** The policy looks for a direct shot, a bounce off a cushion, or a combination through a yellow ball. It returns the ball centers and the desired cue-ball velocity.
3. **Take one shot.** The [robot controller](env/run.py) converts that velocity into a joint trajectory. MuJoCo simulates the cue strike, collisions and final result.

The five lines are deliberately compressed Python. The 4,494 bytes count [`solution.py`](solution.py) alone with LF line endings. The policy uses no training data, demonstrations or simulator state.

## Results

| Layout | Cue ball starts | Yellow balls | Successes | Rate |
| --- | --- | ---: | ---: | ---: |
| `center` | Near the center | 2 | 198 / 200 | 99.0% |
| `full` | Anywhere on the table | 2 | 198 / 200 | 99.0% |
| `dense` | Near the center | 5 | 197 / 200 | 98.5% |
| **Overall** | | | **593 / 600** | **98.83%** |

Each layout uses seeds `918240600` through `918240799`. Ball positions vary. The camera, table and physics stay fixed. The four scripted JEPA opening shots in the video are excluded from the score.

Of the seven misses, four left the red on the table, two also pocketed a yellow ball and one also pocketed the cue ball.

## Run the final pair

Use Python 3.13 with OpenGL available for MuJoCo. From the repository root, run the left shot first and the right shot second.

```sh
python -m pip install -r env/requirements.txt
python env/run.py --group full --seed 918240612
python env/run.py --group dense --seed 918240612
```

Both simulations print `Red potted`. The commands run the physics and report the outcome in the terminal. The [original video](https://raw.githubusercontent.com/CharlieDreemur/robot-billiards/main/env/jepa_20s.mp4) shows both shots side by side at 1080p and 60 fps with stereo sound.

Inspired by Jiayi Weng’s [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/) and [small-policy challenge](https://x.com/Trinkle23897/status/2137792253796175998). The [Panda model](env/panda/SOURCE.md) comes from Google DeepMind’s MuJoCo Menagerie under the [Apache 2.0 license](env/panda/LICENSE).
