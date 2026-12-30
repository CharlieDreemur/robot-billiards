# Robot billiards

[Five-line policy](../solution.py) · [20-second demo with sound](jepa_20s.mp4)

From the repository root, use Python 3.13 and an OpenGL context for MuJoCo.

```sh
python -m pip install -r env/requirements.txt
python env/run.py --group dense --seed 918240612
```

The Panda arm takes one shot. The policy reads a single 1000 × 500 overhead RGB image and returns ball centers and a desired cue-ball velocity. The environment converts that velocity into a joint trajectory and simulates contact between the cue, balls and table. A clean shot pockets only the red ball.

## Original results

**593 of 600 shots succeeded (98.83%).** The policy is 4,494 bytes with LF endings, packed into five physical lines of Python. The simulator and robot controller are separate.

Each group uses seeds `918240600` through `918240799`. Choose `center` for a central cue ball with two blockers, `full` for a cue ball anywhere on the table with two blockers, or `dense` for a central cue ball with five blockers.

The scripted J, E, P and A opening shots in the video are excluded from the score.

[Original shot records](https://github.com/CharlieDreemur/robot-billiards/blob/80e161f1d43ba98a819a179b86bdaf2e2de72d35/five_trials.csv) · [Panda model source](panda/SOURCE.md) · [Model license](panda/LICENSE)
