# Franka Emika Panda model

The model comes from [Google DeepMind’s MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda) at commit `0b8773ab17a2472e819ac366cd9f73d4df352435`.

This directory contains the original `panda.xml`, its 67 referenced visual and collision meshes under `assets/`, and the upstream [Apache 2.0 license](LICENSE). The [upstream documentation](https://github.com/google-deepmind/mujoco_menagerie/blob/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda/README.md) describes how the model was derived from the Franka URDF.

The unmodified MJCF was loaded and stepped with MuJoCo 4.2.0. The midpoint between the inner fingertip pads is approximately `(0, 0, 0.1029)` metres in the `hand` body frame. The fingers open along the local positive and negative Y axes.
