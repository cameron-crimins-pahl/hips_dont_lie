# Hips Don't Lie

**Teaching a 7.5-tonne *Tyrannosaurus rex* to walk the first known *T. rex* trackway, using deep reinforcement learning in MuJoCo.**

<!-- Add a demo clip here, e.g. docs/walk.gif rendered with make_videos.py:
![T. rex walking the Hell Creek trackway](docs/walk.gif) -->

No one has ever seen a *T. rex* walk. Every reconstruction of its gait, in museums, in film and in the scientific literature, has relied on estimation and intuition. This project takes a different approach: a physics-based model of an adult *T. rex* teaches itself to walk, with no reference motion to copy, along a line of target footprints derived from a real fossil trackway. Posture, speed, head and tail carriage are left to emerge from the physics of the body and the demands of stepping into those footprints.

The trackway is the one reported by Falkingham et al. (2026): four large tridactyl tracks from the Upper Cretaceous Hell Creek Formation of North Dakota, the first trackway likely attributable to an adult *T. rex*.

## How it works

### The body

A rigid-body musculoskeletal model built from Blender meshes of the skeleton, simulated in [MuJoCo](https://mujoco.org).

| | |
|---|---|
| Specimen | Proportions based on the *T. rex* specimen "Samson" (~11.7 m) |
| Mass | 7,500 kg, distributed across segments using the fleshed-body proportions of Hutchinson et al. (2007), Table 3 |
| Joints | 38 hinge joints: spine (3 × 2), neck (3 × 2), skull (2), tail (5 × 2), and per leg: hip (2), knee, ankle and three toes |
| Control | Joint-angle (PD) control: the policy sets a target angle for each joint, and a spring-damper "muscle" drives the joint toward it |
| Strength | Each joint's maximum torque is at least twice the torque needed to hold its segments against gravity (legs: the whole body in single support, foot on the trackway midline) |
| Physics | 200 Hz (`implicitfast` integrator); the policy acts at 20 Hz |

The mesh geometry is used only for collisions and rendering. Each segment's mass, centre of mass and inertia represent the whole living animal (bone, muscle, and viscera), even though soft tissue isn't drawn.

### The trackway

The four fossil tracks (~7 m, stride ~4 m) were extended to **18 alternating left/right target footprints**, about 39 m along the path, using the footprint shapes and gauge of the fossil trackway. Four targets correspond to the fossil tracks; the other fourteen continue the trackway along a curving path, so the animal has to turn as well as walk straight.

Progress, speed, facing and sideways drift are all measured along the trackway's centreline (the line midway between the left and right prints), not along a fixed world axis, so the same rules apply on the straight start and around the bends.

### Learning

The policy is trained with **Soft Actor-Critic** (SAC; Haarnoja et al. 2018) via [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), using state-dependent exploration (gSDE; Raffin et al. 2022) for smooth motor exploration.

- **Observations (133 values):** joint angles and velocities, body orientation, height and velocity, the vector from the stepping foot to its target footprint, the vector from the hips to the next footprint, a gait-phase clock, and the previous action. Directions are given relative to the trackway's direction at the hips, so every stretch of the path looks the same to the policy.
- **Actions (39):** one target angle per joint. 0 is the reference standing pose and ±1 is the joint's limit.
- **Reward:**
  - Stepping on the correct footprint, in order, with the correct foot.
  - Progress along the trackway and sustained walking speed.
  - Head and trunk facing along the trackway, with trunk alignment weighted by speed.
  - Posture safeguards: skull above the neck and ahead of the trunk, trunk above the hips, and body kept on the trackway's centreline.
  - A penalty for the tail touching the ground.
  - Penalties for jerky commands and excess effort.
- **Episode ends if:**
  - The skull, forelimbs or pelvis touch the ground.
  - The hips drop below 1 m.
  - After the first 3.5 s, the tail touches the ground or the animal stalls.
  - 50 s elapse.
- **Reference state initialization:** once the animal has reached later footprints, half of all episodes restart from a saved mid-trackway state, so later parts of the course get practised.
- **Training:** 8 parallel environments, 55 million steps.

## Repository layout

| Path | Purpose |
|---|---|
| `trex_env.py` | The simulation environment: observations, actions, reward, termination |
| `test_trex_SAC.py` | Training (`train_trex`), checkpointing, logging, training videos, video rendering |
| `make_videos.py` | Command-line tool to render videos of a trained policy from any camera |
| `viz_extras.py` | Video overlays: ground-reaction forces, centre-of-mass trail, gait diagrams, Froude number, minimap |
| `config.py` | Paths, and which body model to use |
| `trexml_GOLD22_7500kg_pd.xml` | **Current model:** 7.5 t body with joint-angle control |
| `trexml_GOLD22_7500kg.xml` | 7.5 t body with torque control (intermediate step, used to build the model above) |
| `trexml_GOLD22.xml` | Earlier 1.2 t torque-controlled model, kept so older checkpoints can be reproduced |
| `model_building/` | Scripts that generate the 7.5 t models, and their offline test suite |
| `stl/` | Skeleton and footprint meshes |
| `train.sh`, `render.sh`, `test_job.sh` | Example SLURM job scripts for a GPU cluster |

## Getting started

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cameron-crimins-pahl/hips_dont_lie.git
cd hips_dont_lie
uv sync          # installs the tested versions of MuJoCo, PyTorch and Stable-Baselines3
```

### Train

```bash
uv run python test_trex_SAC.py
```

This starts a fresh run. Environment variables (set at submit time on the cluster, e.g. `sbatch --export=ALL,TREX_RESUME=... train.sh`) change it:

| Variable | Effect |
|---|---|
| `TREX_XML` | Body and trackway, e.g. `trexml_GOLD22_7500kg_pd_straight.xml`; runs are tagged `-straight` |
| `TREX_RESUME` | Continue from a checkpoint, e.g. `best_models/sac-<job>-<commit>-50M`; the replay buffer saved beside it is loaded too |
| `TREX_GAZE=1` | Head aiming, measured along the snout line (head-neck joint to snout tip): 85 × cosine of the left-right angle between the snout and a target footprint ahead, minus 2 per degree the snout is tipped more than 2.5° away from the target head angle (`TREX_HEAD_PITCH`, default −12.5: the 10–15° snout-down alert posture of Witmer & Ridgely 2009, Fig. 11), plus a flat lock-on bonus while aimed within 10° and within 5° of that angle. The −40 for the skull more than 5 cm off the midline is dropped. The policy is told where the print is. TensorBoard shows `custom/gaze_on_target`, `custom/gaze_miss_deg` (left-right error) and `custom/nose_pitch_deg` (snout angle, + = up). Runs are tagged e.g. `-snout8h3b40d12.5` |
| `TREX_GAZE_BONUS`, `TREX_HEAD_PITCH` | Size of the lock-on bonus (default 40); target snout angle in degrees, negative = down (default −12.5) |
| `TREX_GAZE_STEPS`, `TREX_GAZE_HOLD` | How many footsteps ahead the target print is (default 8) and for how many footfalls each target is kept (default 3): prints 8, 11, 14, 17, then the last |
| `TREX_LEAD=1` | Head leading the path (a separate head mode from `TREX_GAZE`): the skull must stay within 5 cm of the straight line from the hips to the trackway's midline `TREX_LEAD_DIST` m ahead (default 7), or lose `TREX_LEAD_PENALTY` per step (default 40), replacing the −40 for the skull off the midline; on bends the line cuts inside the curve, so the head moves into each bend ahead of the body. The snout is rewarded for pointing along the line (85 × cosine) and held at `TREX_HEAD_PITCH` (10–15° snout-down). TensorBoard shows `custom/head_on_line`, `custom/head_off_line_cm`, `custom/head_line_miss_deg` and `custom/nose_pitch_deg`. Runs are tagged e.g. `-lead7p40d12.5` |
| `TREX_LEAD_MIDLINE=1` | With `TREX_LEAD=1`: hold the head to the trackway midline itself instead of the sighting line. The skull must stay within 5 cm of the midline where it is (or lose `TREX_LEAD_PENALTY`), and the snout is rewarded for pointing along the midline there, at `TREX_HEAD_PITCH`. Runs are tagged e.g. `-lead7p40d12.5mid` |
| `TREX_LEG_CONTACT_PENALTY` | Subtracted on every step the left and right legs touch each other (default 0 = off), so the swing foot learns to clear the stance foot instead of catching it and tripping. TensorBoard shows `custom/legs_touching`. Runs are tagged e.g. `-lc25` |
| `TREX_WARMSTART` | Start a new run from a trained policy's weights, e.g. to add the gaze inputs to a policy that already walks |

During training:
- The best models (longest evaluation episodes) are saved to `best_models/` as `sac-<job id>-<git commit>-<N>M.zip`.
- Periodic checkpoints go to `saved_models/`.
- TensorBoard logs are written to `scratch/tensorboard_logs/`.
- A real-time, 60 fps video of a single episode is recorded every 50,000 steps.

On a SLURM cluster with GPUs, adapt the partition and GPU lines in `train.sh`, then:

```bash
sbatch train.sh
```

Headless Linux nodes need `MUJOCO_GL=egl` (already set in the job scripts). On a login node without a GPU, request an interactive GPU session first (`srun --gres=gpu:1 --pty bash`).

### Watch training

```bash
uv run tensorboard --logdir scratch/tensorboard_logs
```

When training runs on a remote cluster, run TensorBoard on the cluster and forward the port over SSH (`ssh -L 6006:localhost:6006 <user>@<login-node>`). Then open `localhost:6006`. This avoids copying logs back and forth.

### Render videos

```bash
uv run python make_videos.py --model best_models/<model>.zip --cameras fixed_track,foot,diagonal
```

On the cluster, render on a GPU node, not the login node (without a GPU the floor renders glitchily). `render.sh` passes its arguments to `make_videos.py`, and picks the straight-trackway XML for models whose names contain `-straight-`:

```bash
sbatch render.sh --model best_models/<model>.zip --cameras top_down --clean
```

Videos are 1920×1080 at 60 fps in true real time by default, saved to `scratch/test_videos/`. Useful options:

| Option | Effect |
|---|---|
| `--cameras` | `diagonal`, `diag_front`, `front`, `top`, `fixed_track`, `track`, `follow_close`, `foot` (close-up of footprint 3); `follow_hips` and `follow_head` travel beside the animal; `top_down` is a fixed, map-like view of the whole trackway. Default: `fixed_track,follow_hips,front,top_down` |
| `--clean` | No overlays, markers or text at all; files end in `_clean` |
| `--features` | Overlays: `hud`, `grf`, `trail`, `trackway`, `froude`, `chronogram`, `hipcompass`, `minimap`, or `all` / `none` / `gait`. `all` (the default) leaves out the minimap; add it with `all,minimap` |
| `--speed 0.3` | Slow motion (slowest allowed at 60 fps) |
| `--max-steps 300` | Length in policy steps (20 steps = 1 s) |

The on-screen `SIM TIME` and `PLAYBACK` readouts show simulated time and the playback speed.

### Use a different body

`config.py` picks the model. Override it for a single command with `TREX_XML`, for example to render a checkpoint trained on the earlier model:

```bash
TREX_XML=trexml_GOLD22.xml uv run python make_videos.py --model <old-checkpoint>.zip --cameras fixed_track
```

A checkpoint only runs on the body it was trained on.

## Rebuilding the model

The 7.5 t models are generated from `trexml_GOLD22.xml`, not edited by hand:

```bash
uv run python model_building/build_heavy_body.py   # rescale mass (TARGET in the script) and motor strength
uv run python model_building/build_pd_body.py      # joint-angle control, strength floor, gains
uv run python model_building/test_pd_body.py       # offline checks: joint step response, standing, smoothness
```

To use a different total mass, such as a published estimate for a particular specimen, change `TARGET` in `model_building/build_heavy_body.py` and rerun all three scripts.

## Modelling assumptions and limitations

This is a simplified model, and its results should be read with these assumptions in mind:

- **Skeleton:** simplified to the main locomotor segments. Vertebrae within a segment, forelimb joints and gastralia are not individually articulated.
- **Mass proportions:** taken from the Hutchinson et al. (2007) body model of specimen MOR 555, scaled to 7.5 t, because segment data for Samson aren't available.
- **Rotational inertia:** derived from the bone meshes, so it likely underestimates that of a fleshed animal.
- **Muscle strength:** set by a rule (at least twice static load), not by muscle reconstructions. Joint ranges of motion are the author's estimates.
- **Environment:** flat, rigid ground, and a single path to follow. Real animals walked on varied substrates and did far more than follow one path.
- **Trackway:** only four of the eighteen target footprints come directly from fossil tracks. The curve the other fourteen follow is hand-drawn, not taken from fossil evidence.

## References

- Falkingham PL, Hups KM, Tamez-Galvan EM, Bercovici AD, Lyson TR. 2026. A large tridactyl trackway from the Upper Cretaceous Hell Creek Formation of North Dakota, likely attributable to an adult *Tyrannosaurus rex*. *Journal of Vertebrate Paleontology*. doi:10.1080/02724634.2026.2706201
- Hutchinson JR, Ng-Thow-Hing V, Anderson FC. 2007. A 3D interactive method for estimating body segmental parameters in animals: application to the turning and running performance of *Tyrannosaurus rex*. *Journal of Theoretical Biology* 246: 660–680. doi:10.1016/j.jtbi.2007.01.023
- Haarnoja T, Zhou A, Abbeel P, Levine S. 2018. Soft Actor-Critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor. *ICML*.
- Raffin A, Kober J, Stulp F. 2022. Smooth exploration for robotic reinforcement learning. *Proceedings of the 5th Conference on Robot Learning*, PMLR 164.
- Raffin A, Hill A, Gleave A, Kanervisto A, Ernestus M, Dormann N. 2021. Stable-Baselines3: reliable reinforcement learning implementations. *Journal of Machine Learning Research* 22(268): 1–8.
- Todorov E, Erez T, Tassa Y. 2012. MuJoCo: a physics engine for model-based control. *IEEE/RSJ IROS*.

## Citation

A manuscript describing this work is in preparation. Until then, please cite the repository:

```bibtex
@misc{pahl_hips_dont_lie,
  author = {Pahl, Cameron},
  title  = {Hips Don't Lie: Reinforcement learning allows T. rex to walk again},
  year   = {2026},
  url    = {https://github.com/cameron-crimins-pahl/hips_dont_lie}
}
```

## Author

Cameron Pahl
