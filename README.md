# Hips Don't Lie

**Teaching a 7.5-tonne *Tyrannosaurus rex* to walk on the first known *T. rex* trackway, using deep reinforcement learning in MuJoCo.**

No one has ever seen a *T. rex* walk. Every reconstruction of its gait, in museums, in film and in the scientific literature, has relied on estimation and intuition. This project takes a different approach: a physics-based model of an adult *T. rex* teaches itself to walk, with no reference motion to copy, along a line of target footprints derived from a real fossil trackway. Posture, speed, head and tail carriage are left to emerge from the physics of the body and the demands of stepping into those footprints.

The trackway is the one reported by Falkingham et al. (2026): four large tridactyl tracks from the Upper Cretaceous Hell Creek Formation of North Dakota, the first trackway likely attributable to an adult *T. rex*.

## How it works

### The body

A rigid-body musculoskeletal model built from Blender meshes of the skeleton, simulated in [MuJoCo](https://mujoco.org).

| | |
|---|---|
| Specimen | Proportions based on the *T. rex* specimen MOR 555 (~11.7 m) |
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
| `policies/` | The trained policies from the paper, with how to run them (`policies/README.md`) |
| `train.sh`, `render.sh`, `test_job.sh` | Example SLURM job scripts for a GPU cluster |

## Getting started

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cameron-crimins-pahl/hips_dont_lie.git
cd hips_dont_lie
uv sync          # installs the tested versions of MuJoCo, PyTorch and Stable-Baselines3
```

### Run the trained policies from the paper

`policies/` holds the paper's straight-trackway policy and a curved-trackway policy. To watch the straight-trackway walk:

```bash
TREX_LEGACY_FRAME=1 TREX_XML=trexml_GOLD22_7500kg_pd_straight.xml \
  uv run python make_videos.py --model policies/sac-185288-fe2ec82-12M.zip --cameras follow_hips --max-steps 352
```

`policies/README.md` covers what each policy reproduces, the curved-trackway command and the reproducibility notes.

### Train

```bash
uv run python test_trex_SAC.py
```

This starts a fresh run. Environment variables (set at submit time on the cluster, e.g. `sbatch --export=ALL,TREX_RESUME=... train.sh`) change it:

| Variable | Effect |
|---|---|
| `TREX_XML` | Body and trackway, e.g. `trexml_GOLD22_7500kg_pd_straight.xml` (runs are tagged `-straight`), or `trexml_GOLD22_7500kg_pd_wideneck.xml`: the curved trackway with the four side-to-side neck/skull joints turning ±0.30 rad instead of ±0.15 (±69° in all instead of ±34°), same stiffness and strength (runs are tagged `-wideneck`; it slowed early learning), or `trexml_GOLD22_7500kg_pd_neck20.xml`: the same at ±0.20 rad (±46° in all; runs are tagged `-neck20`), or `trexml_GOLD22_7500kg_pd_skull25.xml`: only the head-neck joint (`skull_joint1`) widened, to ±0.25 rad, neck joints at ±0.15 (±40° in all; runs are tagged `-skull25`), or `trexml_GOLD22_sue_pd_straight.xml` / `trexml_GOLD22_sue_pd.xml`: the body with Sue's (FMNH PR 2081) proportions, straight or curved trackway (runs are tagged `-sue-straight` / `-sue`; built by `model_building/build_sue_body.py`: torso lengthened to Sue's 2.77 m shoulder-to-hip distance, Sue's segment masses, 9.5 t, strength by `build_pd_body.py`'s rule; legs, joints and trackway as the 7.5 t body) |
| `TREX_RESUME` | Continue from a checkpoint, e.g. `best_models/sac-<job>-<commit>-50M`; the replay buffer saved beside it is loaded too |
| `TREX_GAZE=1` | Head aiming: the head term that rewards the nose for facing along the path (85 × cosine of the angle to a level line) uses the level line toward a target footprint ahead instead, so the nose is rewarded for turning left-right onto the print while staying level; tipping the nose up costs 50 × sin(angle), ten times the usual; a flat lock-on bonus is added while the nose is within 10° of the print left-right and within 10° of level; the −40 for the skull more than 5 cm off the midline is dropped, and the −100 head-below-neck check is measured at the joint the head nods at (a level nose puts the skull's centre below the neck). The policy is told where the print is. TensorBoard shows `custom/gaze_on_target`, `custom/gaze_miss_deg` (left-right error) and `custom/nose_pitch_deg` (+ = up). Runs are tagged e.g. `-face8h3b40` |
| `TREX_GAZE_BONUS` | Size of the lock-on bonus (default 40) |
| `TREX_GAZE_STEPS`, `TREX_GAZE_HOLD` | How many footsteps ahead the target print is (default 8) and for how many footfalls each target is kept (default 3): prints 8, 11, 14, 17, then the last |
| `TREX_HEAD=1` | Steady head pointed where the animal is going (not with `TREX_GAZE`). The target is the trackway midline 4 m further along the path than the skull. Aiming the nose left-right at it earns up to +40 per step (falling off over about 10°), and the head's turning rate (left-right relative to the target, nose up-down, and roll) costs 8 × its square in rad²/s². The 85 × cosine nose term points at the target too, and the policy is told where the target is. The rest of the reward is unchanged, including the −40 for the skull more than 5 cm off the midline. These head terms phase in from 8M to 16M training steps, so the policy first learns to walk on the usual reward; `TREX_HEAD_RAMP=16-24` (millions of steps) moves that window, and adds e.g. `r16-24` to the tag. TensorBoard shows `custom/head_miss_deg` (left-right error), `custom/head_wobble_dps` (RMS head turning rate), `custom/nose_pitch_deg` (+ = up) and `custom/head_ramp` (phase-in weight). Runs are tagged e.g. `-head4a40s8` |
| `TREX_HEAD_PRINT=4` | With `TREX_HEAD=1`, lock the head onto a footprint instead of the midline: the print 4 ahead of the one the foot last landed on (foot on print 1 → print 5), held until the next footfall, then moved on one print. The aim is limited to what the neck can reach (85% of its yaw range either side of the trunk), so in tight bends the head is rewarded for turning as far toward the print as it can. The jump to the next print at each footfall isn't charged as head wobble. Runs are tagged e.g. `-headp4a80s8` |
| `TREX_HEAD_AHEAD`, `TREX_HEAD_AIM`, `TREX_HEAD_STEADY` | How far ahead of the skull the target is, in m (default 4), the aim bonus (default 40), and the steadiness weight (default 8) |
| `TREX_LEGACY_FRAME=1` | For running or rendering checkpoints trained before commit d872b99 (e.g. `sac-185288-fe2ec82-12M`, with `TREX_XML=trexml_GOLD22_7500kg_pd_straight.xml`): they start from the model file's standing pose and see world-axis inputs, as they did in training. `render.sh` sets both for `-fe2ec82-` models. Not for training |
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

On the cluster, render on a GPU node, not the login node (without a GPU the floor renders glitchily). `render.sh` passes its arguments to `make_videos.py`, and picks the straight-trackway XML for models whose names contain `-straight-` and the wider-neck XMLs for `-wideneck-`, `-neck20-` and `-skull25-`:

```bash
sbatch render.sh --model best_models/<model>.zip --cameras top_down --clean
```

Videos are 1920×1080 at 60 fps in true real time by default, saved to `scratch/test_videos/`. Useful options:

| Option | Effect |
|---|---|
| `--cameras` | `diagonal`, `diag_front`, `front`, `top`, `fixed_track`, `track`, `follow_close`, `foot` (close-up of footprint 3); `follow_hips` and `follow_head` travel beside the animal; `follow_front` travels ahead of it, looking back at its face; `tippett` travels with it in a close three-quarter front view from its left on a black background, framed like Tippett Studio's go-motion *T. rex* walk test for *Jurassic Park* (use with `--clean`); `top_down` is a fixed, map-like view of the whole trackway. Default: `fixed_track,follow_hips,front,top_down` |
| `--clean` | No overlays, markers or text at all; files end in `_clean` |
| `--fleshed` | Draw the trunk as a solid body (each rib cage's convex hull) instead of bare ribs; drawing only, the walk is unchanged; files get `_fleshed` |
| `--ribs [smooth\|blocky]` | Draw a fuller rib cage: three ribs a side per trunk segment (one under each neural spine) instead of one, tapering toward the hips; `--ribs` alone gives round ribs (files get `_ribs`), `--ribs blocky` ribs built of 4 cm blocks (files get `_blockyribs`); drawing only, the walk is unchanged |
| `--spines` | Draw a neural arch and spine on every vertebra, chevrons under the front two-thirds of the tail, and a pair of short cervical ribs under each neck vertebra, as flat-faced blocks: spines are plates, low on the neck, tall with a wider top on the trunk, leaning back further and getting lower along the tail; chevrons are slim rods leaning back and widening into a blade (rough tyrannosaur shapes, not a specimen's measurements); drawing only, the walk is unchanged; files get `_spines` |
| `--gastralia` | Draw pseudo-gastralia: rows of slim belly ribs from the pubic boot forward to the front of the rib cage, each a U across the belly (4 cm blocks with `--ribs blocky`, round otherwise); not any specimen's gastral basket; drawing only, the walk is unchanged; files get `_gastralia` |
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

- **Skeleton:** simplified to the main locomotor segments. Vertebrae within a segment, forelimb joints and gastralia are not present but the rest of the body is .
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
- Plus all the references in the paper

## Citation

If you use this code or the trained policies, please cite the paper:

> Pahl C. 2026. Hips Don't Lie: Reinforcement learning allows T. rex to walk again. *PLOS ONE*.

```bibtex
@article{pahl2026hips,
  author  = {Pahl, Cameron},
  title   = {Hips Don't Lie: Reinforcement learning allows {T. rex} to walk again},
  journal = {PLOS ONE},
  year    = {2026}
}
```

Each GitHub release of this repository, including the trained policies, is archived on Zenodo with its own DOI.

## License

The code and the trained policies are released under the MIT License (see `LICENSE`).

## Author

Cameron Pahl
