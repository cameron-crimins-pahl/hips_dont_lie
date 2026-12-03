# Trained policies

These are the trained Soft Actor-Critic policies (Stable-Baselines3 `.zip` files) for the paper *Hips Don't Lie: Reinforcement learning allows T. rex to walk again* (Pahl, PLOS ONE, 2026). Each file is named `sac-<cluster job id>-<git commit it was trained on>-<training steps, in millions>M.zip`.

| File | Trackway | Trained on commit | Deterministic run (tested setup below) |
|---|---|---|---|
| `sac-185288-fe2ec82-12M.zip` | Straight | `fe2ec82` (2026-09-26) | Reaches 17 of 18 target prints, the last at 15.75 s. The episode ends at 17.6 s (352 steps). This policy produced the straight-trackway results in the paper. |
| `sac-193040-c15dd99-57M.zip` | Curved | `c15dd99` (2026-10-01) | Reaches 16 of 18 target prints, the last at 9.95 s. The episode ends upright at 10.15 s (203 steps). |

**About the curved-trackway policy:** the policy behind the paper's curved-trackway results was not preserved. `sac-193040-c15dd99-57M` comes from an earlier curved-trackway run on the same body and trackway (`trexml_GOLD22_7500kg_pd.xml`, unchanged since `c15dd99`). It is included so that walking on the curved trackway can be reproduced and inspected.

## Run them

From the repository root, after `uv sync`:

```bash
# straight trackway: this policy was trained before commit d872b99, so it needs the straight XML and the legacy input frame
TREX_LEGACY_FRAME=1 TREX_XML=trexml_GOLD22_7500kg_pd_straight.xml \
  uv run python make_videos.py --model policies/sac-185288-fe2ec82-12M.zip --cameras follow_hips --max-steps 352

# curved trackway (the default XML)
uv run python make_videos.py --model policies/sac-193040-c15dd99-57M.zip --cameras follow_hips --max-steps 203
```

Set `--max-steps` to the episode length. A longer recording restarts the episode once it ends and plays it again. `make_videos.py --help` lists the cameras and overlays. Videos are saved to `scratch/test_videos/` unless `--outdir` says otherwise.

## Reproducibility

The walk is chaotic. In testing, nudging the policy's actions by one part in a million changed how far the straight-trackway animal got, anywhere from 5 to 17 prints. Other hardware or library versions can therefore send a run along a different path after a few seconds. A GPU render of the straight policy on a Linux cluster, for example, reached 5 prints.

The results in the table were obtained with:
- an Apple-silicon Mac (macOS, arm64), running the policy on the CPU;
- Python 3.11.15, MuJoCo 3.10.0, Stable-Baselines3 2.9.0, PyTorch 2.9.0, Gymnasium 1.3.0 and NumPy 2.4.6 (the versions in `uv.lock`).

SHA-256 checksums:

```
19d737237aec9c80d21da541f2f6c72a0572c9fb1e3aa02d7b8ea0a7be01f8f2  sac-185288-fe2ec82-12M.zip
d5f08a39b93cc061d273ef95ab488f42b2a0f211f90bcd7a8b20071f9923bbed  sac-193040-c15dd99-57M.zip
```

The policies are released under the same MIT licence as the code (see `LICENSE`).
