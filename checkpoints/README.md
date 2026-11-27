# Checkpoints

Copy these three files here from `github_export.zip` (made by the last notebook section):

| File | Content |
|---|---|
| `BEST_model.pt` | Scene-aware Transformer, K=1 (E3, `MapTransformer-K1`, seed 1): test ADE 0.717 m, FDE 1.597 m |
| `BEST_model.json` | Its metrics and training metadata |
| `scene_maps_train_res0.2.npz` | Walkability maps (`M`, `origins`) required by the model |

All other checkpoints (E1, E2, E3 × 3 seeds) are in `all_checkpoints.zip` and should be attached to a GitHub Release, not committed.
