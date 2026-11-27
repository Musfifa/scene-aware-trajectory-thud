"""Predict a future trajectory with the best model (scene-aware Transformer).

Run from the repository root after placing the files in checkpoints/:
    python examples/predict_example.py
"""
import sys, numpy as np
sys.path.insert(0, 'src')
import trajlib_e3 as E3

model = E3.load_e3('checkpoints/BEST_model.pt', 'cpu')
maps = np.load('checkpoints/scene_maps_train_res0.2.npz')
sampler = E3.MapSampler(maps['M'], maps['origins'])

# Example: a pedestrian in the supermarket (scene 2) walking along an aisle at about 1.2 m/s (0.4 s per step).
obs_world = np.stack([np.linspace(-20.0, -16.6, 8), np.full(8, -1.5)], axis=1)
traj, prob = E3.predict(model, sampler, obs_world, scene_idx=2)
best = traj[prob.argmax()]
print('Observed (m):\n', obs_world.round(2))
print('Predicted next 4.8 s (m):\n', best.round(2))
