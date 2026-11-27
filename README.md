# Scene Context Matters More Than Architecture
### Pedestrian trajectory prediction for mobile robots in dynamic indoor environments (THUD++)

Code, results and trained models for the paper

> **Scene Context Matters More Than Architecture: Pedestrian Trajectory Prediction for Mobile Robots in Dynamic Indoor Environments**
> Musfifa Binte Akhtar, S. M. Jahangir Alam — Bangladesh Army University of Science and Technology (BAUST)

We benchmark seven trajectory predictors on the indoor **THUD++** trajectory dataset (gym, office, supermarket; 1,259 pedestrians, 14,102 samples). We then show that a simple **walkability map**, estimated from training trajectories only, improves a Transformer far more than any change of architecture does.

<p align="center"><img src="figures/fig_E3_multimodal.png" width="90%"><br>
<em>Scene-aware Transformer with 20 hypotheses (blue), top-1 (red), observed path (black) and ground truth (green).</em></p>

## Key results

The task is to observe 8 steps (3.2 s) and predict 12 steps (4.8 s). The split is pedestrian-disjoint (70/10/20), and every number is the mean ± std over 3 seeds. Errors are in metres; lower is better.

**E1: in-domain comparison.** All learned models land within about 5 cm of each other.

| Model | ADE | FDE | Params |
|---|---|---|---|
| Constant velocity | 1.202 | 2.698 | 0 |
| MLP | 1.013 ± 0.010 | 2.297 ± 0.013 | 80k |
| Seq2Seq-LSTM | 0.985 ± 0.005 | 2.254 ± 0.006 | 199k |
| GRU | 0.971 ± 0.010 | 2.226 ± 0.016 | 193k |
| LSTM | 0.970 ± 0.003 | 2.229 ± 0.008 | 251k |
| Social-Attention LSTM | 0.998 ± 0.019 | **2.208 ± 0.043** | 302k |
| Transformer | **0.961 ± 0.002** | 2.210 ± 0.002 | 288k |

**E2: leave-one-scene-out.** ADE on identical test samples, comparing a model that saw the scene in training with one that did not.

| Model | Gym seen → unseen | Office seen → unseen | Supermarket seen → unseen |
|---|---|---|---|
| Constant velocity | 0.645 → **0.645** | 1.490 → 1.490 | 1.558 → 1.558 |
| Transformer | 0.619 → 0.741 (+20%) | 1.328 → 1.354 (+2%) | 1.124 → **1.289** (+15%) |
| Social-Attention LSTM | 0.654 → 0.802 (+23%) | 1.233 → **1.301** (+6%) | 1.201 → 1.378 (+15%) |

The learned models pick up building-specific turning habits. On the unseen open gym, no learned model beats constant velocity.

**E3: scene context and multimodality**

| Model | ADE | FDE | minADE₂₀ | minFDE₂₀ |
|---|---|---|---|---|
| Transformer, K=1 | 0.956 ± 0.004 | 2.199 ± 0.006 | – | – |
| **+ walkability map, K=1 (best model)** | **0.717 ± 0.007** | **1.597 ± 0.016** | – | – |
| Transformer, K=20 | 1.131 ± 0.030 | 2.591 ± 0.053 | 0.350 ± 0.005 | 0.602 ± 0.009 |
| + walkability map, K=20 | 1.002 ± 0.017 | 2.220 ± 0.048 | **0.326 ± 0.003** | **0.522 ± 0.012** |

Adding the map cuts ADE by **25%** and FDE by **27%** (p < 10⁻⁵⁰), with the largest gain in the supermarket (−31%). That improvement is about 5× the spread between all seven architectures in E1.

## Repository structure

```
scene-aware-trajectory-thud/
├── src/
│   ├── trajlib.py        # data loading, windows/split, 7 baseline models, training & evaluation (E1, E2)
│   └── trajlib_e3.py     # walkability maps, rotation-consistent map sampler, scene-aware / K-hypothesis Transformer (E3)
├── notebooks/
│   └── THUD_trajectory_pipeline.ipynb   # end-to-end Colab pipeline: download → EDA → E1 → E2 → E3 → export
├── examples/
│   └── predict_example.py              # load the best model and predict a trajectory
├── checkpoints/          # BEST_model.pt (+ .json) and scene_maps_train_res0.2.npz
├── results/              # experiments.csv (every run), summaries, LaTeX tables, significance tests
├── figures/              # all paper figures
├── paper/                # IEEE conference paper (LaTeX + BibTeX + figures)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Reproducing the experiments

1. Open `notebooks/THUD_trajectory_pipeline.ipynb` in Google Colab (*File → Open notebook → GitHub*) and choose a **T4 GPU** runtime.
2. Run the cells in order. The notebook:
   - mounts Google Drive and works in `MyDrive/THUD_Project/`;
   - clones this repository;
   - downloads THUD++ from [Zenodo](https://doi.org/10.5281/zenodo.18459791) with an MD5 check;
   - runs E1, E2 and E3.
3. Training cells resume after a disconnect, because finished runs are skipped. Total time is about 3–4 h on a T4.
4. The last section exports results, figures and the best model as `github_export.zip`, ready to copy into this repository.

Settings: PyTorch, AdamW (lr 1e-3, wd 1e-4), batch size 128, at most 200 epochs, early stopping (patience 25) on validation ADE, random-rotation augmentation, seeds 0/1/2, split seed 42.

## Using the best model

```python
import sys, numpy as np
sys.path.insert(0, 'src')
import trajlib_e3 as E3

model = E3.load_e3('checkpoints/BEST_model.pt', 'cpu')          # scene-aware Transformer, K=1
maps = np.load('checkpoints/scene_maps_train_res0.2.npz')
sampler = E3.MapSampler(maps['M'], maps['origins'])

obs_world = np.array([[x0, y0], ..., [x7, y7]])                  # last 8 positions (m), one every 0.4 s
traj, prob = E3.predict(model, sampler, obs_world, scene_idx=2)   # 0 = gym, 1 = office, 2 = supermarket
future = traj[prob.argmax()]                                      # (12, 2) predicted positions in world metres
```

The maps are scene-specific. The scene-aware model only applies to the three THUD++ scenes, or to a new building once a map has been built from observed trajectories there.

## Citation

```bibtex
@inproceedings{akhtar2026scenecontext,
  title     = {Scene Context Matters More Than Architecture: Pedestrian Trajectory Prediction
               for Mobile Robots in Dynamic Indoor Environments},
  author    = {Akhtar, Musfifa Binte and Alam, S. M. Jahangir},
  booktitle = {IEEE Conference (to appear)},
  year      = {2026}
}
```

Please also cite the dataset:

```bibtex
@misc{li2024thudpp,
  title  = {{THUD++}: Large-Scale Dynamic Indoor Scene Dataset and Benchmark for Mobile Robots},
  author = {Li, Zeshun and Li, Fuhao and Zhang, Wanting and Zheng, Zijie and Liu, Xueping and Liu, Yongjin and Zeng, Long},
  howpublished = {arXiv:2412.08096},
  year   = {2024}
}
```

## License

The code is released under the MIT License. The THUD++ dataset is distributed by its authors under CC BY 4.0 ([Zenodo record 18459791](https://doi.org/10.5281/zenodo.18459791)). This repository does not redistribute the dataset; the notebook downloads it.
