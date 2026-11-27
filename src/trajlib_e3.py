"""E3: scene-aware (walkability map) and multi-hypothesis (winner-takes-all) Transformer."""
import os, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.ndimage import gaussian_filter
import trajlib as T

OBS, PRED = T.OBS, T.PRED
RES, PATCH, HALF = 0.2, 32, 6.0      # map 0.2 m/cell; patch 32x32 covering 12 m x 12 m


def build_maps(traj_dir, D_np, res=RES, margin=8.0, sigma=1.5):
    """Walkability maps from TRAIN-split pedestrians only (no val/test leakage)."""
    maps, origins = [], []
    for si, sc in enumerate(T.SCENES):
        df = T.load_scene(traj_dir, sc)
        tr_peds = np.unique(D_np['ped'][(D_np['scene'] == si) & (D_np['split'] == 0)])
        xy = df[df.ped.isin(tr_peds)][['x', 'y']].values
        (x0, y0), (x1, y1) = df[['x', 'y']].values.min(0) - margin, df[['x', 'y']].values.max(0) + margin
        W, H = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
        g, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=[H, W], range=[[y0, y0 + H * res], [x0, x0 + W * res]])
        g = np.log1p(gaussian_filter(g, sigma)); maps.append((g / g.max()).astype(np.float32)); origins.append((x0, y0))
    Hm, Wm = max(m.shape[0] for m in maps), max(m.shape[1] for m in maps)
    M = np.zeros((len(maps), 1, Hm, Wm), np.float32)
    for i, m in enumerate(maps): M[i, 0, :m.shape[0], :m.shape[1]] = m
    return M, np.array(origins, np.float32)


class MapSampler(nn.Module):
    """Local patch centred on the agent, in the (optionally rotated) agent frame: w = o + R^T q."""
    def __init__(self, M, origins, res=RES, patch=PATCH, half=HALF):
        super().__init__()
        self.register_buffer('M', torch.as_tensor(M, dtype=torch.float32))
        self.register_buffer('o', torch.as_tensor(origins, dtype=torch.float32))
        self.res, self.patch, self.H, self.W = res, patch, M.shape[-2], M.shape[-1]
        u = torch.linspace(-half, half, patch); gy, gx = torch.meshgrid(u, u, indexing='ij')
        self.register_buffer('q', torch.stack([gx, gy], -1).view(-1, 2))
    def forward(self, org, scene, R=None):
        B = len(org); q = self.q[None].expand(B, -1, -1)
        if R is not None: q = torch.bmm(q, R)            # rotated frame -> world-aligned offsets
        w, o = q + org[:, None], self.o[scene]
        gx = ((w[..., 0] - o[:, None, 0]) / self.res) / self.W * 2 - 1
        gy = ((w[..., 1] - o[:, None, 1]) / self.res) / self.H * 2 - 1
        grid = torch.stack([gx, gy], -1).view(B, self.patch, self.patch, 2)
        return Fn.grid_sample(self.M[scene], grid, align_corners=False, padding_mode='zeros')


class E3Model(nn.Module):
    """Transformer encoder (+ optional map CNN) with a K-hypothesis head returning (traj[B,K,12,2], logits[B,K])."""
    def __init__(self, use_map=False, K=1, d=64, heads=4, layers=3, ff=256, drop=0.1, map_dim=128):
        super().__init__()
        self.use_map, self.K = use_map, K
        self.emb = nn.Linear(4, d); self.pos = nn.Parameter(torch.randn(1, OBS, d) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True),
                                         layers, enable_nested_tensor=False)
        if use_map:
            self.cnn = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                     nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(),
                                     nn.Linear(64 * (PATCH // 8) ** 2, map_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(OBS * d + (map_dim if use_map else 0), 256), nn.ReLU(),
                                  nn.Linear(256, K * PRED * 2 + K))
    def forward(self, obs, patch=None):
        z = self.enc(self.emb(T.feats(obs)) + self.pos).flatten(1)
        if self.use_map: z = torch.cat([z, self.cnn(patch)], -1)
        o, B = self.head(z), len(obs)
        return o[:, :self.K * PRED * 2].view(B, self.K, PRED, 2).cumsum(2), o[:, self.K * PRED * 2:]


def wta_loss(traj, logits, fut, eps=0.05, w_cls=0.1):
    """Relaxed winner-takes-all + classification of the winning hypothesis (reduces to ADE for K=1)."""
    d = torch.linalg.norm(traj - fut[:, None], dim=-1).mean(-1)          # (B,K)
    if d.shape[1] == 1: return d.mean()
    best = d.argmin(1)
    return d.gather(1, best[:, None]).mean() + eps * d.mean() + w_cls * Fn.cross_entropy(logits, best)


def rot(B, device):
    th = torch.rand(B, device=device) * 2 * math.pi; c, s = torch.cos(th), torch.sin(th)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def apply_rot(x, R):
    return (x.reshape(x.shape[0], -1, 2) @ R.transpose(1, 2)).reshape(x.shape)


@torch.no_grad()
def evaluate(model, sampler, D, idx, bs=2048):
    """Per-sample top-1 ADE/FDE (most probable hypothesis) and best-of-K minADE/minFDE."""
    model.eval(); out = {k: [] for k in ('ade', 'fde', 'minade', 'minfde')}
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        traj, lg = model(D['obs'][b], sampler(D['org'][b], D['scene'][b]) if model.use_map else None)
        d = torch.linalg.norm(traj - D['fut'][b][:, None], dim=-1)
        dt = d[torch.arange(len(b), device=d.device), lg.argmax(1)]
        out['ade'].append(dt.mean(1)); out['fde'].append(dt[:, -1])
        out['minade'].append(d.mean(2).min(1).values); out['minfde'].append(d[:, :, -1].min(1).values)
    return {k: torch.cat(v) for k, v in out.items()}


def load_e3(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = E3Model(ck['use_map'], ck['K']).to(device); m.load_state_dict(ck['state_dict']); m.eval(); return m


def run_e3(name, use_map, K, D, sampler, seed, root, exp='E3_scene', epochs=200, bs=128, lr=1e-3,
           patience=25, augment=True, device='cuda'):
    T.set_seed(seed); model = E3Model(use_map, K).to(device)
    tr, va, te = [torch.where(D['split'] == k)[0] for k in (0, 1, 2)]
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    hist, best, best_state, best_ep, t0 = [], 1e9, None, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train(); perm = tr[torch.randperm(len(tr), device=tr.device)]; tl = 0.
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; obs, fut = D['obs'][b], D['fut'][b]
            R = rot(len(b), obs.device) if augment else None
            if R is not None: obs, fut = apply_rot(obs, R), apply_rot(fut, R)
            patch = sampler(D['org'][b], D['scene'][b], R) if use_map else None
            loss = wta_loss(*model(obs, patch), fut)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += loss.item() * len(b)
        v = evaluate(model, sampler, D, va); sel = v['minade'].mean().item()   # = ADE when K=1
        sched.step(sel)
        hist.append(dict(epoch=ep, train_loss=tl / len(tr), val_ade=v['ade'].mean().item(), val_minade=sel))
        if sel < best: best, best_ep, best_state = sel, ep, {k: x.detach().clone() for k, x in model.state_dict().items()}
        elif ep - best_ep >= patience: break
        if ep % 20 == 0: print(f'   ep {ep:3d} | loss {tl / len(tr):.4f} | val ADE {hist[-1]["val_ade"]:.4f} | val minADE {sel:.4f}')
    model.load_state_dict(best_state); train_time = time.time() - t0

    r = evaluate(model, sampler, D, te); sc = D['scene'][te]
    row = dict(exp=exp, model=name, seed=seed, params=nparams, epochs_run=len(hist), best_epoch=best_ep,
               train_time_s=round(train_time, 1), val_ADE=best,
               test_ADE=r['ade'].mean().item(), test_FDE=r['fde'].mean().item(),
               test_minADE20=r['minade'].mean().item(), test_minFDE20=r['minfde'].mean().item())
    for si, s in enumerate(T.SCENES):
        m = sc == si
        row[f'ADE_{s}'] = r['ade'][m].mean().item(); row[f'FDE_{s}'] = r['fde'][m].mean().item()
        row[f'minADE20_{s}'] = r['minade'][m].mean().item(); row[f'minFDE20_{s}'] = r['minfde'][m].mean().item()
    b = te[:1]
    with torch.no_grad():
        f = lambda: model(D['obs'][b], sampler(D['org'][b], D['scene'][b]) if use_map else None)
        for _ in range(10): f()
        T.sync(device); t = time.perf_counter()
        for _ in range(200): f()
        T.sync(device)
    row['latency_ms'] = (time.perf_counter() - t) / 200 * 1000
    os.makedirs(f'{root}/models/{exp}', exist_ok=True); os.makedirs(f'{root}/logs/{exp}', exist_ok=True)
    torch.save(dict(model=name, use_map=use_map, K=K, state_dict=model.state_dict(), metrics=row,
                    maps='data/processed/scene_maps_train_res0.2.npz'), f'{root}/models/{exp}/{name}_s{seed}.pt')
    json.dump(hist, open(f'{root}/logs/{exp}/{name}_s{seed}.json', 'w'))
    T.log_row(row, f'{root}/results/experiments.csv')
    return row


@torch.no_grad()
def predict(model, sampler, obs_world, scene_idx):
    """Inference helper. obs_world: (8,2) world coordinates (m). Returns (K,12,2) world trajectories and probabilities."""
    dev = next(model.parameters()).device
    obs_world = np.asarray(obs_world, np.float32); org = obs_world[-1]
    obs = torch.tensor(obs_world - org, device=dev)[None]
    patch = sampler(torch.tensor(org, device=dev)[None], torch.tensor([scene_idx], device=dev)) if model.use_map else None
    traj, lg = model(obs, patch)
    return traj[0].cpu().numpy() + org, torch.softmax(lg[0], -1).cpu().numpy()
