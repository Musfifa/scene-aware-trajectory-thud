"""Core library: THUD++ trajectory data, baseline models (E1/E2), training and evaluation.

Experiments in the paper:
  E1  in-domain comparison (pedestrian-disjoint split, all scenes)
  E2  leave-one-scene-out generalisation
  (E3 scene-aware / multimodal models live in trajlib_e3.py)
"""
import os, json, time, math, random
import numpy as np, pandas as pd, torch, torch.nn as nn

OBS, PRED, STEP, K = 8, 12, 10, 12          # observe 8, predict 12 steps; 10 frames per step; 12 neighbours
SCENES = ['gym', 'office', 'supermarket']


# ----------------------------------------------------------------------------- data
def load_scene(traj_dir, scene):
    """Read one THUD++ scene file (tab-separated: frameID pedID x y). Avoids glob (file names contain [ ])."""
    d = os.path.join(traj_dir, scene)
    f = [x for x in os.listdir(d) if x.endswith('.txt')][0]
    df = pd.read_csv(os.path.join(d, f), sep=r'\s+', header=None, names=['frame', 'ped', 'x', 'y'])
    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    df[['frame', 'ped']] = df[['frame', 'ped']].astype(int)
    return df.sort_values(['ped', 'frame']).reset_index(drop=True)


def build_windows(df, obs=OBS, pred=PRED, step=STEP, k=K):
    """All (obs+pred)-step windows (stride 1), expressed relative to the last observed position."""
    seq = obs + pred
    pos = {(int(f), int(p)): (x, y) for f, p, x, y in df[['frame', 'ped', 'x', 'y']].itertuples(index=False)}
    by_frame = {f: g[['ped', 'x', 'y']].values for f, g in df.groupby('frame')}
    O, F, NB, NM, P, OR = [], [], [], [], [], []
    for ped, g in df.groupby('ped'):
        fr, xy = g.frame.values, g[['x', 'y']].values
        for i in range(len(fr) - seq + 1):
            if fr[i + seq - 1] - fr[i] != step * (seq - 1):
                continue
            tr, ofr = xy[i:i + seq], fr[i:i + obs]
            org = tr[obs - 1]
            cand = by_frame[ofr[-1]]; cand = cand[cand[:, 0] != ped]
            if len(cand):
                cand = cand[np.argsort(np.hypot(cand[:, 1] - org[0], cand[:, 2] - org[1]))[:k]]
            nb = np.zeros((k, obs, 2), np.float32); nm = np.zeros((k, obs), np.float32)
            for j, q in enumerate(cand[:, 0].astype(int)):
                for t, f in enumerate(ofr):
                    v = pos.get((int(f), q))
                    if v is not None:
                        nb[j, t] = np.array(v) - org; nm[j, t] = 1
            O.append(tr[:obs] - org); F.append(tr[obs:] - org); NB.append(nb); NM.append(nm)
            P.append(ped); OR.append(org)
    return dict(obs=np.array(O, np.float32), fut=np.array(F, np.float32), nb=np.stack(NB), nm=np.stack(NM),
                ped=np.array(P), org=np.array(OR, np.float32))


def build_dataset(traj_dir, out_path, split_seed=42, ratios=(0.7, 0.1, 0.2)):
    """Windows for all scenes + pedestrian-disjoint split (0=train, 1=val, 2=test) per scene."""
    parts = []
    for si, sc in enumerate(SCENES):
        w = build_windows(load_scene(traj_dir, sc))
        peds = np.unique(w['ped']); rng = np.random.RandomState(split_seed); rng.shuffle(peds)
        n_tr, n_va = int(ratios[0] * len(peds)), int(ratios[1] * len(peds))
        lab = {p: 0 for p in peds[:n_tr]}
        lab.update({p: 1 for p in peds[n_tr:n_tr + n_va]}); lab.update({p: 2 for p in peds[n_tr + n_va:]})
        w['split'] = np.array([lab[p] for p in w['ped']]); w['scene'] = np.full(len(w['ped']), si)
        parts.append(w)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(out_path, **D)
    return D


def to_torch(D, device):
    return {k: torch.tensor(v).to(device) for k, v in D.items()}


# ----------------------------------------------------------------------------- models
def feats(obs):
    vel = torch.zeros_like(obs); vel[:, 1:] = obs[:, 1:] - obs[:, :-1]
    return torch.cat([obs, vel], -1)                                     # (B,T,4): position + velocity


class CV(nn.Module):
    """Constant-velocity baseline (no parameters)."""
    def forward(self, obs, nb=None, nm=None):
        v = obs[:, -1] - obs[:, -2]
        t = torch.arange(1, PRED + 1, device=obs.device).float()
        return v[:, None, :] * t[None, :, None]


class MLP(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS * 4, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, PRED * 2))
    def forward(self, obs, nb=None, nm=None):
        return self.net(feats(obs).flatten(1)).view(-1, PRED, 2).cumsum(1)


class RNNModel(nn.Module):
    def __init__(self, cell='lstm', h=128, layers=2, emb=64):
        super().__init__()
        self.emb = nn.Linear(4, emb)
        self.rnn = (nn.LSTM if cell == 'lstm' else nn.GRU)(emb, h, layers, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, PRED * 2))
    def forward(self, obs, nb=None, nm=None):
        out, _ = self.rnn(torch.relu(self.emb(feats(obs))))
        return self.head(out[:, -1]).view(-1, PRED, 2).cumsum(1)


class Seq2Seq(nn.Module):
    def __init__(self, h=128, emb=64):
        super().__init__()
        self.emb = nn.Linear(4, emb); self.enc = nn.LSTM(emb, h, batch_first=True)
        self.demb = nn.Linear(2, emb); self.dec = nn.LSTMCell(emb, h); self.out = nn.Linear(h, 2)
    def forward(self, obs, nb=None, nm=None):
        _, (hn, cn) = self.enc(torch.relu(self.emb(feats(obs))))
        h, c, d, outs = hn[-1], cn[-1], obs[:, -1] - obs[:, -2], []
        for _ in range(PRED):
            h, c = self.dec(torch.relu(self.demb(d)), (h, c)); d = self.out(h); outs.append(d)
        return torch.stack(outs, 1).cumsum(1)


class TransformerModel(nn.Module):
    def __init__(self, d=64, heads=4, layers=3, ff=256, drop=0.1):
        super().__init__()
        self.emb = nn.Linear(4, d); self.pos = nn.Parameter(torch.randn(1, OBS, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(OBS * d, 256), nn.ReLU(), nn.Linear(256, PRED * 2))
    def forward(self, obs, nb=None, nm=None):
        z = self.enc(self.emb(feats(obs)) + self.pos)
        return self.head(z.flatten(1)).view(-1, PRED, 2).cumsum(1)


class SocialAttnLSTM(nn.Module):
    """Target LSTM + shared neighbour LSTM + attention pooling (a learned null token handles 'no neighbours')."""
    def __init__(self, h=128, emb=64, heads=4):
        super().__init__()
        self.emb = nn.Linear(4, emb); self.enc = nn.LSTM(emb, h, batch_first=True)
        self.nemb = nn.Linear(5, emb); self.nenc = nn.LSTM(emb, h, batch_first=True)
        self.null = nn.Parameter(torch.zeros(1, 1, h))
        self.att = nn.MultiheadAttention(h, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, PRED * 2))
    def forward(self, obs, nb, nm):
        B, Kn, T, _ = nb.shape
        _, (ht, _) = self.enc(torch.relu(self.emb(feats(obs)))); ht = ht[-1]
        nv = torch.zeros_like(nb)
        nv[:, :, 1:] = (nb[:, :, 1:] - nb[:, :, :-1]) * (nm[:, :, 1:] * nm[:, :, :-1])[..., None]
        nf = torch.cat([nb * nm[..., None], nv, nm[..., None]], -1).view(B * Kn, T, 5)
        _, (hn, _) = self.nenc(torch.relu(self.nemb(nf))); hn = hn[-1].view(B, Kn, -1)
        keys = torch.cat([self.null.expand(B, 1, -1), hn], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=nb.device), nm[:, :, -1] == 0], 1)
        ctx, _ = self.att(ht[:, None], keys, keys, key_padding_mask=pad)
        return self.head(torch.cat([ht, ctx[:, 0]], -1)).view(-1, PRED, 2).cumsum(1)


MODELS = {
    'CV': CV, 'MLP': MLP,
    'LSTM': lambda: RNNModel('lstm'), 'GRU': lambda: RNNModel('gru'),
    'Seq2Seq': Seq2Seq, 'Transformer': TransformerModel, 'SocialAttnLSTM': SocialAttnLSTM,
}


# ----------------------------------------------------------------------------- train / eval
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def rotate(*xs):
    """Apply the same random 2-D rotation (per sample) to every tensor (B, ..., 2)."""
    B = xs[0].shape[0]; th = torch.rand(B, device=xs[0].device) * 2 * math.pi
    c, s = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return [(x.reshape(B, -1, 2) @ R.transpose(1, 2)).reshape(x.shape) for x in xs]


def ade_fde(pred, fut):
    d = torch.linalg.norm(pred - fut, dim=-1); return d.mean(1), d[:, -1]


@torch.no_grad()
def evaluate(model, D, idx, bs=2048):
    """Per-sample ADE and FDE for the samples in idx."""
    model.eval(); A, F = [], []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        a, f = ade_fde(model(D['obs'][b], D['nb'][b], D['nm'][b]), D['fut'][b]); A.append(a); F.append(f)
    return torch.cat(A), torch.cat(F)


def log_row(row, csv):
    """Append/replace one result row (keyed by exp, model, seed) in the shared CSV."""
    df = pd.DataFrame([row])
    if os.path.exists(csv):
        old = pd.read_csv(csv)
        old = old[~((old.exp == row['exp']) & (old.model == row['model']) & (old.seed == row['seed']))]
        df = pd.concat([old, df])
    df.to_csv(csv, index=False)


def run_experiment(name, D, seed, root, exp='E1_mixed', epochs=200, bs=128, lr=1e-3,
                   patience=25, augment=True, device='cuda'):
    """Train one model with one seed, evaluate on split==2, save checkpoint/log, append to results CSV."""
    set_seed(seed); model = MODELS[name]().to(device)
    tr, va, te = [torch.where(D['split'] == k)[0] for k in (0, 1, 2)]
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hist, best_ade, best_state, best_ep, t0 = [], 1e9, None, 0, time.time()
    if nparams > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
        for ep in range(1, epochs + 1):
            model.train(); perm = tr[torch.randperm(len(tr), device=tr.device)]; tl = 0.
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                obs, fut, nb, nm = D['obs'][b], D['fut'][b], D['nb'][b], D['nm'][b]
                if augment: obs, fut, nb = rotate(obs, fut, nb)
                loss = torch.linalg.norm(model(obs, nb, nm) - fut, dim=-1).mean()   # ADE loss
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                tl += loss.item() * len(b)
            va_a, va_f = [x.mean().item() for x in evaluate(model, D, va)]
            sched.step(va_a)
            hist.append(dict(epoch=ep, train_loss=tl / len(tr), val_ade=va_a, val_fde=va_f, lr=opt.param_groups[0]['lr']))
            if va_a < best_ade:
                best_ade, best_ep = va_a, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif ep - best_ep >= patience:
                break
            if ep % 20 == 0:
                print(f'   ep {ep:3d} | train {tl / len(tr):.4f} | val ADE {va_a:.4f} FDE {va_f:.4f}')
        model.load_state_dict(best_state)
    train_time = time.time() - t0

    va_a = evaluate(model, D, va)[0].mean().item()
    A, F = evaluate(model, D, te); sc = D['scene'][te]
    row = dict(exp=exp, model=name, seed=seed, params=nparams, epochs_run=len(hist), best_epoch=best_ep,
               train_time_s=round(train_time, 1), val_ADE=va_a,
               test_ADE=A.mean().item(), test_FDE=F.mean().item())
    for si, s in enumerate(SCENES):
        m = sc == si; row[f'ADE_{s}'] = A[m].mean().item(); row[f'FDE_{s}'] = F[m].mean().item()
    model.eval(); b = te[:1]                                             # latency at batch size 1
    with torch.no_grad():
        for _ in range(10): model(D['obs'][b], D['nb'][b], D['nm'][b])
        sync(device); t = time.perf_counter()
        for _ in range(200): model(D['obs'][b], D['nb'][b], D['nm'][b])
        sync(device)
    row['latency_ms'] = (time.perf_counter() - t) / 200 * 1000

    os.makedirs(f'{root}/models/{exp}', exist_ok=True); os.makedirs(f'{root}/logs/{exp}', exist_ok=True)
    torch.save(dict(model=name, state_dict=model.state_dict(), obs=OBS, pred=PRED, metrics=row),
               f'{root}/models/{exp}/{name}_s{seed}.pt')
    json.dump(hist, open(f'{root}/logs/{exp}/{name}_s{seed}.json', 'w'))
    log_row(row, f'{root}/results/experiments.csv')
    return row


def load_model(root, name, exp, seed, device):
    ck = torch.load(f'{root}/models/{exp}/{name}_s{seed}.pt', map_location=device, weights_only=False)
    m = MODELS[name]().to(device); m.load_state_dict(ck['state_dict']); m.eval(); return m
