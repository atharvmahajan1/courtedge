"""PyTorch LSTM: predict where the next rally shot goes (1/2/3) from the shots before it."""
import argparse, json, time
import numpy as np, pandas as pd, torch
from torch import nn
from .parse import in_play

KINDS = ["<pad>", "S"] + sorted("fbrsvzopuylmhijktq")
KID = {k: i for i, k in enumerate(KINDS)}
MAX_LEN, N_PLAYERS = 16, 400
TRAIN_END, VAL_END = pd.Timestamp("2024-07-01"), pd.Timestamp("2025-07-01")
SURF = {"Hard": 0, "Clay": 1, "Grass": 2}


def split_of(date):
    return np.where(date < TRAIN_END, 0, np.where(date < VAL_END, 1, 2))


def build(matches, points):
    """Tensors with one row per rally. y[t] is the direction of shot t+1 (-1 = ignore)."""
    m = matches.copy()
    m["split"] = split_of(m.date)
    tr = m[m.split == 0]
    top = pd.concat([tr.p1, tr.p2]).value_counts().index[:N_PLAYERS]
    pid = {p: i + 1 for i, p in enumerate(top)}  # 0 = unknown; vocab from train only
    info = {r.match_id: (pid.get(r.p1, 0), pid.get(r.p2, 0), SURF[r.Surface], int(r.tour == "W"), r.split)
            for r in m.itertuples()}
    X, C, Y = [], [], []
    for mid, svr, a, b in zip(points.match_id, points.Svr, points["1st"], points["2nd"]):
        rally, second = in_play(a, b)
        if rally is None or len(rally.shots) < 2:
            continue
        sh = rally.shots[:MAX_LEN + 1]
        x = np.zeros((MAX_LEN, 3), np.int8); y = np.full(MAX_LEN, -1, np.int8)
        for t in range(len(sh) - 1):
            x[t] = KID[sh[t].kind], sh[t].direction, max(sh[t].depth - 6, 0)
            y[t] = sh[t + 1].direction - 1 if sh[t + 1].direction else -1
        p1, p2, surf, w, sp = info[mid]
        s, r = (p1, p2) if svr == 1 else (p2, p1)
        X.append(x); Y.append(y); C.append((s, r, surf, w, int(second), sp))
    return np.stack(X), np.array(C, np.int16), np.stack(Y)


class ShotLSTM(nn.Module):
    def __init__(self, hidden=128, emb=16):
        super().__init__()
        self.kind = nn.Embedding(len(KINDS), emb, padding_idx=0)
        self.dir = nn.Embedding(7, 8)
        self.depth = nn.Embedding(4, 4)
        self.player = nn.Embedding(N_PLAYERS + 1, emb)
        self.surf = nn.Embedding(3, 4)
        self.lstm = nn.LSTM(emb + 8 + 4 + 2 * emb + 4 + 3, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden + 2 * emb, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, x, c):
        B, T, _ = x.shape
        # whoever hits the NEXT shot: returner after the serve, then alternating
        returner_next = (torch.arange(T, device=x.device) % 2 == 0).expand(B, T)
        srv, ret = c[:, 0:1].expand(B, T), c[:, 1:2].expand(B, T)
        hitter = self.player(torch.where(returner_next, ret, srv))
        other = self.player(torch.where(returner_next, srv, ret))
        flags = torch.stack([returner_next.float(), c[:, 3:4].expand(B, T).float(),
                             c[:, 4:5].expand(B, T).float()], -1)
        h, _ = self.lstm(torch.cat([self.kind(x[..., 0]), self.dir(x[..., 1]), self.depth(x[..., 2]),
                                    hitter, other, self.surf(c[:, 2:3].expand(B, T)), flags], -1))
        return self.head(torch.cat([h, hitter, other], -1))


def evaluate(model, X, C, Y, bs=4096):
    model.eval(); loss = hit = n = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            y = Y[i:i+bs].long().flatten(); k = y >= 0
            out = model(X[i:i+bs].long(), C[i:i+bs].long()).flatten(0, 1)[k]; y = y[k]
            loss += nn.functional.cross_entropy(out, y, reduction="sum").item()
            hit += (out.argmax(1) == y).sum().item(); n += len(y)
    return {"log_loss": loss / n, "accuracy": hit / n, "n_shots": n}


def lookup_baseline(X, C, Y, fit, test):
    """Laplace-smoothed table keyed on the last two shots, role, tour. No learning."""
    def keys(idx):
        x = X[idx].astype(np.int64); prev = np.zeros_like(x); prev[:, 1:] = x[:, :-1]
        role = np.arange(MAX_LEN) % 2
        k = x[..., 0]*7 + x[..., 1]; k = k*4 + x[..., 2]; k = k*20 + prev[..., 0]; k = k*7 + prev[..., 1]
        k = (k*2 + role)*2 + C[idx][:, 3:4]
        y = Y[idx]; ok = y >= 0
        return k[ok], y[ok].astype(int)
    k, y = keys(fit); size = 20*7*4*20*7*4
    prior = np.bincount(y, minlength=3) / len(y)
    tab = np.zeros((size, 3)); np.add.at(tab, (k, y), 1); tab += 5 * prior
    tab /= tab.sum(1, keepdims=True)
    k, y = keys(test); p = tab[k]
    return ({"log_loss": float(-np.log(p[np.arange(len(y)), y]).mean()), "accuracy": float((p.argmax(1) == y).mean())},
            {"log_loss": float(-np.log(prior[y]).mean()), "accuracy": float((y == prior.argmax()).mean())})


def main():
    a = argparse.ArgumentParser(); a.add_argument("--epochs", type=int, default=4)
    a.add_argument("--bs", type=int, default=1024); a = a.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    X, C, Y = build(pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet"))
    sp = C[:, 5]; tr, va, te = (np.flatnonzero(sp == i) for i in range(3))
    table, majority = lookup_baseline(X, C, Y, tr, te)
    print("rallies", len(tr), len(va), len(te), "| lookup", table, "| majority", majority, flush=True)
    Xt, Ct, Yt = map(torch.from_numpy, (X, C, Y))
    model = ShotLSTM(); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    best, hist = 9, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); order = torch.from_numpy(np.random.permutation(tr))
        for idx in order.split(a.bs):
            out = model(Xt[idx].long(), Ct[idx].long())
            loss = nn.functional.cross_entropy(out.flatten(0, 1), Yt[idx].long().flatten(), ignore_index=-1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        v = evaluate(model, Xt[va], Ct[va], Yt[va]); hist.append(v)
        print(ep, {k: round(z, 4) for k, z in v.items()}, f"{time.time()-t0:.0f}s", flush=True)
        if v["log_loss"] < best:
            best = v["log_loss"]; torch.save(model.state_dict(), "data/shot_lstm.pt")
    model.load_state_dict(torch.load("data/shot_lstm.pt"))
    res = {"majority": majority, "lookup_table": table, "lstm": evaluate(model, Xt[te], Ct[te], Yt[te]),
           "val_history": hist, "rallies": {"train": len(tr), "val": len(va), "test": len(te)}}
    json.dump(res, open("reports/shot_model.json", "w"), indent=2); print(json.dumps(res["lstm"]))


if __name__ == "__main__":
    main()
