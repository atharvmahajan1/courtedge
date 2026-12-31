"""RallyGPT: a small causal transformer trained from scratch on rallies written as a sequence of shots.

It reads a point one event at a time and answers two questions at every step:
  1. What happens next? (a serve, a shot type + direction, or how the point ends)
  2. Who wins the point from here?
"""
import argparse, json, time
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
from .parse import in_play
from .shot_model import N_PLAYERS, SURF, split_of

KINDS = sorted("fbrsvzopuylmhijktq"); K = {k: i for i, k in enumerate(KINDS)}
# 0 pad | 1-3 serve wide/body/T | 4-75 shot type x direction | 76-79 endings | 80 start
WIN, FORCED, UNFORCED, DOUBLE, BOS, V, T = 76, 77, 78, 79, 80, 81, 26
END = {"*": WIN, "#": FORCED, "@": UNFORCED}
shot_token = lambda kind, direction: 4 + K[kind]*4 + direction
serve_token = lambda d: d - 3
CTX = ["server", "returner", "server_left", "returner_left", "surface", "women", "second", "ad_court"]


def ad_court(score):
    """1 when the point is served from the ad side: an odd number of points played in the game or tiebreak."""
    try: return sum({"40": 3, "AD": 4}[s] if s in ("40", "AD") else int(s) for s in str(score).upper().split("-")) % 2
    except ValueError: return 0


def encode(rally, server_won):
    """Tokens for one point, or None if the chart doesn't say how it ended or disagrees with the score."""
    out = [serve_token(rally.shots[0].direction)] + [shot_token(s.kind, s.direction) for s in rally.shots[1:]]
    end = END.get(rally.ending) or (DOUBLE if len(out) == 1 else None)
    if end is None: return None
    last_is_server = len(out) % 2 == 1
    if (last_is_server if end == WIN else not last_is_server) != server_won: return None
    return (out + [end])[:T-1]


def build(matches, points):
    m = matches.copy(); m["split"] = split_of(m.date); tr = m[m.split == 0]
    names = pd.concat([tr.p1, tr.p2]).value_counts().index[:N_PLAYERS]
    pid = {p: i+1 for i, p in enumerate(names)}
    info = {r.match_id: (i, pid.get(r.p1, 0), pid.get(r.p2, 0), int(r.hand1 == "L"), int(r.hand2 == "L"), SURF[r.Surface], int(r.tour == "W"), r.split)
            for i, r in enumerate(m.itertuples())}
    X, C, W, S, M, Q = [], [], [], [], [], []
    for mid, svr, a, b, won, pts in zip(points.match_id, points.Svr, points["1st"], points["2nd"], points.PtWinner, points.Pts):
        r, second = in_play(a, b)
        t = encode(r, won == svr) if r else None
        if t is None: continue
        i, p1, p2, h1, h2, surf, w, sp = info[mid]
        X.append(np.array([BOS] + t + [0]*(T-1-len(t)), np.uint8)); W.append(won == svr); S.append(sp); M.append(i); Q.append(svr)
        ad = ad_court(pts); C.append((p1, p2, h1, h2, surf, w, second, ad) if svr == 1 else (p2, p1, h2, h1, surf, w, second, ad))
    return {"x": np.stack(X), "c": np.array(C, np.int16), "won": np.array(W), "split": np.array(S), "match": np.array(M), "svr": np.array(Q)}, list(names), m.match_id.tolist()


class RallyGPT(nn.Module):
    def __init__(self, d=96, layers=3, heads=4, drop=.1):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.player = nn.Embedding(N_PLAYERS+1, d)       # style vector, shared by both roles
        self.role = nn.Linear(2*d, d)                    # (next hitter, other player) -> d
        self.ctx = nn.Linear(3 + 6, d)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, heads, 4*d, drop, "gelu", batch_first=True, norm_first=True) for _ in range(layers)])
        self.norm, self.next, self.value = nn.LayerNorm(d), nn.Linear(d, V), nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, c):
        """x: tokens so far, starting with BOS. Returns next-event logits and the logit that the SERVER wins, at every step."""
        B, L = x.shape; server_next = (torch.arange(L, device=x.device) % 2 == 0)[None, :, None]
        s, r = self.player(c[:, 0])[:, None], self.player(c[:, 1])[:, None]
        roles = self.role(torch.cat([torch.where(server_next, s, r), torch.where(server_next, r, s)], -1))
        flip = lambda a, b: torch.where(server_next[..., 0], a[:, None], b[:, None]).float()
        flags = torch.stack([flip(c[:, 2], c[:, 3]), flip(c[:, 3], c[:, 2]), server_next[..., 0].expand(B, L).float(),
                             c[:, 5:6].expand(B, L).float(), c[:, 6:7].expand(B, L).float(), c[:, 7:8].expand(B, L).float()], -1)
        surf = F.one_hot(c[:, 4], 3)[:, None].expand(B, L, 3).float()
        h = self.tok(x) + self.pos.weight[:L] + roles + self.ctx(torch.cat([surf, flags], -1))
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)   # no looking ahead
        for b in self.blocks: h = b(h, src_mask=mask)
        h = self.norm(h); return self.next(h), self.value(h)[..., 0]


def batches(d, idx, bs, shuffle):
    """Group points of similar length so little time is wasted on padding."""
    n = (d["x"][idx] > 0).sum(1)
    if shuffle:
        idx = idx[np.argsort(n + np.random.rand(len(idx))*1.5)]; chunks = np.array_split(idx, max(1, len(idx)//bs)); np.random.shuffle(chunks)
    else: chunks = np.array_split(idx[np.argsort(n, kind="stable")], max(1, len(idx)//bs))
    for k in chunks:
        L = int((d["x"][k] > 0).sum(1).max())
        yield k, torch.from_numpy(d["x"][k][:, :L]).long(), torch.from_numpy(d["c"][k]).long(), torch.from_numpy(d["won"][k]).float()


def losses(logits, value, x, won, total=None):
    """total: divide by a fixed token count instead of this batch's own. Batches hold points of one length, so a plain
    per-batch average would count every token in a short point more than one in a long point and make rallies end too soon."""
    tgt = x[:, 1:]; ok = tgt > 0
    ce = F.cross_entropy(logits[:, :-1][ok], tgt[ok]); v = F.binary_cross_entropy_with_logits(value[:, :-1][ok], won[:, None].expand_as(tgt)[ok])
    if total: ce, v = ce*ok.sum()/total, v*ok.sum()/total
    return ce, v


def evaluate(model, d, idx, mask_players=False):
    model.eval(); tot = np.zeros(2); n = 0
    with torch.no_grad():
        for k, x, c, won in batches(d, idx, 4096, False):
            if mask_players: c = c.clone(); c[:, :2] = 0
            q = int((x[:, 1:] > 0).sum()); a, b = losses(*model(x, c), x, won); tot += q*np.array([a.item(), b.item()]); n += q
    return {"next_event_loss": tot[0]/n, "point_winner_loss": tot[1]/n, "events": n}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--epochs", type=int, default=3); a.add_argument("--bs", type=int, default=1024); a = a.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    d, names, ids = build(pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet"))
    np.savez("data/rallies.npz", **d); json.dump({"players": names, "matches": ids}, open("data/rally_index.json", "w"))
    tr, va = (np.flatnonzero(d["split"] == i) for i in (0, 1)); model = RallyGPT()
    print("points", [int((d["split"] == i).sum()) for i in range(3)], "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs*(len(tr)//a.bs)+a.epochs, pct_start=.1)
    best = 9; step = 0; typical = a.bs*float((d["x"][tr] > 0).sum(1).mean()-1)
    for ep in range(a.epochs):
        model.train(); t0 = time.time()
        for k, x, c, won in batches(d, tr, a.bs, True):
            c[:, :2] *= (torch.rand(len(c), 2) > .15)      # sometimes hide who is playing, so "unknown player" = generic advice
            ce, v = losses(*model(x, c), x, won, typical); loss = ce + v
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); step += 1
            if step % 200 == 0: print(step, round(ce.item(), 3), round(v.item(), 3), f"{time.time()-t0:.0f}s", flush=True)
        r = evaluate(model, d, va); print("epoch", ep, r, flush=True)
        if r["next_event_loss"] + r["point_winner_loss"] < best:
            best = r["next_event_loss"] + r["point_winner_loss"]; torch.save(model.state_dict(), "data/rally_gpt.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
