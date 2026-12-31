"""The scout: what does it take to beat a player, and when opponents do it, does it work?

Plans come from RallyGPT, which only saw matches before July 2024. Every check below uses later matches.
Rules fixed before looking at any result:
  - A "choice" is a serve, or a rally shot with a charted direction. The plan's pick is the direction (same shot type) with the
    highest chance of winning the point according to the model.
  - "Better than expected" = point won minus the model's chance just BEFORE the shot, so easy situations don't count as good choices.
  - Player-specific plan = model knows who the target is. Generic plan = target's name hidden (only their hand is known).
  - Match check = match won minus the pre-match win odds, against how much more than usual the opponent followed the plan.
"""
import json
import numpy as np, pandas as pd, torch
from .rally_model import BOS, RallyGPT, V, evaluate

DIRS = np.array([1, 2, 3])


def load_model(path="data/rally_gpt.pt"):
    m = RallyGPT(); m.load_state_dict(torch.load(path, weights_only=True)); return m.eval()


def run(model, x, c, bs=16384):
    """Next-event probabilities and P(server wins) after the last token of each row."""
    P, W = [], []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            a, v = model(torch.from_numpy(x[i:i+bs]).long(), torch.from_numpy(c[i:i+bs]).long())
            P.append(torch.softmax(a[:, -1], -1).numpy()); W.append(torch.sigmoid(v[:, -1]).numpy())
    return np.concatenate(P), np.concatenate(W)


def decisions(model, d, idx, wrong=None):
    """wrong: optional map to a different player, for the wrong-plan control.
    One row per choice: what was played, what the plan said (specific and generic), and how the point ended."""
    out = []; X, C = d["x"][idx], d["c"][idx].astype(int)
    for t in range(0, X.shape[1]-1):
        tok = X[:, t+1].astype(int)
        serve, shot = (tok >= 1) & (tok <= 3), (tok >= 4) & (tok < 76) & ((tok-4) % 4 > 0)
        k = np.flatnonzero(serve | shot)
        if not len(k): break
        x, c, tk = X[k][:, :t+1], C[k], tok[k]; srv = t % 2 == 0
        first = np.where(tk <= 3, 1, tk - (tk-4) % 4 + 1)                       # token for direction 1 of the same shot type
        actual = np.where(tk <= 3, tk-1, (tk-4) % 4 - 1)
        P, before = run(model, x, c); win = lambda w: w if srv else 1-w
        opts = P[np.arange(len(k))[:, None], first[:, None] + np.arange(3)]; usual = opts/opts.sum(1, keepdims=True)
        blind = c.copy(); blind[:, 1 if srv else 0] = 0                          # hide the target
        val, views = {}, [("spec", c), ("gen", blind)]
        if wrong is not None:
            other = c.copy(); col = 1 if srv else 0; other[:, col] = wrong[c[:, col]]; views.append(("wrong", other))
        for name, cc in views:
            val[name] = np.column_stack([win(run(model, np.column_stack([x, first+j]), cc)[1]) for j in range(3)])
        sp, ge = val["spec"].argmax(1), val["gen"].argmax(1); r = np.arange(len(k))
        out.append(pd.DataFrame({"row": idx[k], "match": d["match"][idx[k]], "t": t, "serve": tk <= 3, "hitter_serves": srv, "target": c[:, 1 if srv else 0],
            "hitter": c[:, 0 if srv else 1], "kind": np.where(tk <= 3, -1, (tk-4)//4), "actual": actual, "spec": sp, "gen": ge, "usual_spec": usual[r, sp],
            "before": win(before), "won": d["won"][idx[k]] == srv, "ends": np.isin(X[k, min(t+2, X.shape[1]-1)], [76, 77, 78, 79]), **({"wrong": val["wrong"].argmax(1)} if wrong is not None else {}), **{f"v{j}": val["spec"][:, j] for j in range(3)}, **{f"g{j}": val["gen"][:, j] for j in range(3)}, **{f"u{j}": usual[:, j] for j in range(3)}}))
    q = pd.concat(out, ignore_index=True); q["extra"] = q.won - q.before
    return q


def cluster_ci(q, stat, n=1000, seed=0):
    """95% interval that resamples whole matches, because points within a match aren't independent."""
    g = q.groupby("match"); parts = stat.parts(q); keys, inv = np.unique(q.match, return_inverse=True)
    S = np.column_stack([np.bincount(inv, p, len(keys)) for p in parts]); rng = np.random.default_rng(seed)
    b = [stat.value(S[rng.integers(0, len(keys), len(keys))].sum(0)) for _ in range(n)]
    return {"value": float(stat.value(S.sum(0))), "low": float(np.percentile(b, 2.5)), "high": float(np.percentile(b, 97.5))}


class Gap:
    """Mean of `extra` in group A minus group B."""
    def __init__(self, a, b): self.a, self.b = a, b
    def parts(self, q): a, b = self.a(q).values.astype(float), self.b(q).values.astype(float); return [a*q.extra.values, a, b*q.extra.values, b]
    def value(self, s): return s[0]/s[1] - s[2]/s[3]


def shot_tests(q):
    q = q[q.target > 0]; res = {}
    for name, k in (("all", q.serve | ~q.serve), ("serves", q.serve), ("rally_shots", ~q.serve)):
        z = q[k]; dis = z[z.spec != z.gen]
        res[name] = {"choices": len(z), "followed_share": float((z.actual == z.spec).mean()),
            "followed_vs_not": cluster_ci(z, Gap(lambda f: f.actual == f.spec, lambda f: f.actual != f.spec)),
            "generic_followed_vs_not": cluster_ci(z, Gap(lambda f: f.actual == f.gen, lambda f: f.actual != f.gen)),
            "plans_disagree": len(dis), "specific_vs_generic_when_they_disagree": cluster_ci(dis, Gap(lambda f: f.actual == f.spec, lambda f: f.actual == f.gen))}
    return res


def match_test(q, odds, min_choices=60):
    """Did opponents who followed the plan more than usual beat the pre-match odds? odds: match -> (P(p1 wins), p1 won, p1 id name)."""
    q = q[q.target > 0].copy(); q["over"] = (q.actual == q.spec) - q.usual_spec
    g = q.groupby(["match", "side"]).agg(over=("over", "mean"), n=("over", "size")).reset_index()
    g = g[g.n >= min_choices].merge(odds, on=["match", "side"]); g["beat_odds"] = g.won - g.p
    z = (g.over - g.over.mean())/g.over.std(); rng = np.random.default_rng(0); ids = g.match.unique(); pos = {m: np.flatnonzero(g.match == m) for m in ids}
    slope = lambda i: np.polyfit(z.values[i], g.beat_odds.values[i], 1)[0]
    bs = [slope(np.concatenate([pos[m] for m in rng.choice(ids, len(ids))])) for _ in range(1000)]
    third = pd.qcut(g.over, 3, labels=["least", "middle", "most"])
    return {"player_matches": len(g), "matches": len(ids), "gain_per_sd": {"value": float(slope(np.arange(len(g)))), "low": float(np.percentile(bs, 2.5)), "high": float(np.percentile(bs, 97.5))},
            "thirds": [{"followed": t, "n": int((third == t).sum()), "won": float(g.won[third == t].mean()), "expected": float(g.p[third == t].mean())} for t in ("least", "middle", "most")]}


# ---------- readable plans ----------
SERVES = ["out wide", "into the body", "down the T"]
WING = {"Forehand": set("frvouljh"), "Backhand": set("bszpymik")}


def make_plans(q, d, names, hands, min_choices=300):
    """Average each option's value over real situations opponents faced against the target. Uses pre-July-2024 points only."""
    from .rally_model import KINDS
    v, g, u = (q[[f"{p}{j}" for j in range(3)]].values for p in "vgu")
    gain, base = v - (u*v).sum(1, keepdims=True), g - (u*g).sum(1, keepdims=True)   # gain over the usual mix of directions
    q = q.assign(**{f"s{j}": gain[:, j] for j in range(3)}, **{f"b{j}": base[:, j] for j in range(3)}, ad=d["c"][q.row, 7], second=d["c"][q.row, 6])
    wing = np.array([next((w for w, ks in WING.items() if k in ks), "") for k in KINDS] + [""])
    q["wing"] = wing[q.kind.values]; plans = {}
    for pid, z in q[q.target > 0].groupby("target"):
        name = names[pid-1]; left = hands.get(name) == "L"; tips = []
        side = ["their backhand", "the middle", "their forehand"] if left else ["their forehand", "the middle", "their backhand"]
        spots = [(f"{'Second' if s else 'First'} serve, {'ad' if a else 'deuce'} side", (z.serve) & (z.ad == a) & (z.second == s), SERVES, "Serve ") for s in (0, 1) for a in (0, 1)]
        spots += [(f"{w} rally shots", (~z.serve) & (z.wing == w), side, "Hit to ") for w in WING]
        for label, k, words, verb in spots:
            if k.sum() < min_choices: continue
            m = z.loc[k, ["s0", "s1", "s2"]].values.mean(0); b = z.loc[k, ["b0", "b1", "b2"]].values.mean(0); j = int(m.argmax())
            tips.append({"when": label, "do": verb + words[j], "gain": round(float(m[j])*100, 2), "generic_gain": round(float(b[j])*100, 2),
                         "special": bool(b.argmax() != j), "options": {w: round(float(x)*100, 2) for w, x in zip(words, m)}, "based_on": int(k.sum())})
        if tips: plans[name] = {"left_handed": left, "tips": sorted(tips, key=lambda t: -t["gain"])}
    return plans


def later_record(q, names):
    """For each target: how opponents' points went in later matches when they followed the plan and when they didn't."""
    q = q.assign(over=(q.actual == q.spec) - q.usual_spec, f=q.actual == q.spec); out = {}
    for pid, z in q[q.target > 0].groupby("target"):
        m = z.groupby("match").agg(over=("over", "mean"), beat=("target_lost", "first"), n=("over", "size")); m = m[m.n >= 60]
        if len(m) < 5: continue
        out[names[pid-1]] = {"matches": len(m), "losses": int(m.beat.sum()), "choices": len(z), "followed": round(float(z.f.mean()), 4),
            "extra_followed": round(float(z.extra[z.f].mean())*100, 2), "extra_not": round(float(z.extra[~z.f].mean())*100, 2),
            "plan_use_in_losses": round(float(m.over[m.beat].mean())*100, 2) if m.beat.any() else None, "plan_use_in_wins": round(float(m.over[~m.beat].mean())*100, 2) if (~m.beat).any() else None}
    return out


def simulate(model, ctx, n=1000, seed=0, prefix=()):
    """Play out n points shot by shot. Returns how often the server won and how long points lasted."""
    rng = np.random.default_rng(seed); x = np.tile(np.array([BOS, *prefix]), (n, 1)); done = np.zeros(n, bool); won = np.zeros(n, bool); length = np.zeros(n, int)
    c = np.asarray(ctx) if np.ndim(ctx) == 2 else np.tile(np.array(ctx), (n, 1))
    while not done.all() and x.shape[1] < 26:
        P, W = run(model, x, c); step = x.shape[1]-1
        if step == 0: P[:, 4:] = 0; P[:, 0] = 0                                   # a point starts with a serve
        else: P[:, :4] = 0; P[:, BOS] = 0
        if step != 1: P[:, 79] = 0                                                # double faults only right after the serve
        P /= P.sum(1, keepdims=True); nxt = (P.cumsum(1) > rng.random((n, 1))).argmax(1)
        end = (nxt >= 76) & ~done; last_server = step % 2 == 1
        won[end] = np.where(nxt[end] == 76, last_server, not last_server); length[end] = step; done |= end
        x = np.column_stack([x, np.where(done, 0, nxt)])
    left = ~done
    if left.any(): won[left] = rng.random(left.sum()) < W[left]; length[left] = x.shape[1]-1
    return {"points": n, "server_wins": float(won.mean()), "average_shots": float(length.mean())}


def main():
    import time
    from . import pregame
    from .rally_model import build
    from .shot_model import TRAIN_END, VAL_END
    M, P = pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet")
    d, names, ids = build(M, P); model = load_model(); rep = {}; t0 = time.time(); rng = np.random.default_rng(0)
    sp = d["split"]; te, va, tr = (np.flatnonzero(sp == i) for i in (2, 1, 0))
    rep["model"] = {"points": {"train": len(tr), "val": len(va), "test": len(te)}, "parameters": sum(p.numel() for p in model.parameters()),
                    "test": evaluate(model, d, te), "test_names_hidden": evaluate(model, d, te, True), "baselines": baselines(d, tr, te)}
    rep["model"]["direction"] = direction_accuracy(model, d, te)
    print(json.dumps(rep["model"], indent=1), round(time.time()-t0), flush=True)

    f = pd.read_parquet("data/win_features.parquet").query("checkpoint == 0").merge(pd.read_parquet("data/tour_features.parquet"), on="match_id")
    a = f[f.date < TRAIN_END]; fit = pregame.fit(a, a.y, pregame.CHAMPION_FEATURES); f["p"] = pregame.predict(fit, f); where = {m: i for i, m in enumerate(ids)}
    f["match"] = f.match_id.map(where); odds = pd.concat([pd.DataFrame({"match": f.match, "side": s, "p": f.p if s == 1 else 1-f.p, "won": f.y if s == 1 else 1-f.y}) for s in (1, 2)])
    p1won = M.p1_won.values; later = []
    for name, idx in (("validation", va), ("test", te)):
        q = decisions(model, d, idx); q["side"] = np.where(q.hitter_serves, d["svr"][q.row], 3-d["svr"][q.row]); q["target_lost"] = p1won[q.match] == (q.side == 1); later.append(q)
        rep[name] = {"shots": shot_tests(q), "matches": match_test(q, odds)}; print(name, json.dumps(rep[name], indent=1), round(time.time()-t0), flush=True)
    json.dump(rep, open("reports/scout.json", "w"), indent=2)
    # plans: up to 1,500 of the latest points each target played before July 2024
    order = tr[np.argsort(M.date.values[d["match"][tr]])[::-1]]; keep = []
    for j in (0, 1): t = pd.Series(d["c"][order, j]); keep.append(order[(t > 0) & (t.groupby(t).cumcount() < 750)])
    q = decisions(model, d, np.unique(np.concatenate(keep))); hands = {**dict(zip(M.p1, M.hand1)), **dict(zip(M.p2, M.hand2))}
    json.dump({"plan_data_ends": str(TRAIN_END.date()), "plans": make_plans(q, d, names, hands), "later": later_record(pd.concat(later), names)}, open("reports/scout_players.json", "w"), indent=1)
    print("done", round(time.time()-t0), flush=True)


def baselines(d, tr, te):
    """Lookup tables with no learning: next event from the last two events; point winner from last event and position."""
    def rows(idx):
        x = d["x"][idx].astype(int); prev = np.zeros_like(x); prev[:, 1:] = x[:, :-1]; y = np.zeros_like(x); y[:, :-1] = x[:, 1:]; ok = y > 0
        role = np.broadcast_to(np.arange(x.shape[1]) % 2, x.shape); sec = np.broadcast_to(d["c"][idx][:, 6:7], x.shape); w = np.broadcast_to(d["won"][idx][:, None], x.shape)
        return (x*V+prev)[ok], x[ok], role[ok], sec[ok], y[ok], w[ok]
    k, x, r, s, y, w = rows(tr); big = np.bincount(k*V+y, minlength=V**3).reshape(-1, V).astype(float); uni = np.bincount(x*V+y, minlength=V*V).reshape(-1, V).astype(float)+.1
    uni /= uni.sum(1, keepdims=True); kw = (x*2+r)*2+s; a, n = np.bincount(kw, w, V*4), np.bincount(kw, minlength=V*4)
    k, x, r, s, y, w = rows(te); p = (big[k, y] + 20*uni[x, y])/(big[k].sum(1)+20); pw = ((a+5*.6)/(n+5))[(x*2+r)*2+s]
    return {"next_event_loss": float(-np.log(p).mean()), "point_winner_loss": float(-np.where(w, np.log(pw), np.log(1-pw)).mean())}


def direction_accuracy(model, d, idx):
    """Same question as the earlier LSTM: which of three directions does the next rally shot go?"""
    from .rally_model import batches
    hit = n = 0
    with torch.no_grad():
        for _, x, c, _ in batches(d, idx, 4096, False):
            p = torch.softmax(model(x, c)[0][:, :-1], -1)[..., 4:76].reshape(len(x), x.shape[1]-1, 18, 4).sum(2)[..., 1:].argmax(-1)
            y = x[:, 1:]; ok = (y >= 4) & (y < 76) & ((y-4) % 4 > 0); hit += (p[ok] == (y[ok]-4) % 4 - 1).sum().item(); n += int(ok.sum())
    return {"accuracy": hit/n, "shots": n}


def wrong_players(M, names, seed=1):
    """Map each player to a random other player on the same tour with the same hand."""
    rng = np.random.default_rng(seed); tour = dict(zip(M.p1, M.tour)) | dict(zip(M.p2, M.tour)); hand = dict(zip(M.p1, M.hand1)) | dict(zip(M.p2, M.hand2))
    wrong = np.arange(len(names)+1)
    for _, i in pd.Series(range(1, len(names)+1)).groupby([tour[n] + str(hand[n]) for n in names]):
        v = rng.permutation(i.values); wrong[v] = np.roll(v, 1)
    return wrong


def controls():
    """Attempts to break the main result. Writes reports/scout_controls.json."""
    from .rally_model import build
    M, P = pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet")
    d, names, ids = build(M, P); model = load_model(); wrong = wrong_players(M, names); res = {}
    foll = lambda col: Gap(lambda f: f.actual == f[col], lambda f: f.actual != f[col]); versus = lambda x, y: Gap(lambda f: f.actual == f[x], lambda f: f.actual == f[y])
    for name, sp in (("validation", 1), ("test", 2)):
        q = decisions(model, d, np.flatnonzero(d["split"] == sp), wrong); q = q[q.target > 0]; r = q[~q.serve]; alive = r[~r.ends]
        after = r[["v0", "v1", "v2"]].values[np.arange(len(r)), r.actual] - r.before; f = (r.actual == r.spec).values
        res[name] = {"point_still_going": {"followed_vs_not": cluster_ci(alive, foll("spec"))}, "gap_the_model_predicted": float(after[f].mean()-after[~f].mean()),
            "wrong_plan_followed_vs_not": cluster_ci(r, foll("wrong")), "right_vs_wrong_when_they_disagree": {"choices": int((r.spec != r.wrong).sum()), **cluster_ci(r[r.spec != r.wrong], versus("spec", "wrong"))},
            "right_vs_wrong_serves": {"choices": int((q.serve & (q.spec != q.wrong)).sum()), **cluster_ci(q[q.serve & (q.spec != q.wrong)], versus("spec", "wrong"))}}
        print(name, json.dumps(res[name]), flush=True)
    te = np.random.default_rng(0).choice(np.flatnonzero(d["split"] == 2), 20000, replace=False); sim = simulate(model, d["c"][te].astype(int), len(te))
    res["simulated_vs_real"] = {"simulated": sim, "real": {"server_wins": float(d["won"][te].mean()), "average_shots": float((d["x"][te] > 0).sum(1).mean()-2)}}
    print(json.dumps(res["simulated_vs_real"])); json.dump(res, open("reports/scout_controls.json", "w"), indent=2)


if __name__ == "__main__":
    import sys
    controls() if "--controls" in sys.argv else main()
