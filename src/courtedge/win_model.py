"""Win probability at three checkpoints, with an ablation over shot-level features.

A0 = ratings from charted matches + score | A = A0 + full-tour ratings | B = A + each player's PAST shot profile | C = B + shots from completed sets
"""
import json
from collections import defaultdict
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .parse import in_play, FOREHANDS
from .shot_model import TRAIN_END, VAL_END

SHOT = ["winner_rate", "unforced_rate", "fh_share", "long_rally_win", "ace_rate"]


def point_table(points):
    rows = []
    for a, b, svr, won in zip(points["1st"], points["2nd"], points.Svr, points.PtWinner):
        r, second = in_play(a, b)
        if r is None:
            rows.append((0,) * 9); continue
        n = len(r.shots); last = svr if n % 2 == 1 else 3 - svr  # who hit the final shot
        ground = r.shots[1:]
        fh = [0, 0, 0]; tot = [0, 0, 0]
        for i, s in enumerate(ground):
            h = 3 - svr if i % 2 == 0 else svr
            tot[h] += 1; fh[h] += s.kind in FOREHANDS
        rows.append((1, last if r.ending == "*" else 0, last if r.ending == "@" else 0, int(n >= 7),
                     svr if (n == 1 and r.ending == "*") else 0, fh[1], fh[2], tot[1], tot[2]))
    cols = ["ok", "win_by", "ue_by", "long", "ace_by", "fh1", "fh2", "sh1", "sh2"]
    return pd.concat([points.reset_index(drop=True), pd.DataFrame(rows, columns=cols)], axis=1)


def counts(p):
    """Raw per-player totals [player1, player2] from a block of points; order is fixed."""
    out = []
    for k in (1, 2):
        sv = p.Svr == k; w = p.PtWinner == k
        out.append(np.array([p.ok.sum(), (p.win_by == k).sum(), (p.ue_by == k).sum(), p[f"fh{k}"].sum(),
                             p[f"sh{k}"].sum(), (p.long & w).sum(), p.long.sum(), (p.ace_by == k).sum(),
                             (sv & (p.ok == 1)).sum(), (sv & w).sum(), sv.sum(), w.sum(), len(p)], float))
    return out


PRIOR = np.array([100, 16, 16, 130, 250, 15, 30, 3, 50], float)  # shrinks small samples to tour-average


def shot_rates(c):
    c = c[:9] + PRIOR
    return np.array([c[1]/c[0], c[2]/c[0], c[3]/c[4], c[5]/c[6], c[7]/c[8]])


def build(matches, points, return_state=False):
    pt = point_table(points)
    pt["set_no"] = (pt.Set1 + pt.Set2).astype(int)
    groups = dict(tuple(pt.groupby("match_id")))
    elo, selo, hist, seen = defaultdict(lambda: 1500.), defaultdict(lambda: 1500.), defaultdict(lambda: np.zeros(13)), defaultdict(int)
    rows = []
    for _, day in matches.sort_values(["date", "match_id"]).groupby("date"):
        updates = []
        for m in day.itertuples():  # features only use matches from earlier dates
            g = groups[m.match_id]; a, b = (m.tour, m.p1), (m.tour, m.p2)
            sa, sb = a + (m.Surface,), b + (m.Surface,)
            past = shot_rates(hist[a]) - shot_rates(hist[b])
            base = dict(match_id=m.match_id, date=m.date, y=m.p1_won, best5=int(m.best_of == 5), women=int(m.tour == "W"),
                        elo=elo[a]-elo[b], surf_elo=selo[sa]-selo[sb], exp_diff=np.log1p(seen[a])-np.log1p(seen[b]),
                        **{f"past_{n}": v for n, v in zip(SHOT, past)})
            for cp in (0, 1, 2):
                done = g[g.set_no < cp]
                if g.set_no.max() < cp: break  # match already over
                r = dict(base, checkpoint=cp, set_diff=0, srv_diff=0., pts_diff=0., **{f"now_{n}": 0. for n in SHOT})
                if cp:
                    nxt = g[g.set_no == cp].iloc[0]; c1, c2 = counts(done)
                    r["set_diff"] = nxt.Set1 - nxt.Set2
                    r["srv_diff"] = c1[9]/max(c1[10], 1) - c2[9]/max(c2[10], 1)
                    r["pts_diff"] = (c1[11]-c2[11])/len(done)
                    r.update({f"now_{n}": v for n, v in zip(SHOT, shot_rates(c1)-shot_rates(c2))})
                rows.append(r)
            updates.append((m, a, b, sa, sb, counts(g)))
        for m, a, b, sa, sb, (c1, c2) in updates:
            for table, i, j in ((elo, a, b), (selo, sa, sb)):
                e = 1/(1+10**((table[j]-table[i])/400)); ki, kj = (250/(seen[x]+5)**.4 for x in (a, b))
                table[i] += ki*(m.p1_won-e); table[j] -= kj*(m.p1_won-e)
            hist[a] = hist[a]*.97 + c1; hist[b] = hist[b]*.97 + c2; seen[a] += 1; seen[b] += 1
    if return_state:
        return pd.DataFrame(rows), dict(elo=elo, selo=selo, hist=hist)
    return pd.DataFrame(rows)


def main():
    d = build(pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet"))
    d.to_parquet("data/win_features.parquet")
    d = d.merge(pd.read_parquet("data/tour_features.parquet"), on="match_id")  # only matches with tour ratings
    A0 = ["best5", "women", "elo", "surf_elo", "exp_diff", "set_diff", "srv_diff", "pts_diff"]
    A = A0 + ["t_elo", "t_selo", "t_exp", "t_sr", "t_form", "t_h2h", "t_rank", "t_age"]
    B = A + [f"past_{n}" for n in SHOT]; C = B + [f"now_{n}" for n in SHOT]
    rng = np.random.default_rng(0); res = {}
    for cp, name in enumerate(["pre_match", "after_set_1", "after_set_2"]):
        x = d[d.checkpoint == cp]; tr, va, te = x[x.date < TRAIN_END], x[(x.date >= TRAIN_END) & (x.date < VAL_END)], x[x.date >= VAL_END]
        y = te.y.values; ll = lambda p: -(y*np.log(p)+(1-y)*np.log(1-p)); P = {"constant": np.full(len(y), tr.y.mean())}
        for tag, f in (("A0", A0), ("A", A), ("B", B), ("C", C)):
            if tag == "C" and cp == 0: continue
            P[f"logreg_{tag}"] = make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(tr[f], tr.y).predict_proba(te[f])[:, 1]
            g = lgb.LGBMClassifier(n_estimators=1000, learning_rate=.02, num_leaves=8, min_child_samples=100, subsample=.8,
                                   subsample_freq=1, colsample_bytree=.8, reg_lambda=5, random_state=0, n_jobs=2, verbose=-1)
            g.fit(tr[f], tr.y, eval_set=[(va[f], va.y)], eval_metric="logloss", callbacks=[lgb.early_stopping(50, verbose=False)])
            P[f"lgbm_{tag}"] = g.predict_proba(te[f])[:, 1]
        if cp == 1:  # naive rule: whoever took set 1 wins, at the training-set rate
            rate = ((tr.set_diff > 0) == tr.y).mean(); P["set1_winner_rule"] = np.where(te.set_diff > 0, rate, 1-rate)
        res[name] = {"n_train": len(tr), "n_test": len(te), "models": {k: {"brier": float(((p-y)**2).mean()),
                     "log_loss": float(ll(p).mean()), "acc": float(((p > .5) == y).mean())} for k, p in P.items()}}
        top = "C" if cp else "B"
        for kind in ("logreg", "lgbm"):
            for new, old in (("A", "A0"), (top, "A")):
                diff = (P[f"{kind}_{new}"]-y)**2 - (P[f"{kind}_{old}"]-y)**2
                bs = rng.choice(diff, (4000, len(diff))).mean(1)
                res[name][f"brier_change_{kind}_{new}_vs_{old}"] = [float(diff.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]
    json.dump(res, open("reports/win_model.json", "w"), indent=2); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
