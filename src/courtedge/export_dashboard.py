"""Write dashboard/data.json: player ratings, a browser-ready win model, LSTM weights, held-out results."""
import base64, json, sys
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import tour
from .shot_model import KINDS, N_PLAYERS, TRAIN_END, VAL_END, ShotLSTM, split_of
from .win_model import point_table, counts, shot_rates

FEATS = ["best5", "women", "t_elo", "t_selo", "t_exp", "t_sr", "t_form", "t_h2h", "t_rank", "t_age"]
SURFS = ["Hard", "Clay", "Grass"]
r4 = lambda x: round(float(x), 4)


def win_model():
    """Pre-match model, averaged over both player orders so A-vs-B and B-vs-A agree."""
    d = pd.read_parquet("data/win_features.parquet").query("checkpoint == 0").merge(
        pd.read_parquet("data/tour_features.parquet"), on="match_id")
    tr, te = d[d.date < TRAIN_END], d[d.date >= VAL_END].copy()
    sc = StandardScaler().fit(tr[FEATS]); lr = LogisticRegression(C=.1).fit(sc.transform(tr[FEATS]), tr.y)
    flip = te[FEATS].copy(); flip.iloc[:, 2:] *= -1
    te["p"] = (lr.predict_proba(sc.transform(te[FEATS]))[:, 1] + lr.predict_proba(sc.transform(flip))[:, 0]) / 2
    hit = (te.p > .5) == te.y
    return te, {"feats": FEATS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(),
                "b": float(lr.intercept_[0]), "test_brier": r4(((te.p-te.y)**2).mean()), "test_acc": r4(hit.mean()), "n": len(te)}


def main(arch):
    m, pts = pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet")
    table, st = tour.ratings(tour.load(arch), return_state=True)
    as_of = table.start.max()
    te, win = win_model()
    fav, hit = np.maximum(te.p, 1-te.p), ((te.p > .5) == te.y)
    bins = [.5, .6, .7, .8, .9, 1.001]
    cal = [{"lo": lo, "hi": min(hi, 1), "pred": r4(fav[k].mean()), "actual": r4(hit[k].mean()), "n": int(k.sum())}
           for lo, hi in zip(bins, bins[1:]) if (k := (fav >= lo) & (fav < hi)).any()]
    t2 = te.merge(m[["match_id", "p1", "p2", "Surface"]], on="match_id").sort_values("date", ascending=False)
    log = [[str(x.date.date()), x.match_id.split("-")[2].replace("_", " "), x.p1, x.p2, x.Surface, r4(x.p), int(x.y)] for x in t2.itertuples()]

    # players: active in the last year of results, with at least 8 charted matches; top 120 per tour by Elo
    recent = table[(table.start > as_of - pd.Timedelta(days=365)) & ~table.walkover]
    info = {}
    for x in recent.itertuples():
        info[x.tour, x.winner_name] = (x.winner_rank_points, x.winner_age)
        info[x.tour, x.loser_name] = (x.loser_rank_points, x.loser_age)
    # plain past-year percentages for display (srv/ret above are model inputs, not true percentages)
    ok = recent[(recent.w_svpt > 0) & (recent.l_svpt > 0)]
    tally = {}
    for x in ok.itertuples():
        w, l = x.w_1stWon + x.w_2ndWon, x.l_1stWon + x.l_2ndWon
        for key, v in (((x.tour, x.winner_name), (w, x.w_svpt, x.l_svpt-l, x.l_svpt)), ((x.tour, x.loser_name), (l, x.l_svpt, x.w_svpt-w, x.w_svpt))):
            tally[key] = np.add(tally.get(key, 0), v)
    trm = m[split_of(m.date) == 0]
    pid = {p: i+1 for i, p in enumerate(pd.concat([trm.p1, trm.p2]).value_counts().index[:N_PLAYERS])}
    ch = pd.concat([m[["match_id", "tour", c]].rename(columns={c: "p"}).assign(k=i) for i, c in enumerate(["p1", "p2"])])
    size = ch.groupby(["tour", "p"]).size()
    keep = sorted([p for p in info if size.get(p, 0) >= 8], key=lambda p: -st["elo"][p])
    keep = [p for t in "MW" for p in [q for q in keep if q[0] == t][:120]]
    ids = ch[pd.MultiIndex.from_frame(ch[["tour", "p"]]).isin(keep)]
    cache = {k: counts(v) for k, v in point_table(pts[pts.match_id.isin(ids.match_id)]).groupby("match_id")}
    tot = {}
    for x in ids.itertuples():
        tot[x.tour, x.p] = tot.get((x.tour, x.p), 0) + cache[x.match_id][x.k]
    hand = {(t, p): h for c in "12" for t, p, h in zip(m.tour, m[f"p{c}"], m[f"hand{c}"])}
    players = []
    for p in keep:
        rp, age = info[p]
        players.append({"t": p[0], "name": p[1], "elo": round(st["elo"][p]), "n": st["n"][p], "id": pid.get(p[1], 0), "left": hand.get(p) == "L",
            "selo": [round(st["selo"][p+(s,)] if st["ns"][p+(s,)] else st["elo"][p]) for s in SURFS],
            "srv": r4(st["srv"][p]), "ret": r4(st["ret"][p]), "form": r4(np.mean(st["form"][p]) if st["form"][p] else 0),
            "sp": r4(tally[p][0]/tally[p][1]) if p in tally and tally[p][1] >= 300 else None, "rpw": r4(tally[p][2]/tally[p][3]) if p in tally and tally[p][1] >= 300 else None,
            "rp": 20 if pd.isna(rp) else max(int(rp), 20), "age": 25 if pd.isna(age) else r4(age),
            "charted": int(size[p]), "shots": [r4(v) for v in shot_rates(tot[p])]})
    h2h = {f"{i}|{j}": [st["h2h"][a, b], st["h2h"][b, a]] for i, a in enumerate(keep) for j, b in enumerate(keep)
           if i < j and a[0] == b[0] and st["h2h"][a, b] + st["h2h"][b, a]}

    model = ShotLSTM(); model.load_state_dict(torch.load("data/shot_lstm.pt")); model.eval()
    blob, layout, off = [], {}, 0
    for k, v in model.state_dict().items():
        a = v.numpy().astype("<f4"); layout[k] = [off, list(a.shape)]; off += a.size; blob.append(a.ravel())
    checks = []  # reference outputs so the JavaScript version can be tested against PyTorch
    for seq, c in (([("S", 6, 0), ("b", 2, 3), ("f", 1, 0)], [1, 2, 1, 0, 0]), ([("S", 4, 0), ("f", 3, 2)], [5, 0, 0, 1, 1])):
        x = torch.zeros(1, 16, 3, dtype=torch.long)
        for i, (k, dr, dp) in enumerate(seq): x[0, i] = torch.tensor([KINDS.index(k), dr, dp])
        with torch.no_grad(): p = torch.softmax(model(x, torch.tensor([c + [0]]))[0, len(seq)-1], -1).tolist()
        checks.append({"seq": [[KINDS.index(k), dr, dp] for k, dr, dp in seq], "ctx": c, "p": p})
    out = {"as_of": str(as_of.date()), "win": win, "calibration": cal, "log": log, "players": players, "h2h": h2h,
           "lstm": {"kinds": KINDS, "layout": layout, "b64": base64.b64encode(np.concatenate(blob).tobytes()).decode(), "checks": checks},
           "win_report": json.load(open("reports/win_model.json")), "shot_report": json.load(open("reports/shot_model.json"))}
    json.dump(out, open("dashboard/data.json", "w"), separators=(",", ":"), default=lambda o: int(o))
    s = json.load(open("reports/scout_players.json")); shown = {p["name"] for p in players if p["name"] in s["plans"]}
    json.dump({"plan_data_ends": s["plan_data_ends"], "plans": {n: s["plans"][n] for n in sorted(shown)}, "later": {n: s["later"][n] for n in shown if n in s["later"]},
               "checks": json.load(open("reports/scout_controls.json")), "report": json.load(open("reports/scout.json"))}, open("dashboard/scout.json", "w"), separators=(",", ":"))
    print(len(shown), "game plans"); print(len(players), "players", len(log), "test matches", {k: win[k] for k in ("test_brier", "test_acc", "n")})
    print(cal); print([(p["name"], p["elo"], p["sp"], p["rpw"]) for p in players[:3] + players[120:123]]); print(checks)


if __name__ == "__main__":
    main(sys.argv[1])
