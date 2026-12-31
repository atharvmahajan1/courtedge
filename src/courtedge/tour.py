"""Full-tour results -> pre-match ratings (Elo, surface Elo, serve/return form, rank)."""
import glob, math
from collections import defaultdict, deque
import numpy as np, pandas as pd

ROUND = {r: i for i, r in enumerate(["Q1", "Q2", "Q3", "R128", "R64", "R32", "R16", "RR", "QF", "SF", "BR", "F"])}
COLS = ["tourney_id", "surface", "tourney_level", "tourney_date", "round", "best_of", "score", "winner_name", "loser_name",
        "winner_rank_points", "loser_rank_points", "winner_age", "loser_age", "w_svpt", "w_1stWon", "w_2ndWon",
        "l_svpt", "l_1stWon", "l_2ndWon"]


def load(root):
    out = []
    for tour, pats in {"M": ["atp/atp_matches_[12]*.csv", "atp/atp_matches_qual_chall_*.csv"],
                       "W": ["wta/wta_matches_[12]*.csv", "wta/wta_matches_qual_itf_*.csv"]}.items():
        for pat in pats:
            for f in glob.glob(f"{root}/{pat}"):
                if int(f[-8:-4]) >= 1990:
                    out.append(pd.read_csv(f, usecols=COLS, low_memory=False).assign(tour=tour))
    d = pd.concat(out).dropna(subset=["winner_name", "loser_name", "tourney_date"])
    d["start"] = pd.to_datetime(d.tourney_date.astype(int).astype(str), format="%Y%m%d", errors="coerce")
    d["ro"] = d["round"].map(ROUND).fillna(3)
    d["walkover"] = d.score.astype(str).str.contains("W/O|DEF|nan", case=False)
    return d.dropna(subset=["start"]).sort_values(["start", "tourney_id", "ro"], kind="stable")


def ratings(d, return_state=False):
    """One row per match holding each side's numbers BEFORE that match was played."""
    elo, selo = defaultdict(lambda: 1500.), defaultdict(lambda: 1500.)
    n, ns = defaultdict(int), defaultdict(int)
    srv, ret = defaultdict(lambda: .60), defaultdict(lambda: .40)
    form, h2h = defaultdict(lambda: deque(maxlen=10)), defaultdict(int)
    rows = []
    for m in d.itertuples():
        w, l = (m.tour, m.winner_name), (m.tour, m.loser_name); sw, sl = w + (m.surface,), l + (m.surface,)
        snap = lambda p, s: (elo[p], selo[s] if ns[s] else elo[p], n[p], srv[p] + ret[p], np.mean(form[p]) if form[p] else 0.)
        rows.append((*snap(w, sw), *snap(l, sl), h2h[w, l] - h2h[l, w]))
        if m.walkover: continue
        ew = 1/(1+10**((elo[l]-elo[w])/400)); esw = 1/(1+10**((selo[sl]-selo[sw])/400))
        form[w].append(1-ew); form[l].append(ew-1)
        kw, kl = 250/(n[w]+5)**.4, 250/(n[l]+5)**.4; elo[w] += kw*(1-ew); elo[l] -= kl*(1-ew)
        kw, kl = 250/(ns[sw]+5)**.4, 250/(ns[sl]+5)**.4; selo[sw] += kw*(1-esw); selo[sl] -= kl*(1-esw)
        n[w] += 1; n[l] += 1; ns[sw] += 1; ns[sl] += 1; h2h[w, l] += 1
        if m.w_svpt > 20 and m.l_svpt > 20:
            a, b = (m.w_1stWon+m.w_2ndWon)/m.w_svpt, (m.l_1stWon+m.l_2ndWon)/m.l_svpt
            if 0 < a < 1 and 0 < b < 1:
                oa, ob = ret[l] - .40, ret[w] - .40  # adjust for opponent return strength
                srv[w] += .06*(a+oa-srv[w]); srv[l] += .06*(b+ob-srv[l])
                ret[l] += .06*(1-a+srv[w]-.60-ret[l]); ret[w] += .06*(1-b+srv[l]-.60-ret[w])
    c = [f"{s}_{x}" for s in "wl" for x in ("elo", "selo", "n", "sr", "form")] + ["h2h"]
    table = pd.concat([d.reset_index(drop=True), pd.DataFrame(rows, columns=c)], axis=1)
    state = dict(elo=elo, selo=selo, n=n, ns=ns, srv=srv, ret=ret, form=form, h2h=h2h)
    return (table, state) if return_state else table


def attach(matches, r):
    """Match charted games to tour rows by player pair and event start date (0-16 days earlier)."""
    r = r[["tour", "start", "winner_name", "loser_name", "winner_rank_points", "loser_rank_points", "winner_age",
           "loser_age", "h2h"] + [c for c in r if c[:2] in ("w_", "l_") and c.split("_")[1] in ("elo", "selo", "n", "sr", "form")]].copy()
    key = lambda a, b: ["|".join(sorted((x.lower(), y.lower()))) for x, y in zip(a, b)]
    r["key"] = key(r.winner_name, r.loser_name); m = matches.copy(); m["key"] = key(m.p1, m.p2)
    j = m.merge(r, on=["tour", "key"]); gap = (j.date - j.start).dt.days
    j = j[(gap >= 0) & (gap <= 16)].assign(gap=gap).sort_values("gap").drop_duplicates("match_id")
    p1w = j.p1.str.lower() == j.winner_name.str.lower(); sg = np.where(p1w, 1, -1)
    lp = lambda s: np.log(s.fillna(20).clip(lower=20))
    out = pd.DataFrame({"match_id": j.match_id, "agree": p1w == (j.p1_won == 1),
        "t_elo": sg*(j.w_elo-j.l_elo), "t_selo": sg*(j.w_selo-j.l_selo), "t_exp": sg*(np.log1p(j.w_n)-np.log1p(j.l_n)),
        "t_sr": sg*(j.w_sr-j.l_sr), "t_form": sg*(j.w_form-j.l_form), "t_h2h": sg*np.clip(j.h2h, -5, 5),
        "t_rank": sg*(lp(j.winner_rank_points)-lp(j.loser_rank_points)), "t_age": sg*(j.winner_age-j.loser_age).fillna(0)})
    return out


if __name__ == "__main__":
    import sys
    t = attach(pd.read_parquet("data/matches.parquet"), ratings(load(sys.argv[1])))
    t[t.agree].drop(columns="agree").to_parquet("data/tour_features.parquet")
    print(len(t), "charted matches linked to tour results")
