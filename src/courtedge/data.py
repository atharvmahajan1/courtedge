"""Load raw charting CSVs into clean match and point tables."""
from pathlib import Path
import pandas as pd

SURFACES = {"Hard", "Clay", "Grass"}
COLS = ["match_id", "Pt", "Set1", "Set2", "Gm1", "Gm2", "Pts", "Svr", "1st", "2nd", "PtWinner"]


def load_matches(raw):
    m = pd.concat([pd.read_csv(p, on_bad_lines="skip", dtype=str)
                   for p in sorted(Path(raw).glob("charting-?-matches.csv"))])
    m = m.rename(columns={"Player 1": "p1", "Player 2": "p2", "Best of": "best_of", "Pl 1 hand": "hand1", "Pl 2 hand": "hand2"})
    m = m[m.Surface.isin(SURFACES) & m.best_of.isin(["3", "5"])].drop_duplicates("match_id")
    m["date"] = pd.to_datetime(m.Date, format="%Y%m%d", errors="coerce")
    m["best_of"] = m.best_of.astype(int)
    m["hand1"], m["hand2"] = m.hand1.str.strip(), m.hand2.str.strip()
    m["tour"] = m.match_id.str.split("-").str[1]
    return m.dropna(subset=["date", "p1", "p2"])[
        ["match_id", "date", "tour", "p1", "p2", "hand1", "hand2", "Surface", "best_of"]]


def load_points(raw):
    p = pd.concat([pd.read_csv(f, usecols=COLS, on_bad_lines="skip", dtype=str)
                   for f in sorted(Path(raw).glob("charting-?-points-*.csv"))])
    for c in ["Pt", "Set1", "Set2", "Gm1", "Gm2", "Svr", "PtWinner"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["Pt", "Set1", "Set2", "Svr", "PtWinner"])
    p = p[p.Svr.isin([1, 2]) & p.PtWinner.isin([1, 2])]
    return p.drop_duplicates(["match_id", "Pt"]).sort_values(["match_id", "Pt"], ignore_index=True)


def add_results(matches, points):
    """Derive the winner from the last point; drop unfinished/partial charts."""
    last = points.groupby("match_id").tail(1).set_index("match_id")
    first = points.groupby("match_id").Pt.min()
    m = matches.set_index("match_id").join(last[["Set1", "Set2", "PtWinner"]], how="inner")
    m["first_pt"] = first
    s1 = m.Set1 + (m.PtWinner == 1)
    s2 = m.Set2 + (m.PtWinner == 2)
    need = m.best_of // 2 + 1
    done = (m.first_pt == 1) & (s1.where(m.PtWinner == 1, s2) == need)
    m["p1_won"] = (m.PtWinner == 1).astype(int)
    return m[done].drop(columns=["Set1", "Set2", "PtWinner", "first_pt"]).reset_index()
