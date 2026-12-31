"""Create the tables and load everything. Usage: python -m courtedge.load_db arch [--reset]"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd, psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from . import pregame, tour
from .db import create_schema
from .experiments import load_split, save_predictions
from .shot_model import N_PLAYERS, TRAIN_END, VAL_END, split_of
from .win_model import build, shot_rates

PAST = {"p_winner": "winner_rate", "p_unforced": "unforced_rate", "p_forehand": "fh_share", "p_long_rally": "long_rally_win", "p_ace": "ace_rate"}


def copy(conn, table, cols, rows):
    clean = lambda v: None if v is None or v is pd.NA or (isinstance(v, float) and v != v) else v.item() if isinstance(v, np.generic) else v
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for r in rows: cp.write_row([clean(v) for v in r])


def load(conn, arch):
    m, pts = pd.read_parquet("data/matches.parquet"), pd.read_parquet("data/points.parquet")
    feats, ch = build(m, pts, return_state=True)
    table, st = tour.ratings(tour.load(arch), return_state=True)
    tf = tour.attach(m, table); tf = tf[tf.agree].drop(columns="agree")

    # latest known facts per player, and past-year serve/return percentages
    side = lambda s, o: pd.DataFrame({"tour": table.tour, "name": table[f"{s}_name"], "start": table.start, "rp": table[f"{s}_rank_points"], "age": table[f"{s}_age"],
        "sv": table[f"{s[0]}_svpt"], "sw": table[f"{s[0]}_1stWon"]+table[f"{s[0]}_2ndWon"], "rv": table[f"{o[0]}_svpt"], "rl": table[f"{o[0]}_1stWon"]+table[f"{o[0]}_2ndWon"]})
    long = pd.concat([side("winner", "loser"), side("loser", "winner")]).sort_values("start", kind="stable")
    last = long.groupby(["tour", "name"])[["start", "rp", "age"]].last()
    yr = long[(long.start > long.start.max() - pd.Timedelta(days=365)) & (long.sv > 0) & (long.rv > 0)].groupby(["tour", "name"])[["sv", "sw", "rv", "rl"]].sum()

    tr = m[split_of(m.date) == 0]
    emb = {p: i+1 for i, p in enumerate(pd.concat([tr.p1, tr.p2]).value_counts().index[:N_PLAYERS])}
    n_ch = pd.concat([m[["tour", "p1"]].rename(columns={"p1": "p"}), m[["tour", "p2"]].rename(columns={"p2": "p"})]).value_counts()
    hand = {(t, p): h for c in "12" for t, p, h in zip(m.tour, m[f"p{c}"], m[f"hand{c}"])}
    pid, players, surf = {}, [], []
    for i, (key, n) in enumerate(sorted(n_ch.items()), 1):
        pid[key] = i; ok = key in last.index; L = last.loc[key] if ok else None; y = yr.loc[key] if key in yr.index and yr.loc[key].sv >= 300 else None
        players.append([i, *key, emb.get(key[1], 0), ok, L.start.date() if ok else None] + ([st["elo"][key], np.log1p(st["n"][key]), st["srv"][key]+st["ret"][key],
            float(np.mean(st["form"][key])) if st["form"][key] else 0., np.log(max(L.rp, 20) if L.rp == L.rp else 20), L.age if L.age == L.age else 25.] if ok else [None]*6)
            + [ch["elo"][key], *shot_rates(ch["hist"][key]), n, None if y is None else y.sw/y.sv, None if y is None else 1-y.rl/y.rv, hand.get(key) == "L"])
        for s in ("Hard", "Clay", "Grass"):
            k = key + (s,); surf.append([i, s, st["selo"][k] if st["ns"][k] else st["elo"][key], ch["selo"][k]])
    copy(conn, "players", ["id", "tour", "name", "shot_model_id", "has_ratings", "last_event", "t_elo", "t_exp", "t_sr", "t_form", "t_rank", "t_age", "c_elo",
         *PAST, "matches_charted", "serve_pts_won", "return_pts_won", "left_handed"], players)
    copy(conn, "surface_ratings", ["player_id", "surface", "t_selo", "c_selo"], surf)
    copy(conn, "head_to_head", ["player_id", "opponent_id", "wins"], [[pid[a], pid[b], w] for (a, b), w in st["h2h"].items() if w and a in pid and b in pid])
    copy(conn, "matches", ["id", "played_on", "event", "surface", "best_of", "player1_id", "player2_id", "winner_id"],
         [[x.match_id, x.date.date(), x.match_id.split("-")[2].replace("_", " "), x.Surface, x.best_of, pid[x.tour, x.p1], pid[x.tour, x.p2], pid[x.tour, x.p1 if x.p1_won else x.p2]] for x in m.itertuples()])
    ints = lambda s: s.astype("Int64").astype(object)
    copy(conn, "points", ["match_id", "point_no", "sets1", "sets2", "games1", "games2", "score", "server", "first_serve", "second_serve", "won_by"],
         zip(pts.match_id, *(ints(pts[c]) for c in ["Pt", "Set1", "Set2", "Gm1", "Gm2"]), pts.Pts, ints(pts.Svr), pts["1st"], pts["2nd"], ints(pts.PtWinner)))

    f = feats[feats.checkpoint == 0].merge(tf, on="match_id").merge(m[["match_id", "Surface"]], on="match_id")
    f = f.rename(columns={"elo": "c_elo", "surf_elo": "c_selo", "y": "p1_won", **{f"past_{v}": k for k, v in PAST.items()}})
    f["split"] = np.array(["train", "val", "test"])[split_of(f.date)]; f["clay"] = (f.Surface == "Clay").astype(int); f["grass"] = (f.Surface == "Grass").astype(int)
    cols = ["match_id", "split", "p1_won", *pregame.CONTEXT, *pregame.DIFFS]; copy(conn, "match_features", cols, f[cols].itertuples(index=False))
    g = json.loads(Path("reports/scout_players.json").read_text()); name_id = {k[1]: i for k, i in pid.items()}
    copy(conn, "game_plans", ["player_id", "data_ends", "tips", "later_record"], [[name_id[n], g["plan_data_ends"], json.dumps(p["tips"]), json.dumps(g["later"].get(n))] for n, p in g["plans"].items() if n in name_id])
    for p in sorted(Path("docs/notes").glob("*.md")):
        title, _, body = p.read_text().partition("\n"); conn.execute("INSERT INTO notes (source, title, body) VALUES (%s,%s,%s)", (p.name, title.lstrip("# "), body.strip()))
    first_model(conn)


def first_model(conn):
    d = load_split(conn, "train"); params = pregame.fit(d, d["p1_won"], pregame.CHAMPION_FEATURES)
    mid = conn.execute("INSERT INTO model_versions (params, is_champion) VALUES (%s, true) RETURNING id", (Jsonb(params),)).fetchone()["id"]
    save_predictions(conn, mid, params)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("arch"); a.add_argument("--reset", action="store_true", help="delete existing CourtEdge tables first"); a = a.parse_args()
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as c:
        if a.reset:
            c.execute("DROP VIEW IF EXISTS validation_predictions; DROP TABLE IF EXISTS agent_runs, game_plans, notes, predictions, experiments, model_versions, match_features, points, matches, head_to_head, surface_ratings, players CASCADE")
        create_schema(c, os.environ["READER_PASSWORD"]); load(c, a.arch)
        for t in ("players", "matches", "points", "match_features", "predictions", "notes"): print(t, c.execute(f"SELECT count(*) AS n FROM {t}").fetchone()["n"])
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as c: c.execute("ANALYZE")
