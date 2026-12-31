"""Everything CourtEdge can do, as plain functions. The API, the agent and the MCP server all call these."""
import functools
from pathlib import Path
import psycopg
from . import pregame
from .db import connect, connect_reader
from .experiments import champion

ROOT = Path(__file__).resolve().parents[2]
PSTATE = ["t_elo", "t_exp", "t_sr", "t_form", "t_rank", "t_age", "c_elo", "p_winner", "p_unforced", "p_forehand", "p_long_rally", "p_ace"]


def _like(q): return "%" + q.lower().replace("\\", r"\\").replace("%", r"\%").replace("_", r"\_") + "%"


def find_players(query, tour=None, limit=10):
    with connect() as c:
        return c.execute("""SELECT name, tour, round(t_elo) AS rating, matches_charted, last_event, has_ratings FROM players
            WHERE lower(name) LIKE %s AND (%s::text IS NULL OR tour = %s) ORDER BY t_elo DESC NULLS LAST LIMIT %s""", (_like(query), tour, tour, limit)).fetchall()


def _player(c, name, tour=None):
    rows = c.execute("SELECT * FROM players WHERE lower(name) = lower(%s) AND (%s::text IS NULL OR tour = %s)", (name, tour, tour)).fetchall()
    if not rows:
        rows = c.execute("SELECT * FROM players WHERE lower(name) LIKE %s AND (%s::text IS NULL OR tour = %s) LIMIT 6", (_like(name), tour, tour)).fetchall()
    if not rows: raise LookupError(f"No player matches {name!r}.")
    if len(rows) > 1: raise LookupError(f"{name!r} could be: {', '.join(r['name'] for r in rows)}. Use the full name.")
    return rows[0]


def player_profile(name, tour=None):
    with connect() as c:
        p = _player(c, name, tour)
        s = c.execute("SELECT surface, round(t_selo) AS rating FROM surface_ratings WHERE player_id = %s ORDER BY surface", (p["id"],)).fetchall()
        return {"name": p["name"], "tour": p["tour"], "rating": p["t_elo"] and round(p["t_elo"]), "surface_ratings": {r["surface"]: r["rating"] for r in s},
                "last_event": p["last_event"], "matches_charted": p["matches_charted"], "serve_points_won": p["serve_pts_won"], "return_points_won": p["return_pts_won"],
                "winner_rate": p["p_winner"], "unforced_error_rate": p["p_unforced"], "forehand_share": p["p_forehand"], "long_rallies_won": p["p_long_rally"], "ace_rate": p["p_ace"]}


def predict_match(player1, player2, surface="Hard", best_of=3):
    surface = surface.capitalize()
    if surface not in ("Hard", "Clay", "Grass"): raise ValueError("Surface must be Hard, Clay or Grass.")
    if best_of not in (3, 5): raise ValueError("best_of must be 3 or 5.")
    with connect() as c:
        a, b = _player(c, player1), _player(c, player2)
        if a["id"] == b["id"]: raise ValueError("Pick two different players.")
        if a["tour"] != b["tour"]: raise ValueError("Both players must be on the same tour.")
        if a["tour"] == "W" and best_of == 5: raise ValueError("Women's matches are best of 3.")
        for p in (a, b):
            if not p["has_ratings"]: raise ValueError(f"{p['name']} has no tour results, so there is no rating to use.")
        s = {r["player_id"]: r for r in c.execute("SELECT * FROM surface_ratings WHERE surface = %s AND player_id = ANY(%s)", (surface, [a["id"], b["id"]]))}
        h = {r["player_id"]: r["wins"] for r in c.execute("SELECT player_id, wins FROM head_to_head WHERE (player_id, opponent_id) IN ((%s,%s),(%s,%s))",
                                                          (a["id"], b["id"], b["id"], a["id"]))}
        m = champion(c)
        as_of = c.execute("SELECT max(last_event) AS d FROM players").fetchone()["d"]
    rows = {k: a[k]-b[k] for k in PSTATE}
    rows.update({k: s[a["id"]][k]-s[b["id"]][k] for k in ("t_selo", "c_selo")})
    wa, wb = h.get(a["id"], 0), h.get(b["id"], 0)
    rows.update(t_h2h=max(-5, min(5, wa-wb)), best5=int(best_of == 5), women=int(a["tour"] == "W"), clay=int(surface == "Clay"), grass=int(surface == "Grass"))
    p = float(pregame.predict(m["params"], rows)[0])
    return {"player1": a["name"], "player2": b["name"], "surface": surface, "best_of": best_of, "player1_win_prob": round(p, 4), "player2_win_prob": round(1-p, 4),
            "head_to_head": [wa, wb], "why": pregame.explain(m["params"], rows)[:5], "model_id": m["id"], "ratings_through": as_of}


def past_match(player1, player2, limit=3):
    """Charted matches between two players, with what the model said beforehand and why."""
    with connect() as c:
        a, b = _player(c, player1), _player(c, player2); m = champion(c)
        rows = c.execute("""SELECT m.id, m.played_on, m.event, m.surface, m.best_of, p1.name AS player1, p2.name AS player2, w.name AS winner, p.p1_prob, f.*
            FROM matches m JOIN players p1 ON p1.id = m.player1_id JOIN players p2 ON p2.id = m.player2_id JOIN players w ON w.id = m.winner_id
            LEFT JOIN match_features f ON f.match_id = m.id LEFT JOIN predictions p ON p.match_id = m.id AND p.model_id = %s
            WHERE (m.player1_id, m.player2_id) IN ((%s,%s),(%s,%s)) ORDER BY m.played_on DESC LIMIT %s""", (m["id"], a["id"], b["id"], b["id"], a["id"], limit)).fetchall()
    out = []
    for r in rows:
        d = {k: r[k] for k in ("id", "played_on", "event", "surface", "best_of", "player1", "player2", "winner")}
        if r["p1_prob"] is None: d["prediction"] = "None stored: this match was used for training or has no linked tour result."
        else:
            pick = r["player1"] if r["p1_prob"] > .5 else r["player2"]
            d.update(player1_win_prob=round(r["p1_prob"], 4), pick=pick, correct=pick == r["winner"], why=pregame.explain(m["params"], r)[:5])
        out.append(d)
    return out


def search_notes(query, limit=5):
    """Ranked full-text search over project notes and past experiments (the retrieval half of RAG)."""
    with connect() as c:
        return c.execute("""WITH q AS (SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS q FROM unnest(to_tsvector('english', %s)))
            SELECT source, title, left(body, 1500) AS body, round(ts_rank_cd(words, q)::numeric, 3)::float AS score
            FROM notes, q WHERE words @@ q ORDER BY score DESC, id DESC LIMIT %s""", (query, limit)).fetchall()


def run_sql(query, limit=50):
    """One read-only SELECT, run under a login that can't write or see held-out test predictions."""
    if not query.strip().rstrip(";").lower().startswith(("select", "with")): raise ValueError("Only SELECT queries are allowed.")
    try:
        with connect_reader() as c, c.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = '5s'")  # set on every call, so an earlier query can't have changed it
            cur.execute(query.encode(), prepare=True)  # prepared mode refuses several statements in one string
            rows = cur.fetchmany(limit + 1)
    except psycopg.Error as e:
        raise ValueError(f"Query failed: {str(e).strip()}") from None
    return {"rows": rows[:limit], "truncated": len(rows) > limit}


def _sides(opponent):
    """Charted directions 1, 2, 3 are fixed court thirds, so which wing they reach depends on the opponent's hand."""
    return ["to_backhand_side", "middle", "to_forehand_side"] if opponent["left_handed"] else ["to_forehand_side", "middle", "to_backhand_side"]


@functools.lru_cache(1)
def _shot_net():
    import torch
    from .shot_model import ShotLSTM
    m = ShotLSTM(); m.load_state_dict(torch.load(ROOT / "data/shot_lstm.pt", weights_only=True)); return m.eval()


def predict_next_shot(server, returner, shots, surface="Hard", second_serve=False):
    """shots: [[letter, direction], ...] starting with the serve, e.g. [["S", 6], ["b", 2]]."""
    import torch
    from .shot_model import KID, MAX_LEN, SURF
    if not 1 <= len(shots) <= MAX_LEN: raise ValueError(f"Give 1 to {MAX_LEN} shots.")
    if shots[0][0] != "S" or shots[0][1] not in (4, 5, 6): raise ValueError('The first shot must be a serve: ["S", 4 wide / 5 body / 6 T].')
    for k, d in shots[1:]:
        if k not in KID or k in ("S", "<pad>") or d not in (0, 1, 2, 3): raise ValueError(f"Bad shot {[k, d]}: use a shot letter such as f or b, and direction 1-3.")
    if surface.capitalize() not in SURF: raise ValueError("Surface must be Hard, Clay or Grass.")
    with connect() as c: s, r = _player(c, server), _player(c, returner)
    x = torch.zeros(1, MAX_LEN, 3, dtype=torch.long)
    for i, (k, d) in enumerate(shots): x[0, i] = torch.tensor([KID[k], d, 0])
    ctx = torch.tensor([[s["shot_model_id"], r["shot_model_id"], SURF[surface.capitalize()], int(s["tour"] == "W"), int(second_serve), 0]])
    with torch.no_grad(): p = torch.softmax(_shot_net()(x, ctx)[0, len(shots)-1], -1).tolist()
    h, o = (r, s) if len(shots) % 2 else (s, r)
    return {"hitter": h["name"], **{w: round(v, 4) for w, v in zip(_sides(o), p)}}


# ---------- the scout (RallyGPT) ----------
CAUTION = ("Plans use matches before July 2024 and show what goes along with winning points, not proof of cause. In tests, a random player's plan "
           "worked about as well, so this is mostly general good tennis. Tips marked special differ from the usual advice but are not proven.")


@functools.lru_cache(1)
def _rally_gpt():
    from .scout import load_model
    return load_model(ROOT / "data/rally_gpt.pt")


def scout_player(name, tour=None):
    """The saved game plan for beating a player, and how it went in later matches."""
    with connect() as c:
        p = _player(c, name, tour); g = c.execute("SELECT * FROM game_plans WHERE player_id = %s", (p["id"],)).fetchone()
    if not g: raise LookupError(f"No plan for {p['name']}: too few charted points before July 2024.")
    return {"player": p["name"], "left_handed": p["left_handed"], "plan_data_ends": g["data_ends"], "tips": g["tips"], "later_matches": g["later_record"], "caution": CAUTION}


def _context(c, server, returner, surface, second, ad):
    from .shot_model import SURF
    if surface.capitalize() not in SURF: raise ValueError("Surface must be Hard, Clay or Grass.")
    s, r = _player(c, server), _player(c, returner)
    if s["id"] == r["id"] or s["tour"] != r["tour"]: raise ValueError("Pick two different players on the same tour.")
    return s, r, [s["shot_model_id"], r["shot_model_id"], int(s["left_handed"]), int(r["left_handed"]), SURF[surface.capitalize()], int(s["tour"] == "W"), int(second), int(ad)]


def simulate_points(server, returner, surface="Hard", points=1000):
    """Play out points between two players, shot by shot."""
    from .scout import simulate
    points = max(100, min(int(points), 5000)); out = {}
    with connect() as c:
        for second in (0, 1):
            s, r, ctx = _context(c, server, returner, surface, second, 0); both = [ctx if i % 2 else ctx[:7] + [1] for i in range(points)]
            res = simulate(_rally_gpt(), both, points); out["second_serve_points" if second else "first_serve_in_points"] = {k: round(v, 3) for k, v in res.items()}
    unknown = [p["name"] for p in (s, r) if not p["shot_model_id"]]
    return {"server": s["name"], "returner": r["name"], "surface": surface.capitalize(), **out, **({"warning": f"The model doesn't know {', '.join(unknown)}, so it used a typical player."} if unknown else {})}


def compare_shots(server, returner, shots=(), next_shot="f", surface="Hard", second_serve=False, ad_court=False):
    """The hitter's chance of winning the point for each direction of their next shot. shots = rally so far, [] to compare serves."""
    import numpy as np
    from .rally_model import BOS, K, serve_token, shot_token
    from .scout import run
    if len(shots) > 20: raise ValueError("Give at most 20 shots.")
    if shots and (shots[0][0] != "S" or shots[0][1] not in (4, 5, 6)): raise ValueError('The first shot must be a serve: ["S", 4 wide / 5 body / 6 T].')
    for k, d in list(shots)[1:]:
        if k not in K or d not in (0, 1, 2, 3): raise ValueError(f"Bad shot {[k, d]}.")
    if shots and next_shot not in K: raise ValueError(f"next_shot must be one of {sorted(K)}.")
    with connect() as c: s, r, ctx = _context(c, server, returner, surface, second_serve, ad_court)
    past = [BOS] + ([serve_token(shots[0][1])] if shots else []) + [shot_token(k, d) for k, d in list(shots)[1:]]
    options = [serve_token(d) for d in (4, 5, 6)] if not shots else [shot_token(next_shot, d) for d in (1, 2, 3)]
    _, w = run(_rally_gpt(), np.array([past + [o] for o in options]), np.array([ctx]*3)); serving = len(shots) % 2 == 0
    h, o = (s, r) if serving else (r, s); words = ["wide", "body", "T"] if not shots else _sides(o)
    return {"hitter": h["name"], "win_chance": {k: round(float(v if serving else 1-v), 4) for k, v in zip(words, w)}}
