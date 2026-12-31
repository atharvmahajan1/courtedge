"""Controlled experiments: the agent may propose and test; only a person can promote."""
import json
import numpy as np
from psycopg.types.json import Jsonb
from . import pregame
from .db import connect

COLS = ["p1_won"] + pregame.CONTEXT + list(pregame.DIFFS)


def load_split(conn, split):
    rows = conn.execute(f"SELECT match_id, {', '.join(COLS)} FROM match_features WHERE split = %s ORDER BY match_id", (split,)).fetchall()
    out = {c: np.array([r[c] for r in rows], float) for c in COLS}
    out["match_id"] = [r["match_id"] for r in rows]
    return out


def champion(conn):
    return conn.execute("SELECT id, params FROM model_versions WHERE is_champion").fetchone()


def save_predictions(conn, model_id, params):
    for split in ("val", "test"):  # stored for display and lookups; only val is ever used to choose a model
        d = load_split(conn, split)
        if d["match_id"]:
            with conn.cursor() as cur:
                cur.executemany("INSERT INTO predictions VALUES (%s, %s, %s)",
                                [(model_id, m, float(p)) for m, p in zip(d["match_id"], pregame.predict(params, d))])


def run_experiment(hypothesis, add=(), remove=()):
    """Train champion-plus-changes on train, compare with the champion on val. The test split is never loaded."""
    add, remove = [pregame.check_feature(f) for f in add], [pregame.check_feature(f) for f in remove]
    with connect() as conn:
        base = champion(conn); feats = [f for f in base["params"]["features"] if f not in remove]
        feats += [f for f in dict.fromkeys(add) if f not in feats]
        if feats == base["params"]["features"]:
            raise ValueError("That is the same feature list as the current model.")
        old = conn.execute("SELECT id FROM experiments WHERE base_model_id = %s AND features @> %s AND features <@ %s",
                           (base["id"], feats, feats)).fetchone()
        if old:
            raise ValueError(f"Already tested as experiment {old['id']}.")
        train, val = load_split(conn, "train"), load_split(conn, "val")
        params = pregame.fit(train, train["p1_won"], feats); y = val["p1_won"]
        e_old, e_new = (pregame.predict(base["params"], val) - y)**2, (pregame.predict(params, val) - y)**2
        # Every extra try is another chance to win by luck, so the required confidence rises: 95%, 97.5%, 98.3%...
        tries = conn.execute("SELECT count(*) AS n FROM experiments").fetchone()["n"] + 1
        alpha = .05 / tries; diff = e_new - e_old; rng = np.random.default_rng(0)
        means = np.concatenate([rng.choice(diff, (1000, len(diff))).mean(1) for _ in range(20)])
        low, high = np.percentile(means, [100*alpha/2, 100*(1-alpha/2)]); passed = bool(high < 0)
        row = conn.execute("""INSERT INTO experiments (hypothesis, base_model_id, features, n_val, brier_base, brier_new, change,
              change_low, change_high, confidence, passed, params) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
              (hypothesis, base["id"], feats, len(y), e_old.mean(), e_new.mean(), diff.mean(), low, high, 1-alpha, passed, Jsonb(params))).fetchone()
        res = {"experiment_id": row["id"], "added": add, "removed": remove, "validation_matches": len(y), "brier_current": round(float(e_old.mean()), 5),
               "brier_new": round(float(e_new.mean()), 5), "change": round(float(diff.mean()), 5), "interval": [round(float(low), 5), round(float(high), 5)],
               "confidence": round(1-alpha, 4), "passed": passed,
               "next_step": "Waiting for a person to approve or reject." if passed else "Did not clear the bar. Keep the current model."}
        conn.execute("INSERT INTO notes (source, title, body) VALUES ('experiment', %s, %s)",
                     (f"Experiment {row['id']}: {hypothesis}"[:200], json.dumps(res)))
        return res


def decide(experiment_id, approve, who, note=""):
    """Human decision. Approval needs a passing result against the model that is still live."""
    with connect() as conn:
        e = conn.execute("SELECT * FROM experiments WHERE id = %s FOR UPDATE", (experiment_id,)).fetchone()
        if not e: raise LookupError(f"No experiment {experiment_id}.")
        if e["status"] != "pending": raise ValueError(f"Experiment {experiment_id} is already {e['status']}.")
        model_id = None
        if approve:
            if not e["passed"]: raise ValueError("This experiment did not clear the bar, so it can't be promoted.")
            conn.execute("LOCK TABLE model_versions IN SHARE ROW EXCLUSIVE MODE")
            if champion(conn)["id"] != e["base_model_id"]: raise ValueError("The live model changed since this ran. Run it again.")
            conn.execute("UPDATE model_versions SET is_champion = false WHERE is_champion")
            model_id = conn.execute("INSERT INTO model_versions (experiment_id, params, is_champion) VALUES (%s, %s, true) RETURNING id",
                                    (experiment_id, Jsonb(e["params"]))).fetchone()["id"]
            save_predictions(conn, model_id, e["params"])
        conn.execute("UPDATE experiments SET status = %s, decided_by = %s, decided_at = now(), decision_note = %s WHERE id = %s",
                     ("approved" if approve else "rejected", who, note, experiment_id))
        return {"experiment_id": experiment_id, "status": "approved" if approve else "rejected", "live_model_id": model_id}


def weak_spots():
    """Validation error by slice. 'excess' compares actual error with what the model's own percentages imply,
    so a slice of coin-flip matches isn't mistaken for a slice the model gets wrong."""
    with connect() as conn:
        rows = conn.execute("""SELECT f.*, p.p1_prob, h.n1, h.n2 FROM match_features f JOIN predictions p USING (match_id)
            JOIN model_versions v ON v.id = p.model_id AND v.is_champion JOIN matches m ON m.id = f.match_id
            JOIN LATERAL (SELECT (SELECT matches_charted FROM players WHERE id = m.player1_id) n1,
                                 (SELECT matches_charted FROM players WHERE id = m.player2_id) n2) h ON true WHERE f.split = 'val'""").fetchall()
    p, y = (np.array([r[k] for r in rows], float) for k in ("p1_prob", "p1_won")); g = lambda k: np.array([r[k] for r in rows], float)
    fav = np.maximum(p, 1-p); err = (p-y)**2; expected = p*(1-p)
    hard = (g("clay") == 0) & (g("grass") == 0)
    slices = {"all": p >= 0, "hard": hard, "clay": g("clay") == 1, "grass": g("grass") == 1, "men": g("women") == 0, "women": g("women") == 1,
              "best of 5": g("best5") == 1, "close match (50-60%)": fav < .6, "clear favorite (80%+)": fav >= .8,
              "big age gap (8+ years)": np.abs(g("t_age")) >= 8, "met before": g("t_h2h") != 0, "first meeting or even": g("t_h2h") == 0}
    out = []
    for name, k in slices.items():
        if k.sum() >= 30:
            d = (err-expected)[k]
            out.append({"slice": name, "matches": int(k.sum()), "accuracy": round(float(((p > .5) == y)[k].mean()), 3), "brier": round(float(err[k].mean()), 4),
                        "excess": round(float(d.mean()), 4), "clearly_off": bool(d.mean() > 1.96*d.std()/np.sqrt(k.sum()))})
    return sorted(out, key=lambda r: -r["excess"])
