"""Database, API, experiment and agent tests on made-up data. Needs an empty TEST_DATABASE_URL whose name ends in _test."""
import json, os
import numpy as np, psycopg, pytest
from langchain_core.messages import AIMessage
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

URL = os.environ.get("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL.split("?")[0].endswith("_test"), reason="TEST_DATABASE_URL not set")


@pytest.fixture()
def db(monkeypatch):
    from courtedge import db as d, pregame
    from courtedge.experiments import load_split, save_predictions
    host, pw = URL.split("@")[-1], os.environ.get("READER_PASSWORD", "devpass")  # roles are shared across databases, so keep the same password
    monkeypatch.setenv("DATABASE_URL", URL); monkeypatch.setenv("READER_DATABASE_URL", f"postgresql://{d.READER}:{pw}@{host}"); monkeypatch.setenv("ADMIN_TOKEN", "secret")
    d.close_pools()
    with psycopg.connect(URL, row_factory=dict_row) as c:
        c.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public; GRANT USAGE ON SCHEMA public TO PUBLIC"); d.create_schema(c, pw)
        for i, n in enumerate(["Ana Alpha", "Bea Beta", "Cam Gamma"], 1):
            c.execute("""INSERT INTO players VALUES (%s,'M',%s,0,true,'2026-01-01',%s,3,1,0,5,25,1500,.16,.16,.5,.5,.05,30,.65,.4)""", (i, n, 1600-50*i))
            for s in ("Hard", "Clay", "Grass"): c.execute("INSERT INTO surface_ratings VALUES (%s,%s,%s,1500)", (i, s, 1600-50*i))
        rng = np.random.default_rng(1); n = 3000; z = {k: rng.normal(size=n) for k in pregame.DIFFS}; ctx = {k: rng.integers(0, 2, n) for k in pregame.CONTEXT}
        y = (rng.random(n) < 1/(1+np.exp(-(z["t_elo"] + 1.2*z["p_ace"])))).astype(int)  # p_ace truly matters, and the first model lacks it
        for i in range(n):
            sp = "train" if i < 1800 else "val" if i < 2500 else "test"
            c.execute("INSERT INTO matches VALUES (%s,'2025-01-01','Test Open','Hard',3,1,2,%s)", (f"m{i}", 1 if y[i] else 2))
            c.execute(f"INSERT INTO match_features (match_id, split, p1_won, {', '.join([*ctx, *z])}) VALUES (%s,%s,%s{',%s'*19})", (f"m{i}", sp, int(y[i]), *(int(v[i]) for v in ctx.values()), *(float(v[i]) for v in z.values())))
        t = load_split(c, "train"); p = pregame.fit(t, t["p1_won"], pregame.CHAMPION_FEATURES)
        c.execute("INSERT INTO model_versions (params, is_champion) VALUES (%s, true)", (Jsonb(p),)); save_predictions(c, 1, p)
        c.execute("INSERT INTO notes (source, title, body) VALUES ('t.md', 'Clay notes', 'Serving matters less on clay courts.')")
    yield
    d.close_pools()


def test_swapping_players_flips_the_odds(db):
    from courtedge.service import predict_match
    a, b = predict_match("Ana Alpha", "Bea Beta"), predict_match("Bea Beta", "Ana Alpha")
    assert a["player1_win_prob"] == pytest.approx(b["player2_win_prob"], abs=1e-4) and a["player1_win_prob"] > .5


def test_approval_loop(db):
    from courtedge.experiments import champion, decide, run_experiment
    from courtedge.db import connect
    bad = run_experiment("noise", ["p_forehand"]); good = run_experiment("aces matter", ["p_ace"])
    assert not bad["passed"] and good["passed"] and good["confidence"] > bad["confidence"]
    with pytest.raises(ValueError, match="did not clear"): decide(bad["experiment_id"], True, "me")
    with pytest.raises(ValueError, match="Already tested"): run_experiment("again", ["p_ace"])
    with connect() as c: assert champion(c)["id"] == 1  # passing alone changes nothing
    assert decide(good["experiment_id"], True, "me")["live_model_id"] == 2
    with connect() as c: assert champion(c)["id"] == 2 and c.execute("SELECT count(*) AS n FROM model_versions WHERE is_champion").fetchone()["n"] == 1
    with pytest.raises(ValueError, match="already approved"): decide(good["experiment_id"], False, "me")


def test_experiments_never_load_the_test_split(db, monkeypatch):
    from courtedge import experiments as x
    seen, real = [], x.load_split
    monkeypatch.setattr(x, "load_split", lambda c, s: seen.append(s) or real(c, s)); x.run_experiment("h", ["p_ace"])
    assert seen == ["train", "val"]


def test_agent_sql_is_locked_down(db):
    from courtedge.service import run_sql
    assert run_sql("SELECT count(*) AS n FROM players")["rows"] == [{"n": 3}]
    assert run_sql("SELECT count(*) AS n FROM validation_predictions")["rows"] == [{"n": 700}]
    for q in ["DROP TABLE notes", "SELECT 1; DELETE FROM notes", "SELECT * FROM predictions", "SELECT * FROM match_features", "WITH x AS (UPDATE players SET name='x' RETURNING 1) SELECT * FROM x"]:
        with pytest.raises(ValueError): run_sql(q)


def test_api(db):
    from fastapi.testclient import TestClient
    from courtedge.api import app
    c = TestClient(app)
    assert c.get("/health").json() == {"ok": True, "live_model_id": 1}
    assert c.post("/predict", json={"player1": "Ana Alpha", "player2": "Bea Beta"}).status_code == 200
    assert c.post("/predict", json={"player1": "Ana Alpha", "player2": "Nobody"}).status_code == 404
    assert c.post("/predict", json={"player1": "Ana Alpha", "player2": "Ana Alpha"}).status_code == 422
    assert c.post("/predict", json={"player1": "Ana Alpha", "player2": "Bea Beta", "surface": "Ice"}).status_code == 422
    from courtedge.experiments import run_experiment
    run_experiment("aces matter", ["p_ace"]); body = {"approve": True, "decided_by": "me"}
    assert c.post("/experiments/1/decision", json=body).status_code == 401
    assert c.post("/ask", json={"question": "hello there"}).status_code == 401
    assert c.post("/experiments/1/decision", json=body, headers={"X-Admin-Token": "secret"}).json()["status"] == "approved"
    assert c.get("/health").json()["live_model_id"] == 2


class ScriptedLLM:
    """Stands in for the real LLM: plays back fixed tool calls so the graph can be tested for free."""
    def __init__(self, *turns): self.turns = list(turns)
    def bind_tools(self, tools): self.tools = [t.name for t in tools]; return self
    def invoke(self, messages):
        t = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        return AIMessage(t) if isinstance(t, str) else AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"{n}{len(messages)}{i}"} for i, (n, a) in enumerate(t)])


def test_agent_runs_tools_and_saves_a_trace(db):
    from courtedge.agent import ask
    llm = ScriptedLLM([("find_weak_spots", {})], [("search_notes", {"query": "clay serving"})], [("run_experiment", {"hypothesis": "aces", "add_features": ["p_ace"]})], "Experiment 1 passed. Please review it.")
    r = ask("How can we improve?", llm)
    assert [s["tool"] for s in r["steps"]] == ["find_weak_spots", "search_notes", "run_experiment"] and "Clay notes" in r["steps"][1]["output"]
    assert json.loads(r["steps"][2]["output"])["passed"] and not any("approve" in t or "decide" in t for t in llm.tools)


def test_agent_limits_and_bad_input(db):
    from courtedge.agent import ask
    ideas = [("run_experiment", {"hypothesis": "h", "add_features": [f]}) for f in ("p_ace", "p_winner", "p_forehand", "c_elo")]
    r = ask("Try everything", ScriptedLLM(*[[i] for i in ideas], "done")); assert "Limit of 3" in r["steps"][3]["output"]
    r = ask("Bad feature", ScriptedLLM([("run_experiment", {"hypothesis": "h", "add_features": ["magic"]})], "sorry")); assert "Unknown feature" in r["steps"][0]["output"]
    assert "ran out of steps" in ask("Loop forever", ScriptedLLM([("find_players", {"query": "a"})]))["answer"]


def test_scout_sides_and_validation(db):
    from courtedge import service
    from courtedge.db import connect
    with connect() as c:
        c.execute("UPDATE players SET left_handed = true WHERE id = 2")
        c.execute("INSERT INTO game_plans VALUES (2, '2024-07-01', %s, NULL)", (Jsonb([{"when": "x", "do": "y"}]),))
    assert service.scout_player("Bea Beta")["tips"][0]["do"] == "y"
    with pytest.raises(LookupError, match="No plan"): service.scout_player("Ana Alpha")
    assert service._sides({"left_handed": True})[0] == "to_backhand_side"
    with pytest.raises(ValueError): service.compare_shots("Ana Alpha", "Ana Alpha")
    r = service.compare_shots("Ana Alpha", "Bea Beta"); assert set(r["win_chance"]) == {"wide", "body", "T"} and all(0 < v < 1 for v in r["win_chance"].values())
    s = service.simulate_points("Ana Alpha", "Bea Beta", points=200); assert 0 < s["first_serve_in_points"]["server_wins"] < 1
