"""HTTP API. Run: uvicorn courtedge.api:app --reload   Docs: http://localhost:8000/docs"""
import hmac, os
from typing import Literal
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import experiments, service
from .db import connect

app = FastAPI(title="CourtEdge", description="Tennis win probabilities, next-shot predictions and model experiments.")
Surface = Literal["Hard", "Clay", "Grass"]


class MatchIn(BaseModel):
    player1: str = Field(min_length=2, max_length=80)
    player2: str = Field(min_length=2, max_length=80)
    surface: Surface = "Hard"
    best_of: Literal[3, 5] = 3


class RallyIn(BaseModel):
    server: str = Field(min_length=2, max_length=80)
    returner: str = Field(min_length=2, max_length=80)
    shots: list[tuple[str, int]] = Field(min_length=1, max_length=16, examples=[[["S", 6], ["b", 2]]])
    surface: Surface = "Hard"
    second_serve: bool = False


class CompareIn(RallyIn):
    shots: list[tuple[str, int]] = Field([], max_length=20)
    next_shot: str = Field("f", max_length=1)
    ad_court: bool = False


class DecisionIn(BaseModel):
    approve: bool
    decided_by: str = Field(min_length=1, max_length=80)
    note: str = Field("", max_length=500)


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def admin(x_admin_token: str = Header("")):
    """Guards approvals, and /ask because each question costs money."""
    want = os.environ.get("ADMIN_TOKEN", "")
    if not want: raise HTTPException(503, "Set ADMIN_TOKEN on the server to use this.")
    if not hmac.compare_digest(x_admin_token.encode(), want.encode()): raise HTTPException(401, "Wrong or missing X-Admin-Token header.")


@app.exception_handler(LookupError)
def not_found(_: Request, e: LookupError): return JSONResponse({"detail": str(e.args[0]) if e.args else "Not found."}, 404)


@app.exception_handler(ValueError)
def bad_input(_: Request, e: ValueError): return JSONResponse({"detail": str(e)}, 422)


@app.get("/health")
def health():
    with connect() as c: return {"ok": True, "live_model_id": experiments.champion(c)["id"]}


@app.get("/players")
def players(q: str = Query("", max_length=80), tour: Literal["M", "W"] | None = None, limit: int = Query(20, ge=1, le=100)):
    return service.find_players(q, tour, limit)


@app.get("/players/{name}")
def player(name: str): return service.player_profile(name)


@app.post("/predict")
def predict(b: MatchIn): return service.predict_match(b.player1, b.player2, b.surface, b.best_of)


@app.post("/next-shot")
def next_shot(b: RallyIn): return service.predict_next_shot(b.server, b.returner, [list(s) for s in b.shots], b.surface, b.second_serve)


@app.get("/matches")
def matches(player1: str, player2: str, limit: int = Query(3, ge=1, le=20)): return service.past_match(player1, player2, limit)


@app.get("/scout/{name}")
def scout(name: str): return service.scout_player(name)


@app.post("/compare-shots")
def compare_shots(b: CompareIn): return service.compare_shots(b.server, b.returner, [list(s) for s in b.shots], b.next_shot, b.surface, b.second_serve, b.ad_court)


@app.get("/simulate")
def simulate(server: str, returner: str, surface: Surface = "Hard", points: int = Query(1000, ge=100, le=5000)): return service.simulate_points(server, returner, surface, points)


@app.get("/weak-spots")
def weak_spots(): return experiments.weak_spots()


@app.get("/experiments")
def list_experiments():
    with connect() as c:
        return c.execute("""SELECT id, created_at, hypothesis, features, n_val, brier_base, brier_new, change, change_low, change_high, confidence,
            passed, status, decided_by, decided_at, decision_note FROM experiments ORDER BY id DESC LIMIT 100""").fetchall()


@app.post("/experiments/{experiment_id}/decision", dependencies=[Depends(admin)])
def decide(experiment_id: int, b: DecisionIn): return experiments.decide(experiment_id, b.approve, b.decided_by, b.note)


@app.post("/ask", dependencies=[Depends(admin)])
def ask(b: QuestionIn):
    from .agent import ask as run
    try: return run(b.question)
    except RuntimeError as e: raise HTTPException(503, str(e)) from None


app.mount("/", StaticFiles(directory=service.ROOT / "dashboard", html=True), name="dashboard")
