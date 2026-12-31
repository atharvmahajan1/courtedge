# CourtEdge

An AI tennis scout. It writes a game plan for beating a player, then checks later matches to see whether opponents who followed it did better.

**[Live demo](https://atharvmahajan1.github.io/courtedge/)**

## Main result

A small transformer (421,234 parameters) was trained from scratch in PyTorch on 1,525,733 points from before July 2024. It learned to predict the next shot and who wins the point. Its game plans were then tested on 1,116 matches from July 2025 on.

| Test | Result | 95% range |
|---|---|---|
| Rally shots that followed the plan vs. didn't, points won per 100 beyond what the model expected | **+3.6** | 3.2 to 3.9 |
| This player's plan vs. a random player's plan, when they disagree | +0.6 | -0.3 to 1.5 |
| Winning the match beyond pre-match odds, per standard deviation of following the plan (percentage points) | +2.3 | -0.1 to 4.4 |

**What it means:** the plans go along with winning more points, but they are mostly good tennis against anyone (go crosscourt, stay out of the middle). There is no proof yet that they are specific to the player, or that they win whole matches.

| Transformer on later matches | Model | Lookup table |
|---|---|---|
| Next-event loss (lower is better) | 1.882 | 2.110 |
| Point-winner loss (lower is better) | 0.660 | 0.666 |
| Average shots per point, simulated vs. real | 4.5 | 4.7 (real) |
| Server wins the point, simulated vs. real | 61.0% | 60.5% (real) |

The plan rules, metrics and test period were fixed in code before the first results. The model was retrained once after a control check found a training bug (short points were over-weighted), and all tests were rerun.

## Earlier models

**Next-shot direction, PyTorch LSTM.** Trained on 1.36M rallies; tested on 696,511 shots.

| Model | Accuracy | Log loss |
|---|---|---|
| Most common direction | 36.2% | 1.096 |
| Lookup table on last two shots | 47.5% | 1.028 |
| LSTM | 48.2% | 1.019 |

**Win probability, LightGBM.** Brier score, lower is better. Limited to matches that link to full-tour results (test: July 2025 to about June 2026).

- A0 = ratings built from charted matches only, plus score stats
- A = A0 + full-tour ratings (Elo, surface Elo, serve/return form, recent form, head-to-head, rank, age)
- B = A + past shot profile
- C = B + shots from completed sets

| Checkpoint | Test matches | A0 | A | B | C |
|---|---|---|---|---|---|
| Pre-match | 862 | 0.1954 | 0.1823 | 0.1820 | n/a |
| After set 1 | 862 | 0.1073 | 0.1055 | 0.1059 | 0.1054 |
| After set 2 | 301 | 0.1895 | 0.1894 | 0.1886 | 0.1882 |

**Findings**
- Full-tour ratings clearly help before the match: Brier change -0.0131 (95% bootstrap interval -0.0195 to -0.0066), accuracy 70.1% to 72.6%. Logistic regression on the same features scores 0.1816 and 72.9%.
- After set 1 or 2 the gain is small and its interval includes zero.
- The five shot features add no reliable improvement at any checkpoint.
- After set 1, simply backing the set winner scores 0.1235.

## Dashboard

`dashboard/` is a static page: game plans for 165 players and how they held up, win probability for any two of 240 players, a next-shot predictor, player comparison, and every held-out prediction. Both models run in the browser; `test_model.js` checks the LSTM against PyTorch. The page uses a logistic regression on tour ratings only (72.2% accuracy, Brier 0.1821 on the same 862 matches). To put it on GitHub Pages, copy `index.html`, `model.js`, `data.json` and `scout.json` to the site.

## Database, API and agent

```
Postgres  <-  service.py (plain functions)  <-  FastAPI  /  LangGraph agent  /  MCP server
```

**Setup** (needs Docker, and `prepare` from the Run section done first)
```
cp .env.example .env            # then fill it in
set -a; source .env; set +a
docker compose up -d
python -m courtedge.load_db arch
uvicorn courtedge.api:app       # dashboard at http://localhost:8000, API docs at /docs
python -m courtedge.agent "How do I beat Swiatek?"
```

**Controlled experiments.** The agent finds weak spots, searches past notes, and trains a changed model. The comparison uses validation matches only; the test split is never loaded. Each new try raises the confidence it must reach (95%, 97.5%, 98.3%...), since repeated tries would otherwise win by luck. The agent has no approve tool. A person decides:
```
python -m courtedge.review                       # list experiments
python -m courtedge.review 3 approve "why"
```

**Safety.** The agent's SQL tool logs in as a separate user that can only SELECT from listed tables, with a 5-second limit. Approvals and `/ask` need the `X-Admin-Token` header. Every agent run is saved with its tool calls in `agent_runs`.

**MCP.** `python -m courtedge.mcp_server` offers the same twelve tools to MCP apps.

**Tests.** `tests/test_system.py` runs on made-up data in a separate database whose name ends in `_test`:
```
docker compose exec db createdb -U courtedge courtedge_test
export TEST_DATABASE_URL=${DATABASE_URL}_test
pytest
```
The agent tests use a scripted stand-in for the LLM, so they are free and repeatable.

## Limitations
- The data doesn't say where players stand, so an easy ball and a good choice can look alike. These are associations, not causes.
- Charted matches are not a random sample of the tour; big matches and top players are over-represented.
- Tour results stop around June 2026, so ratings need a newer results source before any live use.
- About a tenth of charted matches do not link to a tour result and are left out.
- The court side of each player is not modeled, only the charted direction codes.

## Run
```
pip install -r requirements.txt
git clone --depth 1 https://github.com/JeffSackmann/tennis_MatchChartingProject raw
git clone --depth 1 https://github.com/Aneeshers/tennis-sackmann-archive arch
export PYTHONPATH=src
python -m courtedge.prepare raw
python -m courtedge.shot_model --epochs 4
python -m courtedge.tour arch
python -m courtedge.win_model
python -m courtedge.rally_model       # about 15 minutes on 2 CPU cores
python -m courtedge.scout
python -m courtedge.scout --controls
python -m courtedge.export_dashboard arch
node dashboard/test_model.js
python -m http.server -d dashboard   # then open http://localhost:8000
pytest
```

## Data credit
Match Charting Project and tour results by Jeff Sackmann / Tennis Abstract (tour results via a public mirror), CC BY-NC-SA 4.0. Non-commercial use only. Data is not redistributed here.
