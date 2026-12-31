"""The served pre-match model: feature building, fitting, predicting, explaining."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DIFFS = {  # player 1 minus player 2
    "t_elo": "overall rating", "t_selo": "rating on this surface", "t_exp": "tour matches played", "t_sr": "serve and return strength",
    "t_form": "recent form", "t_h2h": "head to head", "t_rank": "ranking points", "t_age": "age",
    "c_elo": "rating from charted matches", "c_selo": "charted rating on this surface", "p_winner": "winner rate",
    "p_unforced": "unforced error rate", "p_forehand": "forehand share", "p_long_rally": "long rallies won", "p_ace": "ace rate"}
CONTEXT = ["best5", "women", "clay", "grass"]
CHAMPION_FEATURES = ["best5", "women", "t_elo", "t_selo", "t_exp", "t_sr", "t_form", "t_h2h", "t_rank", "t_age"]


def check_feature(f):
    """A feature is a DIFF, a CONTEXT flag, or DIFF:CONTEXT, e.g. t_sr:clay = serve/return gap, on clay only."""
    a, _, b = f.partition(":")
    if not ((f in DIFFS or f in CONTEXT) or (a in DIFFS and b in CONTEXT)):
        raise ValueError(f"Unknown feature {f!r}. Use one of {sorted(DIFFS)}, {CONTEXT}, or DIFF:CONTEXT such as t_sr:clay.")
    return f


def matrix(rows, feats):
    """rows: dict of column -> array (or number). Returns one column per feature."""
    def col(f):
        a, _, b = f.partition(":")
        return np.asarray(rows[a], float) * (np.asarray(rows[b], float) if b else 1)
    return np.column_stack([np.atleast_1d(col(f)) for f in feats])


def fit(rows, y, feats):
    X = matrix(rows, feats); sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=.1).fit(sc.transform(X), y)
    return {"features": list(feats), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def predict(params, rows):
    """P(player 1 wins), averaged over both player orders so swapping the players gives exactly 1 - p."""
    X = matrix(rows, params["features"]); sign = np.array([1 if f in CONTEXT else -1 for f in params["features"]])
    mean, scale, coef = (np.array(params[k]) for k in ("mean", "scale", "coef"))
    run = lambda Z: 1 / (1 + np.exp(-(((Z - mean) / scale) @ coef + params["intercept"])))
    return (run(X) + 1 - run(X * sign)) / 2


def explain(params, rows):
    """How hard each feature pushes toward player 1 (+) or player 2 (-), largest first."""
    X = matrix(rows, params["features"])[0]; out = []
    for f, x, c, s in zip(params["features"], X, params["coef"], params["scale"]):
        if f not in CONTEXT:
            a, _, b = f.partition(":")
            out.append({"factor": DIFFS[a] + (f" ({b})" if b else ""), "feature": f, "gap": round(float(x), 3), "push": round(float(c*x/s), 3)})
    return sorted(out, key=lambda r: -abs(r["push"]))
