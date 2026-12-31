import numpy as np, torch
from courtedge.parse import parse_rally
from courtedge.rally_model import BOS, DOUBLE, UNFORCED, WIN, RallyGPT, ad_court, encode, losses


def test_encoding_agrees_with_the_score():
    assert encode(parse_rally("6*"), True) == [3, WIN]
    assert encode(parse_rally("6*"), False) is None            # chart says ace, score says the server lost
    assert encode(parse_rally("6b1w@"), True)[-1] == UNFORCED
    assert encode(parse_rally("4n"), False) == [1, DOUBLE]


def test_court_side():
    assert [ad_court(s) for s in ("0-0", "15-0", "40-40", "AD-40", "5-4")] == [0, 1, 0, 1, 1]


def test_model_cannot_see_the_future():
    torch.manual_seed(0); m = RallyGPT().eval(); c = torch.tensor([[1, 2, 0, 0, 0, 0, 0, 0]]); a = torch.tensor([[BOS, 1, 5, 9]]); b = torch.tensor([[BOS, 1, 5, 40]])
    with torch.no_grad(): assert torch.allclose(m(a, c)[0][:, :3], m(b, c)[0][:, :3], atol=1e-5)


def test_every_shot_counts_the_same_whatever_the_rally_length():
    x = lambda n: torch.tensor([[BOS] + [1]*n]*4); w = torch.ones(4)
    ce = lambda n: losses(torch.zeros(4, n+1, 81), torch.zeros(4, n+1), x(n), w, 100)[0].item()
    assert np.isclose(ce(8), 4*ce(2))
