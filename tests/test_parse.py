from courtedge.parse import parse_rally, in_play


def test_serve_and_rally():
    r = parse_rally("6f29b1w@")
    assert [s.kind for s in r.shots] == ["S", "f", "b"]
    assert [s.direction for s in r.shots] == [6, 2, 1]
    assert r.shots[1].depth == 9 and r.ending == "@"


def test_ace_and_let():
    r = parse_rally("c4*")
    assert len(r.shots) == 1 and r.shots[0].direction == 4 and r.ending == "*"


def test_unparseable_points_are_none():
    for bad in ["S", "R", "", None, float("nan")]:
        assert parse_rally(bad) is None


def test_second_serve_used():
    r, second = in_play("6n", "5b3n@")
    assert second and r.shots[0].direction == 5
