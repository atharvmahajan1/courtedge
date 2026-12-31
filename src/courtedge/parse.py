"""Decode Match Charting Project rally strings, e.g. "6f29b1w@".

serve digit 4/5/6 = wide/body/T, then one letter per shot, with an optional
direction digit (1/2/3) and an optional depth digit (7/8/9).
"""
from dataclasses import dataclass

SHOTS = set("fbrsvzopuylmhijktq")
FOREHANDS = set("frvoulhj")
BACKHANDS = set("bszpymik")
ERRORS = set("nwdxe")


@dataclass
class Shot:
    kind: str        # shot letter, or "S" for the serve
    direction: int   # serve 4-6, rally 1-3, 0 = not recorded
    depth: int = 0   # 7-9 on returns, 0 = not recorded


@dataclass
class Rally:
    shots: list
    ending: str      # "*" winner/ace, "#" forced error, "@" unforced, "" unknown


def parse_rally(code):
    """Return a Rally, or None if the string isn't a normal charted point."""
    if not isinstance(code, str):
        return None
    code = code.strip().lstrip("c")  # leading c = let serve
    if not code or code[0] not in "456":
        return None
    shots, ending = [Shot("S", int(code[0]))], ""
    for ch in code[1:]:
        if ch in SHOTS:
            shots.append(Shot(ch, 0))
        elif ch in "123" and len(shots) > 1 and shots[-1].direction == 0:
            shots[-1].direction = int(ch)
        elif ch in "789" and len(shots) > 1:
            shots[-1].depth = int(ch)
        elif ch in "*#@":
            ending = ch
    return Rally(shots, ending)


def in_play(first, second):
    """The rally actually played: second serve if there was one, else first."""
    second_used = isinstance(second, str) and second.strip() != ""
    return parse_rally(second if second_used else first), second_used
