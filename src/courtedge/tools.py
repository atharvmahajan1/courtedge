"""The agent's tools: thin, described wrappers over service.py. There is deliberately no approve tool."""
import json
from typing import Literal
from langchain_core.tools import tool
from . import experiments, service

MAX_EXPERIMENTS = 3  # per question, or per session over MCP
_dump = lambda x: json.dumps(x, default=str)


def make_tools():
    used = {"experiments": 0}

    @tool
    def find_players(query: str, tour: Literal["M", "W"] | None = None) -> str:
        """Find players by part of a name. Use this first when unsure of a full name."""
        return _dump(service.find_players(query, tour))

    @tool
    def player_profile(name: str) -> str:
        """Ratings, serve/return percentages and shot habits for one player."""
        return _dump(service.player_profile(name))

    @tool
    def predict_match(player1: str, player2: str, surface: Literal["Hard", "Clay", "Grass"] = "Hard", best_of: Literal[3, 5] = 3) -> str:
        """Win probability for a future or hypothetical match, with the factors behind it."""
        return _dump(service.predict_match(player1, player2, surface, best_of))

    @tool
    def past_match(player1: str, player2: str) -> str:
        """Recent charted matches between two players: who won, what the model said beforehand, and why."""
        return _dump(service.past_match(player1, player2))

    @tool
    def predict_next_shot(server: str, returner: str, shots: list[tuple[str, int]], surface: Literal["Hard", "Clay", "Grass"] = "Hard") -> str:
        """Chance of each direction for the next rally shot (PyTorch model). shots starts with the serve ["S", 4 wide | 5 body | 6 T];
        later shots are [letter, 1 | 2 middle | 3], where 1 is a right-hander's forehand side and a left-hander's backhand side, f forehand, b backhand, s backhand slice."""
        return _dump(service.predict_next_shot(server, returner, [list(s) for s in shots], surface))

    @tool
    def scout_player(name: str) -> str:
        """The saved plan for beating a player: best serve and shot directions by situation, whether each tip is special to this player,
        and how opponents' points went in later matches when they did and didn't follow it. Start here for "how do I beat X"."""
        return _dump(service.scout_player(name))

    @tool
    def compare_shots(server: str, returner: str, shots: list[tuple[str, int]] = [], next_shot: str = "f", surface: Literal["Hard", "Clay", "Grass"] = "Hard",
                      second_serve: bool = False, ad_court: bool = False) -> str:
        """Point-winning chance for each direction of the next shot. shots is the rally so far (same format as predict_next_shot); leave empty to compare serves."""
        return _dump(service.compare_shots(server, returner, [list(s) for s in shots], next_shot, surface, second_serve, ad_court))

    @tool
    def simulate_points(server: str, returner: str, surface: Literal["Hard", "Clay", "Grass"] = "Hard") -> str:
        """Play out 1,000 first-serve and 1,000 second-serve points shot by shot with the rally transformer."""
        return _dump(service.simulate_points(server, returner, surface))

    @tool
    def search_notes(query: str) -> str:
        """Search project notes and past experiment results. Check this before proposing an experiment."""
        return _dump(service.search_notes(query))

    @tool
    def run_sql(query: str) -> str:
        """Run one read-only Postgres SELECT (max 50 rows, 5 seconds). Tables: players(id,tour 'M'/'W',name,t_elo,serve_pts_won,return_pts_won,matches_charted),
        surface_ratings(player_id,surface,t_selo), head_to_head(player_id,opponent_id,wins), matches(id,played_on,event,surface,best_of,player1_id,player2_id,winner_id),
        points(match_id,point_no,sets1,sets2,games1,games2,score,server 1/2,first_serve,second_serve,won_by 1/2),
        validation_predictions(match_id,played_on,event,surface,best_of,tour,player1,player2,p1_prob,p1_won), experiments."""
        return _dump(service.run_sql(query))

    @tool
    def find_weak_spots() -> str:
        """Where the live model's percentages are off, by surface, tour, format and more. Positive 'excess' = worse than the model expects of itself."""
        return _dump(experiments.weak_spots())

    @tool
    def run_experiment(hypothesis: str, add_features: list[str] = [], remove_features: list[str] = []) -> str:
        """Train a new version with features added or removed and compare it with the live model on validation matches.
        Features: t_elo t_selo t_exp t_sr t_form t_h2h t_rank t_age c_elo c_selo p_winner p_unforced p_forehand p_long_rally p_ace, flags best5 women clay grass,
        or feature:flag such as t_sr:clay (that gap, on clay only). Say why you expect it to help. Limited to a few per run."""
        if used["experiments"] >= MAX_EXPERIMENTS:
            raise ValueError(f"Limit of {MAX_EXPERIMENTS} experiments reached. Summarize what you found.")
        result = experiments.run_experiment(hypothesis, add_features, remove_features)
        used["experiments"] += 1
        return _dump(result)

    return [find_players, player_profile, predict_match, past_match, predict_next_shot, scout_player, compare_shots, simulate_points, search_notes, run_sql, find_weak_spots, run_experiment]
