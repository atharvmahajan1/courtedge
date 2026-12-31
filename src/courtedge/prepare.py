"""Build data/matches.parquet and data/points.parquet from the raw charting repo."""
import sys
from .data import load_matches, load_points, add_results

if __name__ == "__main__":
    raw = sys.argv[1]
    points = load_points(raw)
    matches = add_results(load_matches(raw), points)
    matches.to_parquet("data/matches.parquet")
    points[points.match_id.isin(matches.match_id)].to_parquet("data/points.parquet")
    print(len(matches), "complete matches")
