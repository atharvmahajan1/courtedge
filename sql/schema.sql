-- CourtEdge database. Every index here is a B-tree unless marked GIN (an inverted index: word -> rows).
CREATE TABLE players (
  id            integer PRIMARY KEY,
  tour          char(1) NOT NULL CHECK (tour IN ('M', 'W')),
  name          text    NOT NULL,
  shot_model_id integer NOT NULL DEFAULT 0,      -- row in the PyTorch player embedding, 0 = unknown
  has_ratings   boolean NOT NULL,                -- false when the player never appears in tour results
  last_event    date,
  t_elo real, t_exp real, t_sr real, t_form real, t_rank real, t_age real,   -- current model inputs
  c_elo real, p_winner real, p_unforced real, p_forehand real, p_long_rally real, p_ace real,
  matches_charted integer NOT NULL,
  serve_pts_won real, return_pts_won real,       -- plain past-year percentages, for display
  left_handed boolean NOT NULL DEFAULT false,
  UNIQUE (tour, name)
);
CREATE INDEX players_name_lower ON players (lower(name) text_pattern_ops);

CREATE TABLE surface_ratings (
  player_id integer NOT NULL REFERENCES players(id) ON DELETE CASCADE,
  surface   text    NOT NULL CHECK (surface IN ('Hard', 'Clay', 'Grass')),
  t_selo real NOT NULL, c_selo real NOT NULL,
  PRIMARY KEY (player_id, surface)
);

CREATE TABLE head_to_head (                      -- one row per direction, so a lookup never needs an OR
  player_id integer NOT NULL REFERENCES players(id) ON DELETE CASCADE,
  opponent_id integer NOT NULL REFERENCES players(id) ON DELETE CASCADE,
  wins integer NOT NULL,
  PRIMARY KEY (player_id, opponent_id)
);

CREATE TABLE matches (
  id        text PRIMARY KEY,
  played_on date NOT NULL,
  event     text NOT NULL,
  surface   text NOT NULL,
  best_of   smallint NOT NULL,
  player1_id integer NOT NULL REFERENCES players(id),
  player2_id integer NOT NULL REFERENCES players(id),
  winner_id  integer NOT NULL REFERENCES players(id),
  CHECK (winner_id IN (player1_id, player2_id))
);
CREATE INDEX matches_p1 ON matches (player1_id, played_on DESC);
CREATE INDEX matches_p2 ON matches (player2_id, played_on DESC);
CREATE INDEX matches_date ON matches (played_on);

CREATE TABLE points (
  match_id text NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
  point_no integer NOT NULL,
  sets1 smallint NOT NULL, sets2 smallint NOT NULL, games1 smallint, games2 smallint,
  score text, server smallint NOT NULL, first_serve text, second_serve text, won_by smallint NOT NULL,
  PRIMARY KEY (match_id, point_no)
);

-- Pre-match model inputs. split is fixed by date: train, val (experiments), test (final check only).
CREATE TABLE match_features (
  match_id text PRIMARY KEY REFERENCES matches(id) ON DELETE CASCADE,
  split text NOT NULL CHECK (split IN ('train', 'val', 'test')),
  p1_won smallint NOT NULL,
  best5 real NOT NULL, women real NOT NULL, clay real NOT NULL, grass real NOT NULL,
  t_elo real NOT NULL, t_selo real NOT NULL, t_exp real NOT NULL, t_sr real NOT NULL, t_form real NOT NULL,
  t_h2h real NOT NULL, t_rank real NOT NULL, t_age real NOT NULL, c_elo real NOT NULL, c_selo real NOT NULL,
  p_winner real NOT NULL, p_unforced real NOT NULL, p_forehand real NOT NULL, p_long_rally real NOT NULL, p_ace real NOT NULL
);
CREATE INDEX match_features_split ON match_features (split);

CREATE TABLE experiments (
  id serial PRIMARY KEY,
  created_at timestamptz NOT NULL DEFAULT now(),
  hypothesis text NOT NULL,
  base_model_id integer NOT NULL,
  features text[] NOT NULL,
  n_val integer NOT NULL,
  brier_base real NOT NULL, brier_new real NOT NULL,
  change real NOT NULL, change_low real NOT NULL, change_high real NOT NULL,
  confidence real NOT NULL,                      -- rises with every experiment, see experiments.py
  passed boolean NOT NULL,
  status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
  params jsonb NOT NULL,
  decided_by text, decided_at timestamptz, decision_note text
);

CREATE TABLE model_versions (
  id serial PRIMARY KEY,
  created_at timestamptz NOT NULL DEFAULT now(),
  experiment_id integer REFERENCES experiments(id),
  params jsonb NOT NULL,
  is_champion boolean NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX one_champion ON model_versions (is_champion) WHERE is_champion;  -- the database enforces "only one"
ALTER TABLE experiments ADD FOREIGN KEY (base_model_id) REFERENCES model_versions(id);

CREATE TABLE predictions (
  model_id integer NOT NULL REFERENCES model_versions(id),
  match_id text NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
  p1_prob real NOT NULL CHECK (p1_prob BETWEEN 0 AND 1),
  PRIMARY KEY (model_id, match_id)
);

CREATE TABLE notes (
  id serial PRIMARY KEY,
  source text NOT NULL, title text NOT NULL, body text NOT NULL,
  words tsvector GENERATED ALWAYS AS (setweight(to_tsvector('english', title), 'A') || to_tsvector('english', body)) STORED,
  UNIQUE (source, title)
);
CREATE INDEX notes_words ON notes USING gin (words);

-- Written by scout.py from points before data_ends; later_record comes only from matches after it.
CREATE TABLE game_plans (
  player_id integer PRIMARY KEY REFERENCES players(id) ON DELETE CASCADE,
  data_ends date NOT NULL, tips jsonb NOT NULL, later_record jsonb
);

CREATE TABLE agent_runs (
  id serial PRIMARY KEY, created_at timestamptz NOT NULL DEFAULT now(),
  question text NOT NULL, answer text, steps jsonb NOT NULL
);

-- What the agent's SQL tool may see: current model, validation matches only.
CREATE VIEW validation_predictions AS
  SELECT m.id AS match_id, m.played_on, m.event, m.surface, m.best_of, a.tour, a.name AS player1, b.name AS player2,
         p.p1_prob, f.p1_won
  FROM predictions p JOIN model_versions v ON v.id = p.model_id AND v.is_champion
  JOIN match_features f USING (match_id) JOIN matches m ON m.id = p.match_id
  JOIN players a ON a.id = m.player1_id JOIN players b ON b.id = m.player2_id
  WHERE f.split = 'val';
