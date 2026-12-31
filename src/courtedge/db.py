"""Database connections. The app and the agent's SQL tool log in as different users."""
import atexit, os
from contextlib import contextmanager
from pathlib import Path
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
READER = "courtedge_reader"
READABLE = ["players", "surface_ratings", "head_to_head", "matches", "points", "validation_predictions", "experiments", "notes", "game_plans"]
_pools = {}


def _pool(url):
    if url not in _pools:
        _pools[url] = ConnectionPool(url, min_size=1, max_size=8, kwargs={"row_factory": dict_row}, open=True)
    return _pools[url]


@contextmanager
def connect():
    """Borrow a connection; commits on success, rolls back on error."""
    with _pool(os.environ["DATABASE_URL"]).connection() as c:
        yield c


@contextmanager
def connect_reader():
    """A login that can only SELECT from the READABLE list, so a bad query can't change or leak anything."""
    with _pool(os.environ["READER_DATABASE_URL"]).connection() as c:
        yield c


def close_pools():
    while _pools:
        _pools.popitem()[1].close()


atexit.register(close_pools)


def create_schema(conn, reader_password):
    conn.execute(SCHEMA.read_text())
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READER,)).fetchone():
        conn.execute(sql.SQL("CREATE ROLE {}").format(sql.Identifier(READER)))
    conn.execute(sql.SQL("ALTER ROLE {} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(
        sql.Identifier(READER), sql.Literal(reader_password)))
    conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = '5s'").format(sql.Identifier(READER)))
    conn.execute(sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(sql.Identifier(READER)))
    for name in READABLE:
        conn.execute(sql.SQL("GRANT SELECT ON {} TO {}").format(sql.Identifier(name), sql.Identifier(READER)))
