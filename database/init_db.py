# database/init_db.py

import sqlite3
from pathlib import Path

DB_PATH = Path("database/state.db")
SCHEMA_PATH = Path("database/schema.sql")

def init_database(db_path: Path = DB_PATH):
    """
    Initialize the database by executing schema.sql.
    Safe to run multiple times because schema uses
    CREATE TABLE IF NOT EXISTS.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        schema = SCHEMA_PATH.read_text()
        conn.executescript(schema)
        print(f"Database initialized at {db_path}")

if __name__ == "__main__":
    init_database()