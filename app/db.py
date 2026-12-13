"""SQLite database for live store data: product prices and stock."""

import json
import sqlite3
from contextlib import contextmanager

from app import config


@contextmanager
def connect():
    """Open a connection, commit if the block succeeds (roll back if it fails), and always close it."""
    conn = sqlite3.connect(config.DB_FILE)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> int:
    """Create the table and add any products from inventory.json that aren't in the database yet.
    Existing rows are left alone, so stock changed by orders survives a restart.
    Returns the number of products in the database."""
    products = json.loads(config.INVENTORY_FILE.read_text(encoding="utf-8"))
    with connect() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS products ("
            "sku TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, "
            "price_ils INTEGER NOT NULL, stock INTEGER NOT NULL, colors TEXT NOT NULL)"
        )
        conn.executemany(
            "INSERT OR IGNORE INTO products VALUES (:sku, :name, :category, :price_ils, :stock, :colors)",
            [{**p, "colors": json.dumps(p["colors"])} for p in products],
        )
        return conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]


def find_products(query: str) -> list[dict]:
    """Find products by exact SKU, or by part of their name or category (case-insensitive)."""
    q = query.strip()
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM products WHERE sku = ? COLLATE NOCASE OR name LIKE ? OR category LIKE ? ORDER BY sku",
            (q, f"%{q}%", f"%{q}%"),
        ).fetchall()
    return [{**dict(row), "colors": json.loads(row["colors"])} for row in rows]


if __name__ == "__main__":
    # python -m app.db
    print(f"Database ready at {config.DB_FILE} with {init_db()} products.")