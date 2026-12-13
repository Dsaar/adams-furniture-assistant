"""SQLite database for live store data: product prices, stock and orders."""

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
    """Create the tables and add any products from inventory.json that aren't in the database yet.
    Existing rows are left alone, so stock changed by orders survives a restart.
    Returns the number of products in the database."""
    products = json.loads(config.INVENTORY_FILE.read_text(encoding="utf-8"))
    with connect() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS products ("
            "sku TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, "
            "price_ils INTEGER NOT NULL, stock INTEGER NOT NULL, colors TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS orders ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "customer_name TEXT NOT NULL, phone TEXT NOT NULL, address TEXT NOT NULL, "
            "items TEXT NOT NULL, total_ils INTEGER NOT NULL)"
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


def create_order(customer_name: str, phone: str, address: str, items: list) -> dict:
    """Reserve the stock and save the order in one transaction.
    Raises ValueError if any item can't be supplied; then nothing is changed."""
    lines = []
    with connect() as conn:
        for item in items:
            sku = item.sku.strip().upper()
            product = conn.execute("SELECT name, price_ils, stock FROM products WHERE sku = ?", (sku,)).fetchone()
            if product is None:
                raise ValueError(f"There is no product with SKU {sku}.")
            # The stock check is inside the UPDATE, so two orders at once can't both take the last unit.
            updated = conn.execute(
                "UPDATE products SET stock = stock - ? WHERE sku = ? AND stock >= ?", (item.qty, sku, item.qty)
            )
            if updated.rowcount == 0:
                raise ValueError(f"Only {product['stock']} x {product['name']} ({sku}) in stock, {item.qty} requested.")
            lines.append({"sku": sku, "name": product["name"], "qty": item.qty, "price_ils": product["price_ils"]})

        total = sum(line["qty"] * line["price_ils"] for line in lines)
        cursor = conn.execute(
            "INSERT INTO orders (customer_name, phone, address, items, total_ils) VALUES (?, ?, ?, ?, ?)",
            (customer_name, phone, address, json.dumps(lines, ensure_ascii=False), total),
        )
    return {"order_id": cursor.lastrowid, "items": lines, "total_ils": total}


if __name__ == "__main__":
    # python -m app.db
    print(f"Database ready at {config.DB_FILE} with {init_db()} products.")