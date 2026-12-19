"""SQLite database for live store data: product prices, stock and orders."""

import json
import re
import sqlite3
from contextlib import contextmanager

from app import config
from app.schemas import OrderItem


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
    """Find the products whose SKU, name and category match the most words of the query.
    Word order and plurals don't matter, so "oslo sofas" finds "Oslo 3-Seater Sofa".
    An empty query returns every product."""
    # Drop one-letter words, and a trailing "s" so "chairs" also matches "Chair".
    words = [w.removesuffix("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]{2,}", query.lower())]
    with connect() as conn:
        rows = conn.execute("SELECT * FROM products ORDER BY sku").fetchall()

    def score(row) -> int:
        # Compare whole words, so "the" doesn't match inside "leather".
        product_words = re.findall(r"[a-z0-9]+", f"{row['sku']} {row['name']} {row['category']}".lower())
        return sum(any(pw.startswith(w) for pw in product_words) for w in words)

    best = max((score(row) for row in rows), default=0)
    if words and best == 0:
        return []
    return [{**dict(row), "colors": json.loads(row["colors"])} for row in rows if score(row) == best]

def check_order(items: list[tuple[str, int]]) -> tuple[list[dict], int, list[str]]:
    """Check (product, qty) pairs against the live prices and stock, without changing anything.
    `product` is a SKU or a name. Returns (lines, total in ₪, problems); the order is valid only
    if problems is empty."""
    lines, problems = [], []
    for product, qty in items:
        matches = find_products(product)
        if len(matches) != 1:
            problems.append(f"'{product}' doesn't match exactly one product: ask the customer which one they mean.")
            continue
        p = matches[0]
        try:
            OrderItem(sku=p["sku"], qty=qty)  # the same 1–20 rule that place_order uses
        except ValueError:  # pydantic's ValidationError is a ValueError
            problems.append(f"{qty} x {p['name']}: one order can have 1 to 20 of each product.")
            continue
        if p["stock"] == 0:
            problems.append(f"{p['name']} is out of stock.")
        elif p["stock"] < qty:
            problems.append(f"Only {p['stock']} x {p['name']} in stock, {qty} requested.")
        else:
            lines.append({"sku": p["sku"], "name": p["name"], "qty": qty, "price_ils": p["price_ils"]})
    total = sum(line["qty"] * line["price_ils"] for line in lines)
    return lines, total, problems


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

def list_orders() -> list[dict]:
    """All orders, newest first."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM orders ORDER BY id DESC").fetchall()
    return [{**dict(row), "items": json.loads(row["items"])} for row in rows]

    
if __name__ == "__main__":
    # python -m app.db
    print(f"Database ready at {config.DB_FILE} with {init_db()} products.")