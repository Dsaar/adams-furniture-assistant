"""Tools the agent can call."""

import json

from langchain.tools import tool

from app import db


@tool
def check_inventory(product: str) -> str:
    """Look up the current price (in ₪) and stock of products. Use this for any question about
    price, availability or stock. `product` can be a SKU (e.g. "SOF-001"), a product name or part
    of one (e.g. "Oslo"), or a category (e.g. "sofa")."""
    matches = db.find_products(product)
    if not matches:
        return f"No product matches '{product}'. Try a shorter name, a category or a SKU."
    return json.dumps(
        [
            {"sku": p["sku"], "name": p["name"], "price_ils": p["price_ils"], "stock": p["stock"],
             "in_stock": p["stock"] > 0, "colors": p["colors"]}
            for p in matches
        ],
        ensure_ascii=False,
    )