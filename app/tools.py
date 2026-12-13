"""Tools the agent can call."""

import json

import httpx
from langchain.tools import tool

from app import config, db, notify
from app.schemas import OrderItem, OrderRequest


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


@tool
def convert_price(amount_ils: float, currency: str) -> str:
    """Convert an amount in Israeli shekels (₪, ILS) to another currency at today's exchange rate.
    Use this when a customer asks for a price in dollars, euros or another currency.
    `currency` is a 3-letter code such as "USD", "EUR" or "GBP"."""
    code = currency.strip().upper()
    if len(code) != 3 or not code.isalpha():
        return f"'{currency}' is not a 3-letter currency code like USD or EUR."
    try:
        response = httpx.get(f"{config.FRANKFURTER_URL}/v2/rate/ils/{code.lower()}", timeout=10)
    except httpx.HTTPError:
        return "The exchange-rate service can't be reached right now, so give the price in ₪ only."
    if response.status_code != 200:
        return f"No exchange rate found for '{code}'. It may not be a supported currency."
    data = response.json()  # e.g. {"date": "2026-12-13", "base": "ILS", "quote": "USD", "rate": 0.30194}
    converted = amount_ils * data["rate"]
    return f"₪{amount_ils:,.2f} is about {converted:,.2f} {code} (rate {data['rate']}, {data['date']})."


@tool(args_schema=OrderRequest)
def place_order(customer_name: str, phone: str, address: str, items: list[OrderItem]) -> str:
    """Place an order and reserve the stock. Only call this after the customer has confirmed the
    products and quantities and has given their name, phone number and delivery address.
    Use check_inventory first to get the SKUs."""
    try:
        order = db.create_order(customer_name, phone, address, items)
    except ValueError as error:
        return f"The order was NOT placed: {error}"

    lines = "\n".join(f"- {i['qty']} x {i['name']} ({i['sku']}), ₪{i['price_ils']:,} each" for i in order["items"])
    notify.notify_staff(
        f"🛒 New order #{order['order_id']}\n{lines}\nTotal: ₪{order['total_ils']:,}\n\n"
        f"Customer: {customer_name}\nPhone: {phone}\nAddress: {address}"
    )
    return json.dumps(
        {**order, "note": "Delivery and assembly fees are confirmed by our staff when they call the customer."},
        ensure_ascii=False,
    )


@tool
def escalate_to_staff(question: str, customer_contact: str = "") -> str:
    """Pass a question to a human staff member. Use this when the store's documents don't have the
    answer, when the customer asks to talk to a person, or when they have a complaint.
    `customer_contact` is the customer's name and phone number, if they gave them."""
    sent = notify.notify_staff(
        f"🙋 A customer needs help from staff\nQuestion: {question}\nContact: {customer_contact or 'not given'}"
    )
    if sent:
        return "A staff member has been told and will get back to the customer."
    return "Staff couldn't be reached right now. Ask the customer to call or visit the store."