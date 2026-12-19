"""Tools the agent can call."""

import json
import re

import httpx
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import answer, config, db, notify
from app.schemas import DraftItem, OrderDraft, OrderItem, OrderRequest

# The whole message must be a short "yes": "Ok wait, don't order yet" is not one.
YES = re.compile(
    r"\W*(yes|yeah|yep|sure|ok|okay|confirm|confirmed|correct|go ahead|please do|כן)"
    r"(\W+(yes|please|thanks|thank you|go ahead|do it|confirm|place it|place the order))*\W*",
    re.IGNORECASE,
)


@tool
def search_store_knowledge(question: str) -> str:
    """Answer a question from the store's documents: opening hours, showrooms, delivery, assembly,
    returns, warranty, payment, product care, and product details such as materials, colors and
    dimensions. Prices and stock are NOT here: use check_inventory for those.
    Returns JSON with `answer`, `sources` and `answered`. If `answered` is false, the store's
    documents don't cover the question."""
    return answer.answer(question).model_dump_json()


def ils_rate(currency: str) -> dict:
    """Today's rate from ILS to `currency`, from the Frankfurter API.
    Returns e.g. {"date": "2026-12-13", "base": "ILS", "quote": "USD", "rate": 0.30194}.
    Raises ValueError with a message the agent can pass on to the customer."""
    code = currency.strip().upper()
    if len(code) != 3 or not code.isalpha():
        raise ValueError(f"'{currency}' is not a 3-letter currency code like USD or EUR.")
    try:
        response = httpx.get(f"{config.FRANKFURTER_URL}/v2/rate/ils/{code.lower()}", timeout=10)
    except httpx.HTTPError:
        raise ValueError("The exchange-rate service can't be reached right now, so give the price in ₪ only.")
    if response.status_code != 200:
        raise ValueError(f"No exchange rate found for '{code}'. It may not be a supported currency.")
    return response.json()


@tool
def check_inventory(product: str, currency: str = "") -> str:
    """Look up the current price (in ₪) and stock of products. Use this for any question about
    price, availability or stock. `product` can be a SKU (e.g. "SOF-001"), a product name or part
    of one (e.g. "Oslo"), or a category (e.g. "sofa"). If the customer also wants the price in
    another currency, set `currency` to its 3-letter code (e.g. "USD")."""
    matches = db.find_products(product)
    if not matches:
        return f"No product matches '{product}'. Try a shorter name, a category or a SKU."
    products = [
        {"sku": p["sku"], "name": p["name"], "price_ils": p["price_ils"], "stock": p["stock"],
         "in_stock": p["stock"] > 0, "colors": p["colors"]}
        for p in matches
    ]
    note = "Prices are in ₪."
    if currency:
        # Converting here, in the same call, is more reliable than hoping a small model makes a second call.
        try:
            data = ils_rate(currency)
            for p in products:
                p[f"price_{data['quote'].lower()}"] = round(p["price_ils"] * data["rate"], 2)
            note += f" Converted at today's rate of {data['rate']} ({data['date']})."
        except ValueError as error:
            note += f" {error}"
    return json.dumps(products, ensure_ascii=False) + "\n" + note


@tool
def convert_price(amount_ils: float, currency: str) -> str:
    """Convert an amount in Israeli shekels (₪, ILS) to another currency at today's exchange rate,
    for example an order total. `currency` is a 3-letter code such as "USD", "EUR" or "GBP"."""
    try:
        data = ils_rate(currency)
    except ValueError as error:
        return str(error)
    converted = amount_ils * data["rate"]
    return f"₪{amount_ils:,.2f} is about {converted:,.2f} {data['quote']} (rate {data['rate']}, {data['date']})."


@tool(args_schema=OrderDraft)
def prepare_order(items: list[DraftItem]) -> str:
    """Check an order and get its summary with the correct prices and total. Call this every time
    the customer says which products and quantities they want, or changes them, BEFORE you ask
    "Shall I place the order?". It checks stock and limits; it doesn't order anything."""
    # The model doesn't do the arithmetic or the stock check: code does, from the database.
    lines, total, problems = db.check_order([(i.product, i.qty) for i in items])
    if problems:
        return ("This order can NOT be placed as it is:\n" + "\n".join(f"- {p}" for p in problems)
                + "\nTell the customer exactly this and ask what they want to do instead. "
                'Do not ask "Shall I place the order?" until prepare_order returns a summary without problems.')

    summary = "\n".join(
        f"{l['qty']} x {l['name']} ({l['sku']}): {l['qty']} x {l['price_ils']:,} NIS = {l['qty'] * l['price_ils']:,} NIS"
        for l in lines
    )
    return (f"ORDER SUMMARY:\n{summary}\nTotal: {total:,} NIS (delivery and assembly fees not included)\n"
            "Copy this summary word for word into your reply. Never change the numbers. If you don't have the "
            "customer's full name, phone and delivery address yet, ask for them and do NOT ask about placing "
            'the order yet. If you have them, add them and ask "Shall I place the order?".')

@tool(args_schema=OrderRequest)
def place_order(
    customer_name: str, phone: str, address: str, items: list[OrderItem], runtime: ToolRuntime
) -> str:
    """Place an order and reserve the stock. Only call this after the customer has confirmed the
    products and quantities and has given their name, phone number and delivery address.
    Use the SKUs from prepare_order's summary."""
    # Guardrails in code, because a small model doesn't always follow the prompt:
    # the details must come from the customer, and they must answer "yes" to the order question.
    messages = runtime.state["messages"]
    customer_said = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    question = str(messages[last_human - 1].content) if last_human else ""  # what the customer is replying to
    all_text = " ".join(customer_said)
    phone_digits = re.sub(r"\D", "", phone)[-9:]  # last 9 digits, so "+972 50..." matches "050..."
    if customer_name.lower() not in all_text.lower() or phone_digits not in re.sub(r"\D", "", all_text):
        return "The order was NOT placed: the name and phone number must be ones the customer wrote. Ask for them."
    if "place the order" not in question.lower() or not YES.fullmatch(customer_said[-1]):
        return ("The order was NOT placed yet: first repeat the whole order back to the customer and ask "
                '"Shall I place the order?". Call place_order again only after they answer yes.')
    # The customer must have seen the right total, not one the model miscalculated: it must be in a
    # reply written after the latest prepare_order call.
    _, total, problems = db.check_order([(i.sku, i.qty) for i in items])
    if problems:
        return "The order was NOT placed:\n" + "\n".join(f"- {p}" for p in problems)
    prepared = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage) and m.name == "prepare_order"]
    shown = " ".join(str(m.content) for m in messages[prepared[-1]:] if isinstance(m, AIMessage)) if prepared else ""
    if not re.search(rf"(?<!\d){total}(?!\d)", shown.replace(",", "")):
        return ("The order was NOT placed: the customer wasn't shown the right total. "
                'Call prepare_order, copy its summary, and ask "Shall I place the order?" again.')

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