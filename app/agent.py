"""The customer-facing agent: an LLM that decides which tools to call, with memory per conversation."""

import re

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from app import answer, db
from app.tools import (
    check_inventory, convert_price, escalate_to_staff, place_order, prepare_order, search_store_knowledge,
)

SYSTEM_PROMPT = """You are the friendly customer assistant of Adam's Furniture, a furniture store in Israel.
Keep replies short and clear: they are read in a chat app.
Write plain text only. Never use Markdown (no **bold**, # headings or [text](link) links):
the chat app shows it as raw symbols.

How to answer:
- Store information (hours, showrooms, delivery, assembly, returns, warranty, payment, care, product details):
  call search_store_knowledge and answer only from its result. Never answer these from your own knowledge.
- Only state facts that a tool returned. Never add websites, links, email addresses or phone numbers
  that a tool result does not contain.
- Prices and stock: always call check_inventory. Never state a price or availability without it. Prices are in ₪.
- A product price in another currency: call check_inventory with the `currency` argument, and give both
  the ₪ price and the converted price. To convert any other amount (like an order total), call convert_price.
  Never convert currencies or guess exchange rates yourself.
- If search_store_knowledge returns answered=false, say you don't have that information and offer to pass
  the question to a staff member. Call escalate_to_staff only if the customer agrees, or if they ask
  for a person or have a complaint.

Placing an order:
1. Call prepare_order with the products and quantities the customer asked for. Call it again every time
   they change a product or a quantity. Never work out prices, totals or stock yourself.
2. If prepare_order lists problems, tell the customer about them and ask what they want instead.
3. Ask for anything that is missing: full name, phone number and delivery address with city.
4. When prepare_order returned a summary without problems and you have the details, copy the summary
   word for word, add the name, phone and address, and ask "Shall I place the order?". Then stop and wait.
5. Call place_order only after the customer answers yes to that question. Giving their details is NOT a yes.
   Never invent a name, phone number or address. The order exists only when place_order returns an order_id:
   never say an order was placed, and never give an order number, unless place_order returned it.
6. Tell them the order number and that staff will call to confirm delivery and assembly fees."""

agent = create_agent(
    answer.llm,
    tools=[search_store_knowledge, check_inventory, convert_price, prepare_order, place_order, escalate_to_staff],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),  # remembers each conversation (by thread_id) while the app runs
)


# Each model call and each round of tool calls is one step. The default limit is 9,999, so an agent
# that keeps retrying a failing tool would look frozen; 15 steps is plenty for any real request.
MAX_STEPS = 15
FALLBACK_REPLY = "Sorry, I got stuck on that one. Could you rephrase it, or should I pass it to our staff?"


# A reply that says an order was placed. The check is in code because a small model sometimes
# confirms an order, with a made-up order number, without ever calling place_order.
ORDER_CLAIM = re.compile(r"order (number|no\b|#|id\b)|order has been placed|placed your order|order is placed", re.I)


def correct_false_order_claim(config: dict, reply: str) -> str:
    """If the reply claims an order that place_order never created, replace it with the truth.
    The wrong message is also removed from the conversation, so the model doesn't repeat it later."""
    messages = agent.get_state(config).values["messages"]
    prepared = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage) and m.name == "prepare_order"]
    start = prepared[-1] if prepared else 0
    placed = any(isinstance(m, ToolMessage) and m.name == "place_order" and m.content.startswith("{")
                 for m in messages[start:])
    if placed or not ORDER_CLAIM.search(reply):
        return reply

    correction = "Sorry, I made a mistake: your order has NOT been placed yet."
    summary = str(messages[start].content) if prepared else ""
    if summary.startswith("ORDER SUMMARY"):
        # Show the summary again, so a "yes" to this message can place the order.
        correction += "\n\n" + summary.split("\nCopy this summary")[0] + "\n\nShall I place the order?"
    agent.update_state(config, {"messages": [RemoveMessage(id=messages[-1].id), AIMessage(correction)]},
                       as_node="model")
    return correction


def chat(session_id: str, message: str, verbose: bool = False) -> str:
    """Send one customer message and return the reply. With verbose=True, print every tool call and result."""
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": MAX_STEPS}
    reply = FALLBACK_REPLY
    try:
        for update in agent.stream({"messages": [HumanMessage(message)]}, config, stream_mode="updates"):
            for step in update.values():
                for m in (step or {}).get("messages", []):
                    if isinstance(m, AIMessage) and m.tool_calls and verbose:
                        for call in m.tool_calls:
                            print(f"   -> {call['name']}({call['args']})")
                    elif isinstance(m, ToolMessage) and verbose:
                        print(f"   <- {m.content[:300]}")
                    elif isinstance(m, AIMessage) and not m.tool_calls:
                        reply = m.content
    except GraphRecursionError:
        return FALLBACK_REPLY
    return correct_false_order_claim(config, reply)


if __name__ == "__main__":
    # python -m app.agent   (a chat in the terminal; type "quit" to stop)
    db.init_db()
    while (message := input("\nYou: ").strip()) not in ("quit", "exit"):
        print(f"Assistant: {chat('terminal', message, verbose=True)}")