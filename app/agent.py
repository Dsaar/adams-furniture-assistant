"""The customer-facing agent: an LLM that decides which tools to call, with memory per conversation."""

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from app import answer, db
from app.tools import (
    check_inventory, convert_price, escalate_to_staff, place_order, search_store_knowledge,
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
1. Use check_inventory to find the SKU and make sure the product is in stock.
2. Ask for anything that is missing: full name, phone number and delivery address with city.
3. When you have everything, repeat the whole order back (products, quantities, total in ₪, name, phone,
   address) and ask "Shall I place the order?". Then stop and wait for the reply.
4. Call place_order only after the customer answers yes to that question. Giving their details is NOT a yes.
   Never invent a name, phone number or address.
5. Tell them the order number and that staff will call to confirm delivery and assembly fees."""

agent = create_agent(
    answer.llm,
    tools=[search_store_knowledge, check_inventory, convert_price, place_order, escalate_to_staff],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),  # remembers each conversation (by thread_id) while the app runs
)


# Each model call and each round of tool calls is one step. The default limit is 9,999, so an agent
# that keeps retrying a failing tool would look frozen; 15 steps is plenty for any real request.
MAX_STEPS = 15
FALLBACK_REPLY = "Sorry, I got stuck on that one. Could you rephrase it, or should I pass it to our staff?"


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
        pass  # the fallback reply is returned
    return reply


if __name__ == "__main__":
    # python -m app.agent   (a chat in the terminal; type "quit" to stop)
    db.init_db()
    while (message := input("\nYou: ").strip()) not in ("quit", "exit"):
        print(f"Assistant: {chat('terminal', message, verbose=True)}")