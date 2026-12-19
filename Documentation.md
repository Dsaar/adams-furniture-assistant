# Documentation

This document explains how Adam's Furniture Assistant is built, why it is built that way, and what went wrong along the way. Installation and usage are in the [README](README.md), together with the architecture diagram.

## 1. Overview

Adam's Furniture is a fictional furniture store in Israel with showrooms in Tel Aviv and Haifa. Customers talk to the assistant in Telegram. It can:

- answer questions about the store from its documents (hours, delivery, assembly, returns, warranty, payment, care, product details),
- give live prices and stock, also in other currencies,
- take an order, reserve the stock and notify staff,
- say "I don't know" when the documents don't cover a question, and pass the question to a person.

One rule shaped the whole design: **text knowledge goes through RAG; exact facts that change (price, stock) always come live from the database, never from the vector store.** A vector store is good at finding the paragraph that explains the return policy, but it is the wrong place for a number that changes with every order.

## 2. Components

| Component | File | Role |
|---|---|---|
| Settings | `app/config.py` | All settings in one place, each can be overridden by an environment variable, so the same code runs locally and in Docker. |
| RAG pipeline | `app/rag.py` | Loads and chunks the documents, embeds them with `nomic-embed-text`, stores and searches them in Qdrant. |
| Grounded answers | `app/answer.py` | LCEL chain: retrieve → add live prices → prompt → LLM with structured output (`GroundedAnswer`) → grounding checks. |
| Schemas | `app/schemas.py` | Pydantic models for structured output, tool arguments and the API. |
| Database | `app/db.py` | SQLite with products (price, stock) and orders. |
| Staff notifications | `app/notify.py` | Sends messages to the staff chat through the Telegram Bot API. |
| Tools | `app/tools.py` | The 6 tools the agent can call. |
| Agent | `app/agent.py` | LangChain `create_agent` with `qwen2.5:7b`, memory per conversation and a step limit. |
| Backend | `app/main.py` | FastAPI app: chat, RAG-only questions, ingest, products, orders. |
| Telegram bot | `app/bot.py` | Forwards customer messages to the API and sends back the replies. |

### Request flow

```mermaid
sequenceDiagram
    participant C as Customer (Telegram)
    participant B as bot
    participant A as api /chat
    participant G as Agent (qwen2.5:7b)
    participant T as Tools
    C->>B: What are your opening hours?
    B->>A: POST /chat {session_id: chat ID, message}
    A->>G: message + conversation memory
    G->>T: search_store_knowledge("opening hours")
    T->>T: Qdrant search, then grounded LLM answer
    T-->>G: {"answer": ..., "sources": [...], "answered": true}
    G-->>A: final reply
    A-->>B: {"reply": ...}
    B-->>C: The store is open from 10:00 to 20:00 ...
```

## 3. RAG pipeline

### Data

- `data/docs/`: five Markdown documents: store info, shipping and delivery, returns and warranty, care guide, and FAQ.
- `data/inventory.json`: 12 products. Each one also becomes a document in Qdrant (name, category, colors, materials, dimensions, description), so questions like "what is the Galil bed made of?" are answered by RAG. **Price and stock are left out of these documents on purpose**, so the vector store can never give an outdated price. They are added from SQLite when the chunk is retrieved (see "Live price and stock" below).

### Chunking

Documents are split by their Markdown headings first (`MarkdownHeaderTextSplitter`), then long sections are cut into pieces of up to 500 characters with 50 characters of overlap (`RecursiveCharacterTextSplitter`). The heading path (for example `Delivery and Assembly > Delivery fees`) is **written into each chunk's text** and stored as metadata. A chunk that says "₪399 for any order size" means nothing without its heading, and the heading also helps the embedding match the right question.

The FAQ was first written with bold questions, which split badly. It was rewritten with one `##` heading per question, so each question and its answer form exactly one chunk.

The result is 24 document chunks (FAQ 6, delivery 5, store info 5, care guide 4, returns and warranty 4) plus 12 product documents, 36 in total. `POST /ingest` returns this total.

### Embeddings and storage

- **Model:** `nomic-embed-text` through Ollama (768 dimensions). This model expects a task prefix on every text (`search_document: ` for chunks, `search_query: ` for questions). A small subclass of `OllamaEmbeddings` adds them, and retrieval is noticeably better with them.
- **Vector store:** Qdrant (cosine similarity), pinned to v1.15.5 because `langchain-qdrant` 1.2.0 needs `qdrant-client` below 1.16.
- **Ingest:** rebuilds the collection from scratch (`force_recreate`). It runs automatically at API startup when the collection doesn't exist yet, and on demand through `POST /ingest` or `python -m app.rag ingest`.

### Retrieval and the score threshold

Search returns up to 4 chunks with a similarity of at least **0.62**. The threshold was chosen from measured scores (`python -m app.rag search` shows them):

| Question | Best score | Should be answered? |
|---|---|---|
| Typical store questions | 0.70–0.79 | yes |
| "Do you ship to Germany?" | 0.647 (lowest good question) | yes: "we don't ship internationally" |
| "What is the CEO's salary?" | 0.596 (highest unanswerable) | no |

0.62 sits between the lowest good question and the highest unanswerable one.

### Grounding: three layers

A threshold alone is not enough. "Do you sell electric bikes?" matched the FAQ entry about gift cards with a score of **0.729**, higher than many good questions, because the two sentences have the same shape ("Do you sell/offer X?"). No threshold can separate that. So grounding has three layers:

1. **Threshold (no LLM call):** if no chunk reaches 0.62, the answer is a fixed "Sorry, I don't have that information" message. Clearly off-topic questions never reach the LLM, so it can't guess.
2. **The LLM's own judgment:** the model fills in an `answered` field. The prompt tells it that a section answers the question only if it is about exactly what was asked, even if it is worded the same way, and that a product with no section of its own is not answered. If `answered` is false, the same fixed message is returned.
3. **A sources check in code:** the cited `sources` are filtered against the headings that were actually retrieved, so the model can't cite a section it never saw. If no cited source is left, the answer is not grounded and the fixed message is returned.

Layer 3 came from a Telegram test after the first version was finished. "Do you have a kitchen set?" got the reply "Yes, we do have kitchen sets available in our showrooms", and the store sells no kitchen sets. The agent's trace showed that the agent had passed the tool's answer on faithfully: the RAG chain itself had returned `answered: true` with `sources: []`. The model claimed an answer while citing nothing. Layer 2 trusts the model's own judgment; layer 3 checks that judgment against what was retrieved.

A clear "no" from the documents counts as an answer. This distinction mattered in testing:

| Question | Result |
|---|---|
| Do you sell electric bikes? | Don't know (layer 2) |
| Do you have a kitchen set? | Don't know (was a hallucinated "yes" before layer 3 and the product rule) |
| Do you sell gift cards? | Clear no, from the FAQ |
| Do you ship to Germany? | "We don't ship internationally" |
| What is the CEO's salary? | Don't know (layer 1, no LLM call) |
| How much does delivery to Eilat cost? | ₪399, citing the delivery fees section |

### Live price and stock

When a retrieved chunk is a product, `format_context` reads that product's current price and stock from SQLite and adds them to the context ("Current price: ₪3,290. Stock: 5 in stock."). The data is read at question time, so it is never out of date, and the vector store still holds no prices.

Before this, the RAG context had no prices at all, and "What are the cheapest beds available?" got an invented reason: the Galil frame and the mattress were "the cheapest because both have no additional assembly costs". With live prices, the answer uses real numbers. It is still not perfect: the model called the Dream mattress (₪2,490) the cheapest bed, while the only bed frame is the Galil at ₪3,290 (see Known limitations).

## 4. Agent and tools

The agent is LangChain's `create_agent` with `qwen2.5:7b` (temperature 0) running locally in Ollama. It decides which tools to call based on the system prompt and the tool descriptions.

| Tool | What it does | Talks to |
|---|---|---|
| `search_store_knowledge` | Answers store questions with the grounded RAG chain and returns the `GroundedAnswer` JSON. | Qdrant, Ollama, SQLite (live prices) |
| `check_inventory` | Live price and stock by SKU, name or category. Optional `currency` argument converts the price in the same call. | SQLite, Frankfurter API |
| `convert_price` | Converts any ₪ amount (for example an order total) at today's rate. | **Frankfurter API** (external) |
| `prepare_order` | Checks the products and quantities against live stock and the 1–20 limit, and returns the order summary with the total, worked out in code. Orders nothing. | SQLite |
| `place_order` | Checks the confirmation (see below), reserves the stock in one transaction, saves the order and notifies staff. | SQLite, **Telegram Bot API** (external) |
| `escalate_to_staff` | Sends a customer's question or complaint to the staff chat. | **Telegram Bot API** (external) |

**Frankfurter** (`https://api.frankfurter.dev`) is a free exchange-rate API that needs no key: `GET /v2/rate/ils/usd` returns the rate and its date.

**Memory:** an `InMemorySaver` checkpointer keeps each conversation, keyed by `thread_id` = session ID (the Telegram chat ID).

**Step limit:** LangChain 1.x agents allow 9,999 steps by default. During testing, an agent that kept retrying a failing tool call looked frozen. The limit is now 15 steps, after which the customer gets a polite fallback reply. `num_predict=512` also caps a single model reply, so the model can't generate forever.

### Rules that matter are enforced in code

qwen 7B ignored "ask for confirmation before placing the order" twice in testing: it placed the order as soon as the customer gave their details. It also added up totals wrongly, and once told a customer their order was placed, with an order number, without ever calling `place_order`. Prompts alone can't prevent this, so the order flow is split in two tools and checked in code.

`prepare_order` does the arithmetic and the stock check from the database and returns a fixed summary that the model must copy. `place_order` then checks the conversation itself (through LangChain's `ToolRuntime`) before it does anything:

- the customer's **latest message must be a yes** (yes, ok, sure, confirm, go ahead, כן, …), otherwise the tool tells the model to repeat the order and ask "Shall I place the order?";
- the **name and phone number must appear in what the customer typed** (the phone is compared on its last 9 digits, so `+972 50…` matches `050…`), so the model can't invent them;
- the **correct total must have been shown to the customer** in a reply written after the latest `prepare_order` call, so the customer never says yes to a miscalculated total.

After the agent replies, `correct_false_order_claim` in `app/agent.py` checks the reply: if it says an order was placed (or gives an order number) but `place_order` never returned one, the reply is replaced with "your order has NOT been placed yet", the order summary and the question again, and the false message is removed from the conversation memory.

After these checks were added, the trace showed the model reading the refusal, asking properly, and calling the tool again after the customer's yes.

### Currency: one call is more reliable than two

At first, a question like "how much is the Oslo sofa in USD?" got one `check_inventory` call, and then the model made up the conversion: it said $1,235 when the real value was $1,295. Telling it in the tool output to call `convert_price` didn't help. The fix was to give `check_inventory` an optional `currency` argument, so the conversion happens inside the one call the model reliably makes. `convert_price` is still there for amounts like order totals.

### Product search

`find_products` scores products by how many query words match the SKU, name and category: whole-word prefixes, with a simple plural rule ("chairs" finds "Chair"). An earlier version matched substrings, so "the" matched "leather". This is enough for 12 products. For a real catalog, SQLite FTS5 would be the next step.

## 5. Structured output

| Schema | Used for |
|---|---|
| `GroundedAnswer` (`answer`, `sources`, `answered`) | The RAG chain's output, through `with_structured_output`. It is also returned by `POST /ask` and by the `search_store_knowledge` tool. |
| `OrderDraft` with a list of `DraftItem` | The argument schema of `prepare_order`: products by SKU or name, and quantities. |
| `OrderRequest` with a list of `OrderItem` | The argument schema of `place_order`. Pydantic checks the phone format, quantity 1–20 and at least one item **before any code runs**. Invalid arguments go back to the model as a tool error, and it fixes them. |
| `ChatRequest`, `ChatResponse`, `AskRequest` | FastAPI request and response bodies (with length limits). |

**Finding:** Ollama's structured output (`json_schema` mode) constrains only the *shape* of the JSON. The model never sees the field descriptions in the schema. Until the prompt described each field in words, qwen answered questions with just "no". The prompt now spells out what each field means.

## 6. External integration: Telegram

Telegram is used in both directions:

1. **Customers** chat with the bot (`app/bot.py`, python-telegram-bot 22.8).
2. **Staff** get messages in a staff chat when an order is placed or a question is escalated (`app/notify.py`, a plain `sendMessage` call over HTTP).

Bot design:

- **Thin client.** The bot has no AI logic. It sends each text message to `POST /chat` and returns the reply, so the same API could serve WhatsApp or a website.
- **Long polling, not webhooks.** Polling needs no public URL or TLS certificate, so the whole system runs on a laptop.
- **Parallel customers, ordered messages.** `concurrent_updates(True)` answers different customers in parallel, so one slow reply doesn't make everyone wait. A lock per chat makes one customer's messages run one at a time and in order, so their conversation memory is never updated by two requests at once.
- **Slow local model.** The "typing…" indicator is sent again every 4 seconds (Telegram clears it after 5), and the API timeout is 180 seconds.
- **Failures are polite.** If the API is down or fails, the customer gets "Please try again in a few minutes, or call the store", and the bot keeps running. Photos and stickers get "I can only read text messages". Messages over 2,000 characters are refused before they reach the API.
- **Staff notifications never break the flow.** If Telegram can't be reached, the order still succeeds, and an escalation tells the customer to call the store instead.
- **The token stays secret.** Telegram API URLs contain the bot token, so `notify.py` never logs the URL and the bot sets the `httpx` logger to WARNING (at INFO it logs every request URL).

**Finding:** the agent can add facts even when retrieval is grounded. In the first Telegram test, the RAG answer about opening hours had no link, but the agent's final reply added an invented "About Us" link (`adamsfurniture.co.il`; the documents only mention `info@adamsfurniture.example`). It was also written in Markdown, which Telegram showed as raw symbols. The system prompt now requires plain text and forbids links or contact details that no tool returned. The invented link did not come back in later tests.

## 7. Backend: FastAPI

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check, used by Docker Compose. |
| `POST /chat` | The agent. Used by the bot. |
| `POST /ask` | RAG only, without the agent. Handy for testing grounding. |
| `POST /ingest` | Rebuild the knowledge base. |
| `GET /products`, `GET /orders` | Live data. |

- **Plain `def` endpoints, on purpose.** Every endpoint makes slow blocking calls (Ollama, Qdrant, SQLite). FastAPI runs plain functions in a thread pool, so one slow request doesn't block the others. With `async def` they would block the event loop.
- **Startup in the lifespan.** The API creates and seeds the database (without overwriting stock changed by orders) and builds the knowledge base if the collection doesn't exist. If Qdrant or Ollama can't be reached, startup fails loudly instead of the first customer getting an error.

### Orders and stock

An order is one SQLite transaction. The stock check is inside the update (`UPDATE … SET stock = stock - ? WHERE sku = ? AND stock >= ?`), so two orders at the same moment can't both take the last unit. If any item can't be supplied, nothing is changed. Order totals cover products only: delivery and assembly fees depend on the address and the product, so staff confirm them by phone.

## 8. Docker

`docker-compose.yml` runs three services built around one image:

| Service | Image | Notes |
|---|---|---|
| `qdrant` | `qdrant/qdrant:v1.15.5` | Data in a volume. No port published. |
| `api` | project image, uvicorn | Waits for Qdrant to be healthy. SQLite in a volume. Port 8000. |
| `bot` | project image, `python -m app.bot` | Waits for the API to be healthy. |

- **Ollama is not in Compose.** It runs natively on the Mac, where it can use the GPU (Docker on a Mac has no GPU access). The containers reach it through `host.docker.internal`. `extra_hosts` makes that name work on Linux too.
- **Start order by healthchecks, not timing.** The images have no curl: Qdrant's check opens its port with bash, and the API's check calls `/health` with Python's `urllib`. Because the API only answers after its startup (seed and ingest), "healthy" really means ready.
- **One command.** A fresh `docker compose up` seeds the database and builds the knowledge base. No manual step.
- **Security.** Containers run as a non-root user. `.env` is passed at runtime and never copied into the image. `.dockerignore` also keeps out the virtual environment and the local database.
- **Single worker.** Conversation memory lives in the API process, so uvicorn must run with one worker (the default).

## 9. Testing approach

- **Every layer can be run on its own** from the command line: `python -m app.rag search` shows similarity scores, `python -m app.answer` shows the grounded JSON, and `python -m app.agent` prints every tool call and result. Most findings above came from these traces.
- **Safe order tests:** `DB_FILE=/tmp/test_store.db` sends a run to a throwaway database, so real stock isn't touched.
- **A fixed set of test questions** checks the grounding: electric bikes, kitchen set, gift cards, Germany, CEO salary, Eilat delivery, and two bed questions. They cover all three layers, the "clear no" case and live prices. They are run in one command, also inside the container: `docker compose exec api python -m app.answer "question 1" "question 2" ...`.
- **Real conversations find what fixed tests miss.** The kitchen-set hallucination was found by reading a normal Telegram chat against the inventory, then reproduced with the agent's trace (`docker compose exec api python -m app.agent`), which showed which layer had failed.
- **The bot was tested end to end** in Telegram, locally (answers, currency conversion, `/start`, the API being down) and in Docker.

## 10. Known limitations and future work

| Limitation | Possible improvement |
|---|---|
| No authentication on `/orders`, `/ingest` and `/products`. | An API key or staff login. |
| Conversation memory is in memory: lost on restart, one API worker only. | A persistent checkpointer (SQLite or Postgres). |
| English only. | A multilingual embedding model and prompt (the customers are in Israel, so Hebrew first). |
| The 7B model sometimes adds harmless words ("at the moment") or drops something the prompt asked for (for example the ₪ price next to a converted price). | A larger model, or more formatting done in code. |
| Order totals don't include delivery and assembly fees. | A fee calculator from the shipping rules. |
| Product-listing questions ("do you have any beds?", "cheapest beds?") often go to the knowledge tool instead of `check_inventory`, and the 7B model can mislabel products: it called the mattress the cheapest bed, and answered "do you have beds?" with a plain yes. | Send listing and price questions to `check_inventory` in code, or use a larger model. |
| Word-based product search, with prefix matching: "bed" also matches the category "bedroom", so it returns the wardrobe and the mattress too. | Match categories exactly; SQLite FTS5 or vector search over products for a real catalog. |
| Knowledge questions take 3 LLM calls (agent, grounded answer, agent's reply), which is slow on a laptop. | Grounding was chosen over speed. A GPU server or a faster model would cut the wait. |