# Adam's Furniture Assistant

An AI customer assistant for **Adam's Furniture**, a fictional furniture store in Israel. Customers chat with it on **Telegram**. It answers questions from the store's documents (RAG), checks live prices and stock, converts prices to other currencies, takes orders and passes questions it can't answer to staff.

Built with LangChain, a local LLM through Ollama, Qdrant, FastAPI and Docker Compose.

| Requirement | Where |
|---|---|
| RAG pipeline (chunking, embeddings, Qdrant, grounded answers, "I don't know") | `app/rag.py`, `app/answer.py` |
| LangChain agent with 6 tools, 4 of them calling external APIs (Frankfurter, Telegram) | `app/agent.py`, `app/tools.py` |
| Structured output with Pydantic | `app/schemas.py` (`GroundedAnswer`, `OrderDraft`, `OrderRequest`) |
| External integration, end to end | Telegram: customer bot (`app/bot.py`) and staff notifications (`app/notify.py`) |
| FastAPI backend | `app/main.py` |
| Docker Compose | `Dockerfile`, `docker-compose.yml` |

Design decisions, challenges and test findings are in **[Documentation.md](Documentation.md)**.

## Architecture

```mermaid
flowchart LR
    customer(["Customer<br/>Telegram app"])
    staff(["Staff chat<br/>Telegram"])
    tg["Telegram Bot API"]
    fx["Frankfurter API<br/>exchange rates"]

    subgraph compose["Docker Compose"]
        bot["bot<br/>app/bot.py"]
        subgraph apisvc["api: FastAPI, app/main.py"]
            agent["LangChain agent<br/>app/agent.py"]
            tools["6 tools<br/>app/tools.py"]
            rag["Grounded RAG chain<br/>app/answer.py, app/rag.py"]
        end
        qdrant[("Qdrant<br/>vector store")]
        sqlite[("SQLite<br/>products, orders")]
    end

    subgraph host["Host machine"]
        ollama["Ollama<br/>qwen2.5:7b, nomic-embed-text"]
    end

    customer <--> tg
    tg <-->|long polling| bot
    bot -->|POST /chat| agent
    agent -->|chooses tools| tools
    agent -->|LLM| ollama
    tools -->|search_store_knowledge| rag
    rag -->|similarity search| qdrant
    rag -->|embeddings, LLM| ollama
    rag -->|live price, stock| sqlite
    tools -->|check_inventory, prepare_order, place_order| sqlite
    tools -->|convert_price, check_inventory| fx
    tools -->|place_order, escalate_to_staff| tg
    tg --> staff
```

- **Text knowledge** (hours, delivery, returns, warranty, product descriptions) is answered with RAG over `data/docs/*.md` and the product catalog.
- **Exact facts that change** (price, stock) are read live from SQLite, never from the vector store: by the `check_inventory` tool, and by the RAG chain when it retrieves a product.
- The **bot** is a thin client: it forwards each message to `POST /chat` with the Telegram chat ID as the session ID, so each chat has its own conversation memory.
- **Ollama runs on the host**, not in Compose, so it can use the Mac's GPU. The containers reach it at `host.docker.internal`.

## Project structure

```
app/
  config.py     all settings, each can be overridden by an environment variable
  rag.py        chunking, embeddings, Qdrant ingest and search
  answer.py     grounded answers (LCEL chain with structured output)
  schemas.py    Pydantic schemas
  db.py         SQLite: products, stock, orders
  notify.py     messages to the staff chat on Telegram
  tools.py      the agent's 6 tools
  agent.py      the LangChain agent with memory per conversation
  main.py       FastAPI app
  bot.py        Telegram bot
data/
  docs/         store documents: store info, shipping, returns and warranty, care guide, FAQ
  inventory.json  12 products (the seed for SQLite and the product documents in Qdrant)
Dockerfile, docker-compose.yml, .dockerignore, .env.example, requirements.txt
```

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Ollama](https://ollama.com/download), running, with the two models:
  ```bash
  ollama pull qwen2.5:7b
  ollama pull nomic-embed-text
  ```
- A Telegram bot token: talk to [@BotFather](https://t.me/BotFather) in Telegram, send `/newbot` and follow the steps.
- For running without Docker: Python 3.14 (the version the project was built and tested with).

## Setup

```bash
git clone https://github.com/Dsaar/adams-furniture-assistant.git
cd adams-furniture-assistant
cp .env.example .env
```

Open `.env` and fill in:

| Variable | Value |
|---|---|
| `TELEGRAM_BOT_TOKEN` | The token from @BotFather. |
| `STAFF_CHAT_ID` | The chat that receives orders and escalated questions. To find it, start the bot, send it `/id` from that chat and copy the number. For a staff group, add the bot to the group and send `/id` there (group IDs start with `-`). |

`.env` is git-ignored. Never commit it.

## Run with Docker Compose

Make sure Docker Desktop and Ollama are running, then:

```bash
docker compose up --build -d
```

```bash
docker compose ps
```

`qdrant` and `api` should show `(healthy)` and `bot` should show `Up`. On the first start the API seeds the database and builds the knowledge base by itself, which takes up to a minute. Then message your bot on Telegram.

| Command | What it does |
|---|---|
| `docker compose logs -f api bot` | Follow the logs. |
| `docker compose up -d --force-recreate` | Restart with new values from `.env`. |
| `docker compose down` | Stop. Data stays in the volumes. |
| `docker compose down -v` | Stop and delete all data (knowledge base, stock, orders). |

The API is at http://localhost:8000 and its interactive docs at http://localhost:8000/docs.

> Only one copy of the bot can run per token. If the bot also runs locally, Telegram rejects one of them with `409 Conflict`.

## Run locally without Docker

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker run -d --name qdrant -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant:v1.15.5
```

Then, in two terminals with the venv active:

```bash
uvicorn app.main:app --reload
```

```bash
python -m app.bot
```

On later days, start Qdrant again with `docker start qdrant` and make sure Ollama is running, otherwise the API stops at startup with "Connection refused".

## Using it

### Telegram

| You send | What happens |
|---|---|
| `/start` or `/help` | Greeting and what the assistant can do. |
| `/id` | Shows the chat ID (for `STAFF_CHAT_ID`). |
| What are your opening hours? | Answer from the store documents. |
| How much is the Oslo sofa in USD? | Live price from the database, converted at today's rate. |
| Do you sell electric bikes? | "I don't have that information", with an offer to pass the question to staff. |
| I'd like to order 2 Jaffa dining chairs | The assistant checks the order (prices, stock, total), asks for name, phone and address, repeats the order and asks for confirmation. After "yes" it places the order and the staff chat gets a message. |

Replies from a local 7B model take roughly 10 to 60 seconds. The bot shows "typing…" meanwhile.

### API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check. |
| POST | `/chat` | Talk to the agent: `{"session_id": "...", "message": "..."}` returns `{"reply": "..."}`. |
| POST | `/ask` | One question answered from the documents only (RAG, no agent). Returns a `GroundedAnswer`. |
| POST | `/ingest` | Rebuild the knowledge base after changing `data/docs` or `data/inventory.json`. |
| GET | `/products` | All products with live price and stock. |
| GET | `/orders` | All orders, newest first. |

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "How much does delivery to Eilat cost?"}'
```

```json
{"answer": "Delivery to Eilat costs ₪399 for any order size.", "sources": ["Delivery and Assembly > Delivery areas", "Delivery and Assembly > Delivery fees"], "answered": true}
```

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d '{"session_id": "demo", "message": "Is the Nova sofa bed in stock?"}'
```

### Command-line tools (local run)

| Command | What it does |
|---|---|
| `python -m app.rag ingest` | Rebuild the Qdrant collection. |
| `python -m app.rag search "question"` | Show the retrieved chunks and their similarity scores. |
| `python -m app.answer "question"` | Show the grounded answer as JSON. |
| `python -m app.agent` | Chat with the agent in the terminal, with every tool call and result printed. |
| `python -m app.db` | Create and seed the SQLite database. |

To test orders without touching the real stock, point a run at a throwaway database, for example `DB_FILE=/tmp/test_store.db uvicorn app.main:app --reload`.

## Configuration

All settings are in `app/config.py` and can be overridden by environment variables:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server. |
| `LLM_MODEL` | `qwen2.5:7b` | Chat model. |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model (768 dimensions). |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server. |
| `QDRANT_COLLECTION` | `furniture_docs` | Collection name. |
| `SCORE_THRESHOLD` | `0.62` | Minimum similarity for a chunk to count as relevant. |
| `DB_FILE` | `data/store.db` | SQLite database file. |
| `FRANKFURTER_URL` | `https://api.frankfurter.dev` | Exchange-rate API. |
| `TELEGRAM_BOT_TOKEN` | (empty) | Bot token. |
| `STAFF_CHAT_ID` | (empty) | Chat for staff notifications. |
| `API_URL` | `http://localhost:8000` | Where the bot sends messages. |

`docker-compose.yml` sets `OLLAMA_BASE_URL`, `QDRANT_URL`, `DB_FILE` and `API_URL` for the containers.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Connection refused" at startup | Qdrant or Ollama isn't running. Start Docker Desktop and Ollama (`docker start qdrant` for a local run). |
| The bot doesn't answer and the log shows `409 Conflict` | Another copy of the bot is running with the same token. Stop it. |
| Orders work but staff get no message | Check `STAFF_CHAT_ID` and that you have sent the bot at least one message from that chat. |
| On Linux the containers can't reach Ollama | Make Ollama listen on all interfaces: `OLLAMA_HOST=0.0.0.0 ollama serve`. |