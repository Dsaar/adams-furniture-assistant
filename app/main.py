"""FastAPI backend: the HTTP API that the Telegram bot (and anything else) talks to."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import agent, answer, db, rag
from app.schemas import AskRequest, ChatRequest, ChatResponse, GroundedAnswer


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if not rag.collection_exists():
        rag.ingest()  # first start: build the knowledge base
    yield


app = FastAPI(title="Adam's Furniture Assistant", lifespan=lifespan)


# The endpoints below are plain `def`, not `async def`: they make slow blocking calls (Ollama, Qdrant,
# SQLite), and FastAPI runs plain functions in a thread pool so other requests aren't blocked meanwhile.

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Talk to the agent. Messages with the same session_id share one conversation."""
    return ChatResponse(reply=agent.chat(request.session_id, request.message))


@app.post("/ask", response_model=GroundedAnswer)
def ask(request: AskRequest) -> GroundedAnswer:
    """Answer one question from the store's documents only (RAG), without the agent."""
    return answer.answer(request.question)


@app.post("/ingest")
def ingest() -> dict:
    """Rebuild the knowledge base from data/docs and data/inventory.json."""
    return {"chunks": rag.ingest()}


@app.get("/products")
def products() -> list[dict]:
    """All products with their live price and stock."""
    return db.find_products("")


@app.get("/orders")
def orders() -> list[dict]:
    """All orders, newest first."""
    return db.list_orders()