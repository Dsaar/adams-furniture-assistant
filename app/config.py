import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
INVENTORY_FILE = BASE_DIR / "data" / "inventory.json"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "furniture_docs")

# Chunks scoring below this cosine similarity are treated as "not relevant".
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.62"))
# SQLite database for live data: prices, stock and orders.
DB_FILE = Path(os.getenv("DB_FILE", BASE_DIR / "data" / "store.db"))

# Frankfurter: free exchange-rate API, no key needed (https://frankfurter.dev).
FRANKFURTER_URL = os.getenv("FRANKFURTER_URL", "https://api.frankfurter.dev")

# Telegram: the bot's token (from @BotFather) and the chat where staff get orders and questions.
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
STAFF_CHAT_ID = os.getenv("STAFF_CHAT_ID", "")
# The FastAPI backend that the Telegram bot sends customer messages to.
API_URL = os.getenv("API_URL", "http://localhost:8000")