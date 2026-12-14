"""Telegram bot: passes each customer message to the FastAPI /chat endpoint and sends back the reply."""

import asyncio
import logging
from collections import defaultdict
from contextlib import suppress

import httpx
from telegram import Chat, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from app import config

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
# At INFO level httpx logs every request URL, and Telegram's URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

# A local 7B model can need a minute or more when a question takes several tool calls.
API_TIMEOUT = httpx.Timeout(180, connect=5)
MAX_LENGTH = 2000  # the API's limit for one message (ChatRequest.message)

GREETING = (
    "Hi! I'm the assistant of Adam's Furniture 🛋️\n"
    "Ask me about our products, prices and stock, opening hours, delivery, returns or warranty. "
    "I can also take an order for you."
)
UNAVAILABLE = "Sorry, I can't answer right now. Please try again in a few minutes, or call the store."

# One lock per chat: each customer's messages are answered one at a time and in order,
# while different customers are answered in parallel.
chat_locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(GREETING)


async def show_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Shows the chat ID, so it can be put in .env as STAFF_CHAT_ID."""
    await update.message.reply_text(f"This chat's ID is {update.effective_chat.id}")


async def keep_typing(chat: Chat) -> None:
    """Show "typing…" until this task is cancelled. Telegram hides it after 5 seconds, so repeat it."""
    while True:
        with suppress(TelegramError):
            await chat.send_action(ChatAction.TYPING)
        await asyncio.sleep(4)


async def ask_api(session_id: str, message: str) -> str:
    async with httpx.AsyncClient(base_url=config.API_URL, timeout=API_TIMEOUT) as client:
        response = await client.post("/chat", json={"session_id": session_id, "message": message})
        response.raise_for_status()
        return response.json()["reply"]


async def answer_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = update.message.text
    if len(text) > MAX_LENGTH:
        await update.message.reply_text(f"That message is too long. Please keep it under {MAX_LENGTH} characters.")
        return

    chat = update.effective_chat
    async with chat_locks[chat.id]:
        typing = asyncio.create_task(keep_typing(chat))
        try:
            reply = await ask_api(str(chat.id), text)
        except httpx.HTTPError as error:
            log.warning("The API call failed: %s %s", type(error).__name__, error)
            reply = UNAVAILABLE
        finally:
            typing.cancel()
        # Telegram refuses empty messages and messages over 4096 characters.
        await update.message.reply_text(reply.strip()[:4096] or UNAVAILABLE)


async def answer_other(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Sorry, I can only read text messages.")


def main() -> None:
    if not config.TELEGRAM_BOT_TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set. Add it to .env (see .env.example).")

    # concurrent_updates: without it, one slow reply would make every other customer wait.
    bot = Application.builder().token(config.TELEGRAM_BOT_TOKEN).concurrent_updates(True).build()
    new_message = filters.UpdateType.MESSAGE  # edited messages are ignored
    bot.add_handler(CommandHandler(["start", "help"], start, filters=new_message))
    bot.add_handler(CommandHandler("id", show_id, filters=new_message))
    bot.add_handler(MessageHandler(new_message & filters.TEXT & ~filters.COMMAND, answer_text))
    bot.add_handler(MessageHandler(new_message & ~filters.TEXT, answer_other))

    log.info("The bot is running and sends messages to %s. Press Ctrl+C to stop.", config.API_URL)
    bot.run_polling()


if __name__ == "__main__":
    # python -m app.bot
    main()