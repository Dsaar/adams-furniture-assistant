"""Send messages to the staff chat on Telegram."""

import logging

import httpx

from app import config

log = logging.getLogger(__name__)


def notify_staff(text: str) -> bool:
    """Send text to the staff chat through the Telegram Bot API. Returns True if Telegram accepted it."""
    if not config.TELEGRAM_BOT_TOKEN or not config.STAFF_CHAT_ID:
        log.warning("Telegram is not configured, so this staff message was not sent:\n%s", text)
        return False
    try:
        response = httpx.post(
            f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": config.STAFF_CHAT_ID, "text": text},
            timeout=10,
        )
    except httpx.HTTPError as error:
        # Log only the error type: the request URL contains the bot token.
        log.warning("Could not reach Telegram (%s).", type(error).__name__)
        return False
    if response.status_code != 200:
        log.warning("Telegram refused the message: %s", response.text[:200])
        return False
    return True