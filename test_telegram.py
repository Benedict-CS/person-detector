"""One-shot smoke test for the Telegram notifier. Sends a single test message."""
import time
from pathlib import Path

from notifier import TelegramNotifier


def main() -> None:
    notifier = TelegramNotifier.from_env(Path(__file__).parent / ".env")
    if notifier is None:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not found. "
            "Copy .env.example to .env and fill in values."
        )
    print("Sending test message...")
    notifier.send_text("person-detector: Telegram notifier test OK")
    # The send is dispatched on a background thread; wait briefly so it can finish
    time.sleep(5)
    print("Done. Check your Telegram chat.")


if __name__ == "__main__":
    main()
