"""Telegram notifier. Reads TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID from environment (.env)."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# Telegram's standard Bot API caps uploads at 50 MB
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
SEND_TIMEOUT = 30
UPLOAD_TIMEOUT = 120


class TelegramNotifier:
    """Fire-and-forget Telegram notifier. Send calls dispatch to a background thread.

    `location` is a short label (e.g. "dorm") prepended as "[dorm] ..." to every text and
    video caption, so multiple deployments writing to the same chat are distinguishable.
    """

    def __init__(self, token: str, chat_id: str, location: str = ""):
        self.token = token
        self.chat_id = chat_id
        self.location = location.strip()
        self.base = f"https://api.telegram.org/bot{token}"
        # Track dispatched send threads so close() can wait for in-flight uploads
        self._threads: list[threading.Thread] = []
        self._threads_lock = threading.Lock()

    @classmethod
    def from_env(
        cls, env_path: Path | None = None, location_override: str | None = None
    ) -> "TelegramNotifier | None":
        if env_path and env_path.exists():
            print(f"[telegram] loading credentials from {env_path}")
            load_dotenv(env_path)
        else:
            print(f"[telegram] no .env at {env_path}, falling back to process environment")
            load_dotenv()
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID")
        location = (location_override or os.environ.get("LOCATION", "")).strip()
        print(
            f"[telegram] token present: {bool(token)}, chat_id present: {bool(chat_id)}, "
            f"location: {location or '(none)'}"
        )
        if not token or not chat_id:
            return None
        return cls(token, chat_id, location=location)

    def _decorate(self, text: str) -> str:
        return f"[{self.location}] {text}" if self.location else text

    def _dispatch(self, target, args: tuple) -> None:
        t = threading.Thread(target=target, args=args, daemon=True)
        with self._threads_lock:
            # Prune finished threads so the list doesn't grow without bound
            self._threads = [x for x in self._threads if x.is_alive()]
            self._threads.append(t)
        t.start()

    def send_text(self, text: str) -> None:
        self._dispatch(self._send_text, (self._decorate(text),))

    def send_video(self, path: Path, caption: str = "") -> None:
        self._dispatch(self._send_video, (path, self._decorate(caption)))

    def close(self, timeout: float = 30.0) -> None:
        """Wait for in-flight sends to finish. Call before the process exits.

        Send threads are daemons, so they are killed the instant the interpreter exits —
        without this the final event clip (dispatched right before shutdown) is often never
        actually uploaded. Bounded by `timeout` so a hung network can't block exit forever.
        """
        with self._threads_lock:
            threads = [t for t in self._threads if t.is_alive()]
        deadline = time.monotonic() + timeout
        for t in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            t.join(remaining)

    def _send_text(self, text: str) -> None:
        try:
            r = requests.post(
                f"{self.base}/sendMessage",
                data={"chat_id": self.chat_id, "text": text},
                timeout=SEND_TIMEOUT,
            )
            if not r.ok:
                print(f"[telegram] sendMessage failed: {r.status_code} {r.text[:200]}")
        except Exception as e:
            print(f"[telegram] sendMessage error: {e}")

    def _send_video(self, path: Path, caption: str) -> None:
        try:
            if not path.exists():
                print(f"[telegram] video missing: {path}")
                return
            size = path.stat().st_size
            if size > MAX_UPLOAD_BYTES:
                self._send_text(
                    f"{caption}\n(video {size / 1024 / 1024:.1f} MB exceeds Telegram's 50 MB "
                    f"upload limit, file kept locally: {path.name})"
                )
                return
            with path.open("rb") as f:
                r = requests.post(
                    f"{self.base}/sendVideo",
                    data={"chat_id": self.chat_id, "caption": caption},
                    files={"video": (path.name, f, "video/mp4")},
                    timeout=UPLOAD_TIMEOUT,
                )
            if not r.ok:
                print(f"[telegram] sendVideo failed: {r.status_code} {r.text[:200]}")
        except Exception as e:
            print(f"[telegram] sendVideo error: {e}")
