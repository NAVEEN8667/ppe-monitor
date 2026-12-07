"""
notifier.py
-----------
Telegram notification backend behind a thin Notifier interface.

Phase 4 — Live alerts

The notifier is a no-op if TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID are
not set as environment variables.  It enforces a per-(track_id, item)
cooldown so one worker cannot spam alerts.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, Optional, Tuple

log = logging.getLogger(__name__)


class Notifier:
    """
    Sends violation alerts to Telegram.

    Reads credentials from environment variables:
        TELEGRAM_BOT_TOKEN  — bot API token from @BotFather
        TELEGRAM_CHAT_ID    — chat or group ID to receive messages

    If either variable is missing, all send() calls are silently dropped.

    Args:
        cooldown_seconds: Minimum gap between alerts for the same
                          (track_id, item) pair.
    """

    def __init__(self, cooldown_seconds: float = 60.0) -> None:
        self._token   = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self._chat_id = os.environ.get("TELEGRAM_CHAT_ID",    "").strip()
        self._cooldown = cooldown_seconds
        self._last_sent: Dict[Tuple[int, str], float] = {}

        if self._token and self._chat_id:
            log.info("Telegram notifier active (chat_id=%s)", self._chat_id)
        else:
            log.info(
                "Telegram notifier disabled — "
                "set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to enable."
            )

    @property
    def enabled(self) -> bool:
        return bool(self._token and self._chat_id)

    def send(
        self,
        track_id: int,
        item: str,
        session_name: str = "",
        snapshot_path: Optional[str] = None,
    ) -> None:
        """
        Send a violation alert.  Does nothing if disabled or in cooldown.

        Args:
            track_id:      Stable worker ID.
            item:          Missing PPE item name.
            session_name:  Human-readable session / project name.
            snapshot_path: Optional path to a violation snapshot image.
        """
        if not self.enabled:
            return

        key = (track_id, item)
        now = time.monotonic()
        last = self._last_sent.get(key, 0.0)
        if now - last < self._cooldown:
            log.debug("Telegram cooldown active for worker %d / %s", track_id, item)
            return

        self._last_sent[key] = now

        text = (
            f"⚠️ *PPE Violation Detected*\n"
            f"Worker ID: `{track_id}`\n"
            f"Missing: *{item.upper()}*\n"
            f"Session: {session_name or 'unknown'}"
        )

        try:
            import requests  # imported lazily so the module loads without it
            url = f"https://api.telegram.org/bot{self._token}"

            if snapshot_path and os.path.exists(snapshot_path):
                with open(snapshot_path, "rb") as img:
                    resp = requests.post(
                        f"{url}/sendPhoto",
                        data={"chat_id": self._chat_id, "caption": text, "parse_mode": "Markdown"},
                        files={"photo": img},
                        timeout=10,
                    )
            else:
                resp = requests.post(
                    f"{url}/sendMessage",
                    json={"chat_id": self._chat_id, "text": text, "parse_mode": "Markdown"},
                    timeout=10,
                )

            if not resp.ok:
                log.warning("Telegram send failed: %s", resp.text)
            else:
                log.info("Telegram alert sent: worker %d / %s", track_id, item)

        except Exception as exc:
            log.error("Telegram send error: %s", exc)
