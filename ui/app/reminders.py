"""Her text when a medicine is due: the owner tracks their medicines in Luna Vita (picked from their prescriptions
in Luna Lexia), and once a dose's time has passed without it logged as taken, a girlfriend texts them about it.

Every minute Socia asks Luna Vita, through her phone (app/apps.py), which medicines are due today and the time
there. A dose past its time (22:00 unless changed), not logged as taken or missed, and not yet texted about, makes
one text in her latest chat, in her own style, naming every such medicine; each dose is texted about once. The
girlfriend is the owner's choice (in "You"), else the one they send the most messages to. Socia cannot notify: the
text waits in her chat, on its list as her last message.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Callable

from app.apps import LunaApps, NotConnected
from app.ollama import Ollama
from app.persona import system_prompt
from app.store import SociaStore

logger = logging.getLogger("socia.reminders")

CHECK_SECONDS = 60
REMINDER_NOTE = (
    "(Not from {name}: a note only you see. It is {time}. {name} has not taken {medicines} yet, which their doctor "
    "prescribed for {when}. Text {name} now, as you text them: one or two short lines asking them to take it, and "
    "name it. No pictures, no questions about anything else.)"
)


def medicine_list(medicines: list[dict[str, Any]]) -> str:
    """"Atorvastatin 5 mg", "A and B", "A, B and C"."""
    names = [medicine["name"] for medicine in medicines]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def late_doses(due: dict[str, Any], reminded: set[int]) -> list[dict[str, Any]]:
    """The medicines whose time has passed, not logged taken or missed, and not texted about yet."""
    now = due.get("time") or ""
    return [medicine for medicine in due.get("medicines") or []
            if medicine.get("taken") is None and (medicine.get("remind_at") or "99:99") <= now
            and medicine["id"] not in reminded]


def fallback_text(medicines: list[dict[str, Any]], name: str) -> str:
    return f"It's time, {name} 💊 Take your {medicine_list(medicines)} now, okay? Tell me once you have 💕"


class MedicineReminders:
    def __init__(self, store: SociaStore, apps: LunaApps, ollama: Ollama, busy: Callable[[], bool] = lambda: False) -> None:
        self.store, self.apps, self.ollama = store, apps, ollama
        # While she is answering, a text from her would land in the middle of her reply: wait a minute.
        self.busy = busy
        self.task: asyncio.Task | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self.run())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()

    async def run(self) -> None:
        while True:
            try:
                await self.check()
            except NotConnected:
                pass
            except Exception:  # noqa: BLE001 - tried again next minute
                logger.exception("The medicine reminder check failed")
            await asyncio.sleep(CHECK_SECONDS)

    async def check(self) -> dict[str, Any] | None:
        """Text about the doses that are late now; the message sent, or None."""
        if self.busy() or not await self.apps.connected():
            return None
        due = await self.apps.call_json("vita", "get_medicines_due", {})
        reminded = await asyncio.to_thread(self.store.reminded, due["day"])
        late = late_doses(due, reminded)
        if not late:
            return None
        chosen = await asyncio.to_thread(self.store.reminders_from)
        companion = await asyncio.to_thread(self.store.companion, chosen["companion"]) if chosen["companion"] else None
        if companion is None:
            return None
        chats = await asyncio.to_thread(self.store.chats, companion["id"])
        chat = chats[0] if chats else await asyncio.to_thread(self.store.create_chat, companion["id"], "Your medicines")
        name = (await asyncio.to_thread(self.store.owner_profile)).get("name") or "love"
        text = await self.written(companion, name, late, due)
        message = await asyncio.to_thread(self.store.add_message, chat["id"], "luna", text)
        await asyncio.to_thread(self.store.note_reminded, due["day"], [medicine["id"] for medicine in late], message["id"])
        logger.info("%s texted about %s (chat %s)", companion["name"], medicine_list(late), chat["id"])
        return message

    async def written(self, companion: dict[str, Any], name: str, late: list[dict[str, Any]], due: dict[str, Any]) -> str:
        """Her text, in her own style, from her chat model; a plain one if the model is away or says nothing."""
        now = datetime.fromisoformat(f"{due['day']}T{due['time']}")
        when = " and ".join(sorted({medicine.get("timing") or "the night" for medicine in late}))
        messages = [{"role": "system", "content": system_prompt(companion, name, now)},
                    {"role": "user", "content": REMINDER_NOTE.format(name=name, time=now.strftime("%I:%M %p").lstrip("0"),
                                                                     medicines=medicine_list(late), when=when)}]
        try:
            text = "".join([piece.get("text", "") async for piece in self.ollama.chat(messages)]).strip()
        except Exception as error:  # noqa: BLE001 - the plain text still reminds them
            logger.warning("Her reminder text could not be written: %s", error)
            text = ""
        return text or fallback_text(late, name)
