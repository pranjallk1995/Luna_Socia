"""Her text when a medicine tracked in Luna Vita is due (app/reminders.py)."""

import asyncio
import unittest

from app.reminders import MedicineReminders, fallback_text, late_doses, medicine_list
from tests.test_socia import MemoryStore

ATORVASTATIN = {"id": 1, "name": "Atorvastatin 5 mg", "timing": "at bed time", "remind_at": "22:00", "taken": None}
VITAMIN = {"id": 2, "name": "Vitamin D3", "timing": None, "remind_at": "22:00", "taken": None}


class ReminderStore(MemoryStore):
    """MemoryStore with who texts, and the doses texted about."""

    def __init__(self):
        super().__init__()
        self.chosen = None
        self.texted: dict[str, dict[int, int]] = {}

    def reminders_from(self):
        mine = {c["id"]: sum(1 for m in self.messages if m["role"] == "user"
                             and any(chat["id"] == m["chat_id"] and chat["companion_id"] == c["id"] for chat in self.chats_))
                for c in self.companions_}
        most = max(mine, key=lambda key: (mine[key], -key), default=None)
        return {"chosen": self.chosen, "companion": self.chosen or most}

    def set_reminders_from(self, companion_id):
        self.chosen = companion_id

    def reminded(self, day):
        return set(self.texted.get(day, {}))

    def note_reminded(self, day, medicine_ids, message_id):
        for medicine_id in medicine_ids:
            self.texted.setdefault(day, {}).setdefault(medicine_id, message_id)


class FakeApps:
    def __init__(self, due, connected=True):
        self.due, self.is_connected, self.calls = due, connected, []

    async def connected(self):
        return self.is_connected

    async def call_json(self, key, tool, arguments):
        self.calls.append((key, tool, arguments))
        return self.due


class FakeOllama:
    def __init__(self, text="Babe 💊 your Atorvastatin 5 mg, now please!", fails=False):
        self.text, self.fails, self.asked = text, fails, []

    async def chat(self, messages, tools=None, seeing=False, think=False):
        self.asked.append(messages)
        if self.fails:
            raise RuntimeError("Ollama is away")
        yield {"text": self.text}


def due(*medicines, time="22:01", day="2026-12-08"):
    return {"day": day, "time": time, "medicines": [dict(medicine) for medicine in medicines]}


class ReminderTests(unittest.TestCase):
    def setUp(self):
        self.store = ReminderStore()
        self.store.set_owner_profile("Pranjall", "")
        luna = self.store.create_companion("Luna", {}, "af_heart")
        sophia = self.store.create_companion("Sophia", {}, "af_heart")
        self.luna, self.sophia = luna["id"], sophia["id"]
        # Most of his messages are to Luna.
        talk = self.store.create_chat(self.luna)
        for text in ("hi", "how was your day", "night!"):
            self.store.add_message(talk["id"], "user", text)
        self.store.add_message(self.store.create_chat(self.sophia)["id"], "user", "hey")

    def check(self, apps, ollama=None, busy=False):
        reminders = MedicineReminders(self.store, apps, ollama or FakeOllama(), lambda: busy)
        return asyncio.run(reminders.check())

    def test_late_doses_are_past_their_time_not_logged_and_not_texted_yet(self):
        self.assertEqual(late_doses(due(ATORVASTATIN, time="21:59"), set()), [])
        self.assertEqual([m["id"] for m in late_doses(due(ATORVASTATIN, time="22:00"), set())], [1])
        self.assertEqual(late_doses(due({**ATORVASTATIN, "taken": True}), set()), [])
        self.assertEqual(late_doses(due({**ATORVASTATIN, "taken": False}), set()), [])
        self.assertEqual(late_doses(due(ATORVASTATIN), {1}), [])
        self.assertEqual(medicine_list([ATORVASTATIN, VITAMIN, {"name": "C"}]), "Atorvastatin 5 mg, Vitamin D3 and C")
        self.assertIn("Atorvastatin 5 mg and Vitamin D3", fallback_text([ATORVASTATIN, VITAMIN], "Pranjall"))

    def test_the_one_he_chats_with_most_texts_once_in_her_latest_chat(self):
        ollama = FakeOllama()
        sent = self.check(FakeApps(due(ATORVASTATIN, VITAMIN)), ollama)
        chat = self.store.chats(self.luna)[0]
        self.assertEqual((sent["chat_id"], sent["role"], sent["content"]), (chat["id"], "luna", ollama.text))
        # In her own words: her persona, and a note naming every late medicine and when it is taken.
        system, note = ollama.asked[0]
        self.assertEqual(system["role"], "system")
        self.assertIn("Luna", system["content"])
        self.assertIn("Atorvastatin 5 mg and Vitamin D3", note["content"])
        self.assertIn("at bed time", note["content"])
        self.assertIn("10:01 PM", note["content"])
        # A minute later, nothing more.
        self.assertIsNone(self.check(FakeApps(due(ATORVASTATIN, VITAMIN, time="22:02"))))
        self.assertEqual(self.store.reminded("2026-12-08"), {1, 2})
        # The next day is a new day.
        self.assertIsNotNone(self.check(FakeApps(due(ATORVASTATIN, day="2026-12-09"))))

    def test_his_choice_texts_instead(self):
        self.store.set_reminders_from(self.sophia)
        sent = self.check(FakeApps(due(ATORVASTATIN)))
        self.assertEqual(sent["chat_id"], self.store.chats(self.sophia)[0]["id"])

    def test_a_girlfriend_without_chats_starts_one(self):
        quiet = self.store.create_companion("Maya", {}, "af_heart")
        self.store.set_reminders_from(quiet["id"])
        sent = self.check(FakeApps(due(ATORVASTATIN)))
        chat = self.store.chats(quiet["id"])[0]
        self.assertEqual((sent["chat_id"], chat["title"]), (chat["id"], "Your medicines"))

    def test_without_her_model_a_plain_text_still_reminds(self):
        sent = self.check(FakeApps(due(ATORVASTATIN)), FakeOllama(fails=True))
        self.assertEqual(sent["content"], fallback_text([ATORVASTATIN], "Pranjall"))
        self.assertEqual(self.check(FakeApps(due(VITAMIN)), FakeOllama(text="  "))["content"], fallback_text([VITAMIN], "Pranjall"))

    def test_nothing_while_she_answers_without_the_apps_or_when_nothing_is_late(self):
        apps = FakeApps(due(ATORVASTATIN))
        self.assertIsNone(self.check(apps, busy=True))
        self.assertEqual(apps.calls, [])
        self.assertIsNone(self.check(FakeApps(due(ATORVASTATIN), connected=False)))
        self.assertIsNone(self.check(FakeApps(due(ATORVASTATIN, time="21:00"))))
        self.assertIsNone(self.check(FakeApps(due())))
        # Asked as Vita's tool for today.
        self.check(apps)
        self.assertEqual(apps.calls, [("vita", "get_medicines_due", {})])


if __name__ == "__main__":
    unittest.main()
