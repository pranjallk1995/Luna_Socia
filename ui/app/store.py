"""The girlfriends and every conversation with them, kept in Socia's own database (lunasocia).

Each girlfriend (a companion) has her own persona, voice, memory and chats. Every chat is
kept, with all its messages, so her memory can draw on them. Chats imported from ChatGPT or
Claude are kept too: she reads them for what to remember, and they are the training data
for her own fine-tuned model later. Image files live on the data volume; the database keeps
their names, their chat and how they came about.
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.persona import dashed

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id BIGSERIAL PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS images (
    id BIGSERIAL PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('photo', 'generated')),
    file TEXT NOT NULL,
    prompt TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('user', 'luna')),
    content TEXT NOT NULL DEFAULT '',
    image_id BIGINT REFERENCES images(id) ON DELETE SET NULL,
    -- What the vision model saw in a photo sent to Luna, which is how she "sees" it.
    photo_note TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE images ADD COLUMN IF NOT EXISTS chat_id BIGINT REFERENCES chats(id) ON DELETE CASCADE;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS chat_id BIGINT REFERENCES chats(id) ON DELETE CASCADE;
-- Before chats, there was one continuing conversation: it becomes the first chat.
DO $$
DECLARE earlier BIGINT;
BEGIN
    IF EXISTS (SELECT 1 FROM messages WHERE chat_id IS NULL) OR EXISTS (SELECT 1 FROM images WHERE chat_id IS NULL) THEN
        INSERT INTO chats (title, created_at, updated_at) VALUES (
            COALESCE((SELECT left(content, 60) FROM messages
                      WHERE chat_id IS NULL AND role = 'user' AND content <> '' ORDER BY id LIMIT 1),
                     'Earlier conversation'),
            COALESCE((SELECT min(created_at) FROM messages WHERE chat_id IS NULL), now()),
            COALESCE((SELECT max(created_at) FROM messages WHERE chat_id IS NULL), now()))
        RETURNING id INTO earlier;
        UPDATE messages SET chat_id = earlier WHERE chat_id IS NULL;
        UPDATE images SET chat_id = earlier WHERE chat_id IS NULL;
    END IF;
END $$;
ALTER TABLE images ALTER COLUMN chat_id SET NOT NULL;
ALTER TABLE messages ALTER COLUMN chat_id SET NOT NULL;
DROP INDEX IF EXISTS messages_created;
CREATE INDEX IF NOT EXISTS messages_chat ON messages (chat_id, id DESC);
CREATE INDEX IF NOT EXISTS images_chat ON images (chat_id, id DESC);
CREATE INDEX IF NOT EXISTS chats_updated ON chats (updated_at DESC);

CREATE TABLE IF NOT EXISTS companions (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    -- How she texts: style, reply length, emoji, language and what the owner wrote about her.
    persona JSONB NOT NULL DEFAULT '{}',
    voice TEXT NOT NULL DEFAULT 'af_heart',
    -- What she remembers about the owner, distilled from imported chats; the owner can edit it.
    memory TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE chats ADD COLUMN IF NOT EXISTS companion_id BIGINT REFERENCES companions(id) ON DELETE CASCADE;
-- Before there could be several, every chat was with Luna: she becomes the first girlfriend.
DO $$
DECLARE luna BIGINT;
BEGIN
    IF EXISTS (SELECT 1 FROM chats WHERE companion_id IS NULL) THEN
        SELECT id INTO luna FROM companions ORDER BY id LIMIT 1;
        IF luna IS NULL THEN
            INSERT INTO companions (name, created_at) VALUES ('Luna', (SELECT min(created_at) FROM chats))
            RETURNING id INTO luna;
        END IF;
        UPDATE chats SET companion_id = luna WHERE companion_id IS NULL;
    END IF;
END $$;
ALTER TABLE chats ALTER COLUMN companion_id DROP DEFAULT;
ALTER TABLE chats ALTER COLUMN companion_id SET NOT NULL;
-- Who named a chat: '' not yet (its first message stands in), 'auto' the model, 'owner' by hand.
ALTER TABLE chats ADD COLUMN IF NOT EXISTS named TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS chats_companion ON chats (companion_id, updated_at DESC);

-- Conversations imported from ChatGPT or Claude: read once for facts, kept for training.
CREATE TABLE IF NOT EXISTS memory_sources (
    id BIGSERIAL PRIMARY KEY,
    companion_id BIGINT NOT NULL REFERENCES companions(id) ON DELETE CASCADE,
    source TEXT NOT NULL CHECK (source IN ('chatgpt', 'claude')),
    external_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    messages JSONB NOT NULL,
    started_at TIMESTAMPTZ,
    -- What the model found in it; NULL until read. merged: folded into the companion's memory.
    facts TEXT,
    merged BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (companion_id, source, external_id)
);
-- What she wrote down to remember in a chat (a secret she picked for a game, the score, a plan); only she reads it.
ALTER TABLE chats ADD COLUMN IF NOT EXISTS notes TEXT NOT NULL DEFAULT '';
-- An emoji the other one put on this message: the owner on hers, she on the owner's.
ALTER TABLE messages ADD COLUMN IF NOT EXISTS reaction TEXT;
CREATE INDEX IF NOT EXISTS memory_sources_unread ON memory_sources (companion_id, id) WHERE facts IS NULL;
-- The Luna apps she used for a reply: [{"app": "vibia", "tool": "play_tracks"}, ...].
ALTER TABLE messages ADD COLUMN IF NOT EXISTS apps JSONB;
-- When the owner last changed the words of one of their messages; she reads the new words.
ALTER TABLE messages ADD COLUMN IF NOT EXISTS edited_at TIMESTAMPTZ;
-- What she saved while writing this reply: [{"about": "them" | "me", "fact": "...", "forgotten": true?}].
-- A fact the owner took back out stays here, marked forgotten: a wrong one to learn from.
ALTER TABLE messages ADD COLUMN IF NOT EXISTS remembered JSONB;
-- The earlier message in the chat this one answers, quoted above it; a quoted message that is deleted leaves none.
ALTER TABLE messages ADD COLUMN IF NOT EXISTS reply_to BIGINT REFERENCES messages(id) ON DELETE SET NULL;
-- The name a picture has among the owner's hidden images in Luna Visia, once saved there.
ALTER TABLE images ADD COLUMN IF NOT EXISTS visia_hidden TEXT;
-- Documents (PDFs) the owner sends in a chat: the file, its name as sent, what its text says (which she reads),
-- and its name among the owner's hidden documents in Luna Lexia, once saved there.
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    chat_id BIGINT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    file TEXT NOT NULL,
    title TEXT NOT NULL,
    pages INTEGER,
    text TEXT NOT NULL DEFAULT '',
    lexia_hidden TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE messages ADD COLUMN IF NOT EXISTS document_id BIGINT REFERENCES documents(id) ON DELETE SET NULL;
-- A photo the owner sent, once saved among their hidden documents in Luna Lexia (a bill, an ID).
ALTER TABLE images ADD COLUMN IF NOT EXISTS lexia_hidden TEXT;
-- Socia's sign-in to the owner's Luna apps: its OAuth client at Sentia's sign-on and the
-- tokens the owner approved. One row; no refresh token means not connected.
CREATE TABLE IF NOT EXISTS apps_connection (
    singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
    client_id TEXT NOT NULL,
    client_secret TEXT,
    redirect_uri TEXT NOT NULL,
    access_token TEXT,
    refresh_token TEXT,
    access_expires DOUBLE PRECISION,
    connected_at TIMESTAMPTZ
);
-- Her own chats are read for lasting facts too, once quiet: 'socia' sources, and each chat's last message read.
ALTER TABLE memory_sources DROP CONSTRAINT IF EXISTS memory_sources_source_check;
ALTER TABLE memory_sources ADD CONSTRAINT memory_sources_source_check CHECK (source IN ('chatgpt', 'claude', 'socia'));
ALTER TABLE chats ADD COLUMN IF NOT EXISTS remembered_to BIGINT NOT NULL DEFAULT 0;
-- Each line of her memory of the owner, as she reads it: its embedding (to find it when a message is about it),
-- its kind from her chat model ('' not sorted yet, 'core' always read, 'detail' read when a message brings it up,
-- 'junk' never read) and every time she read it, from when she learnt it. The memory text stays what the owner
-- sees and edits; a row whose line is no longer in it is dropped.
CREATE TABLE IF NOT EXISTS memory_lines (
    companion_id BIGINT NOT NULL REFERENCES companions(id) ON DELETE CASCADE,
    line TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    vector BYTEA NOT NULL,
    recalls TIMESTAMPTZ[] NOT NULL DEFAULT ARRAY[now()],
    PRIMARY KEY (companion_id, line)
);
-- The embedding model of each line's vector: a line from an earlier model is embedded again, keeping its kind and
-- recalls ('' is the ONNX copy of Qwen3-Embedding 0.6B that Socia ran herself before Ollama's).
ALTER TABLE memory_lines ADD COLUMN IF NOT EXISTS embedded_by TEXT NOT NULL DEFAULT '';

-- Which of her other pictures (references/<name>) each picture of her was made with, and when: the fewer and the
-- longer ago, the sooner one is used again, and one in a picture the owner liked a little sooner (app/poses.py).
CREATE TABLE IF NOT EXISTS picture_references (
    companion_id BIGINT NOT NULL REFERENCES companions(id) ON DELETE CASCADE,
    reference TEXT NOT NULL,
    image_id BIGINT REFERENCES images(id) ON DELETE SET NULL,
    used_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS picture_references_companion ON picture_references (companion_id, reference);

-- The owner as every girlfriend knows them: the name she calls them ('' for their sign-in's first
-- name) and what they wrote about themselves. One row.
CREATE TABLE IF NOT EXISTS owner_profile (
    singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
    name TEXT NOT NULL DEFAULT '',
    about TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Who texts the owner when a medicine they track in Luna Vita is due: none chosen, the one they chat with most.
ALTER TABLE owner_profile ADD COLUMN IF NOT EXISTS reminders_from BIGINT REFERENCES companions(id) ON DELETE SET NULL;
-- Doses she has texted about, so each one is a text once.
CREATE TABLE IF NOT EXISTS medicine_reminders (
    day DATE NOT NULL,
    medicine_id BIGINT NOT NULL,
    message_id BIGINT REFERENCES messages(id) ON DELETE SET NULL,
    sent_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (day, medicine_id)
);
"""

COMPANION_COLUMNS = """c.*, stats.chats, stats.last_active, mem.sources, mem.read"""
COMPANION_STATS = """
LEFT JOIN LATERAL (SELECT count(*) AS chats, max(updated_at) AS last_active FROM chats
                   WHERE companion_id = c.id) stats ON true
LEFT JOIN LATERAL (SELECT count(*) AS sources, count(facts) AS read FROM memory_sources
                   WHERE companion_id = c.id AND source <> 'socia') mem ON true"""

# Her memory, held for the transaction that changes it.
LOCK_MEMORY = "SELECT memory FROM companions WHERE id = %s FOR UPDATE"
SAVE_MEMORY = "UPDATE companions SET memory = %s, updated_at = now() WHERE id = %s"


def without_fact(text: str, about: str, fact: str) -> tuple[str, bool]:
    """Her memory (about "them": a "- fact" line) or her bio (about "me": a sentence) without one fact she
    saved, and whether it was there. Matched as it was saved, ignoring case."""
    fact = fact.removeprefix("- ").strip()
    if not fact:
        return text, False
    if about == "them":
        lines = text.splitlines()
        kept = [line for line in lines if line.removeprefix("- ").strip().casefold() != fact.casefold()]
        return "\n".join(kept), len(kept) < len(lines)
    sentence = fact[0].upper() + fact[1:]
    if not sentence.endswith((".", "!", "?")):
        sentence += "."
    at = text.casefold().find(sentence.casefold())
    if at < 0:
        return text, False
    rest = text[:at] + text[at + len(sentence):]
    # The sentence's own line goes with it; inside a line, one space is left between its neighbours.
    lines = [" ".join(line.split()) for line in rest.splitlines()]
    return "\n".join(line for line in lines if line.strip("- ")), True


def with_line_replaced(memory: str, old: str, new: str) -> tuple[str, bool]:
    """Her memory with the line ``old`` (matched ignoring case and its "- ") changed to ``new``, in its place; and
    whether ``old`` was there. A correction keeps the fact where it was, so the list keeps its order."""
    old, new = old.removeprefix("- ").strip(), "- " + new.removeprefix("- ").strip()
    lines, found = [], False
    for line in memory.splitlines():
        if not found and line.removeprefix("- ").strip().casefold() == old.casefold():
            lines.append(new)
            found = True
        else:
            lines.append(line)
    return "\n".join(lines), found


def undone(memory: str, item: dict[str, Any]) -> tuple[str, bool]:
    """Her memory with one change she made taken back: a correction turned back into the line it replaced, a line
    she forgot put back at the end, or a fact she saved taken out; and whether the change was still there."""
    fact = item.get("fact") or ""
    if item.get("replaced"):
        return with_line_replaced(memory, fact, item["replaced"])
    if item.get("forgot"):
        lines = [line for line in memory.splitlines() if line.strip()]
        line = "- " + fact.removeprefix("- ").strip()
        if line.casefold() in (existing.casefold() for existing in lines):
            return memory, False
        return "\n".join([*lines, line]), True
    return without_fact(memory, "them", fact)


MESSAGE_COLUMNS = """m.id, m.chat_id, m.role, m.content, m.image_id, m.photo_note, m.reaction, m.apps, m.created_at, m.edited_at, m.remembered,
                     i.kind AS image_kind, i.prompt AS image_prompt, i.file AS image_file, i.visia_hidden AS image_visia_hidden,
                     i.lexia_hidden AS image_lexia_hidden, m.document_id, d.title AS document_title,
                     d.pages AS document_pages, d.text AS document_text, d.lexia_hidden AS document_lexia_hidden,
                     m.reply_to, r.role AS reply_role, r.content AS reply_content, r.image_id AS reply_image_id,
                     r.photo_note AS reply_photo_note, ri.kind AS reply_image_kind, ri.prompt AS reply_image_prompt"""
# A message with its picture, and the message it replies to with that one's picture.
MESSAGE_FROM = ("messages m LEFT JOIN images i ON i.id = m.image_id LEFT JOIN documents d ON d.id = m.document_id "
                "LEFT JOIN messages r ON r.id = m.reply_to LEFT JOIN images ri ON ri.id = r.image_id")


class SociaStore:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def connect(self) -> psycopg.Connection:
        return psycopg.connect(self.database_url, row_factory=dict_row, autocommit=True)

    def initialize(self) -> None:
        with self.connect() as db:
            db.execute(SCHEMA)

    # Girlfriends

    def create_companion(self, name: str, persona: dict[str, Any], voice: str) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute("INSERT INTO companions (name, persona, voice) VALUES (%s, %s, %s) RETURNING id",
                             (name, Jsonb(persona), voice)).fetchone()
        return self.companion(row["id"])

    def companion(self, companion_id: int) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute(f"SELECT {COMPANION_COLUMNS} FROM companions c {COMPANION_STATS} WHERE c.id = %s",
                              (companion_id,)).fetchone()

    def companions(self) -> list[dict[str, Any]]:
        """Every girlfriend, the one talked to most recently first."""
        with self.connect() as db:
            return db.execute(f"SELECT {COMPANION_COLUMNS} FROM companions c {COMPANION_STATS} "
                              "ORDER BY COALESCE(stats.last_active, c.created_at) DESC, c.id DESC").fetchall()

    def update_companion(self, companion_id: int, fields: dict[str, Any]) -> dict[str, Any] | None:
        """Change her name, persona, voice or memory; fields holds only what changes."""
        allowed = {key: Jsonb(value) if key == "persona" else value for key, value in fields.items()
                   if key in ("name", "persona", "voice", "memory")}
        if allowed:
            sets = ", ".join(f"{key} = %({key})s" for key in allowed)
            with self.connect() as db:
                db.execute(f"UPDATE companions SET {sets}, updated_at = now() WHERE id = %(id)s",
                           {**allowed, "id": companion_id})
        return self.companion(companion_id)

    def delete_companion(self, companion_id: int) -> list[str] | None:
        """Forget her and all her chats; returns their image files, or None if there is no such companion."""
        with self.connect() as db:
            files = [row["file"] for row in db.execute(
                "SELECT i.file FROM images i JOIN chats c ON c.id = i.chat_id WHERE c.companion_id = %s "
                "UNION ALL SELECT d.file FROM documents d JOIN chats c ON c.id = d.chat_id WHERE c.companion_id = %s",
                (companion_id, companion_id)).fetchall()]
            deleted = db.execute("DELETE FROM companions WHERE id = %s RETURNING id", (companion_id,)).fetchone()
        return files if deleted else None

    def oldest_companion(self) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT id FROM companions ORDER BY id LIMIT 1").fetchone()
        return self.companion(row["id"]) if row else None

    # What she remembers: imported chats, read one at a time for facts.

    def add_memory_sources(self, companion_id: int, source: str, conversations: list[dict[str, Any]]) -> int:
        """Keep imported conversations; ones imported before are skipped. Returns how many are new."""
        added = 0
        with self.connect() as db:
            for conversation in conversations:
                row = db.execute(
                    "INSERT INTO memory_sources (companion_id, source, external_id, title, messages, started_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
                    (companion_id, source, conversation["id"], conversation["title"],
                     Jsonb(conversation["messages"]), conversation.get("started_at"))).fetchone()
                added += row is not None
        return added

    def quiet_chats(self, quiet_seconds: float) -> list[dict[str, Any]]:
        """Chats with owner messages not yet read for her memory, quiet for ``quiet_seconds``, oldest first."""
        with self.connect() as db:
            return db.execute(
                """SELECT c.id, c.companion_id, c.title, c.remembered_to FROM chats c
                   WHERE EXISTS (SELECT 1 FROM messages m WHERE m.chat_id = c.id AND m.role = 'user'
                                 AND m.id > c.remembered_to)
                     AND (SELECT max(created_at) FROM messages m WHERE m.chat_id = c.id)
                         < now() - make_interval(secs => %s)
                   ORDER BY c.updated_at""", (quiet_seconds,)).fetchall()

    def chat_source(self, chat: dict[str, Any], limit: int) -> int:
        """The owner's messages after the last ones read, with what their photos showed, kept as a 'socia' source
        to read for facts; the chat is marked read up to its last message. Returns how many messages."""
        with self.connect() as db, db.transaction():
            rows = db.execute(
                "SELECT id, role, content, photo_note, created_at FROM messages WHERE chat_id = %s AND id > %s "
                "ORDER BY id LIMIT %s", (chat["id"], chat["remembered_to"], limit)).fetchall()
            if not rows:
                return 0
            # Both sides: the owner's words (with what their photos showed) and hers, for what she says of herself.
            messages = [{"role": row["role"], "text": " ".join(part for part in [
                row["content"] or "", f"[with a photo: {row['photo_note']}]" if row["photo_note"] else ""] if part)}
                for row in rows if row["content"] or row["photo_note"]]
            last = rows[-1]
            if messages:
                db.execute(
                    "INSERT INTO memory_sources (companion_id, source, external_id, title, messages, started_at) "
                    "VALUES (%s, 'socia', %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (chat["companion_id"], f"chat-{chat['id']}-{last['id']}", chat["title"] or "",
                     Jsonb(messages), last["created_at"]))
            db.execute("UPDATE chats SET remembered_to = %s WHERE id = %s", (last["id"], chat["id"]))
            return len(messages)

    def remember(self, companion_id: int, fact: str, limit: int) -> bool:
        """A fact she chose to remember, added to her memory unless she has it; the oldest lines go past
        ``limit``. False when she already had it."""
        line = "- " + fact.removeprefix("- ").strip()
        with self.connect() as db, db.transaction():
            row = db.execute(LOCK_MEMORY, (companion_id,)).fetchone()
            if row is None:
                return False
            lines = [l for l in row["memory"].splitlines() if l.strip()]
            if line.casefold() in (l.casefold() for l in lines):
                return False
            lines.append(line)
            while len(lines) > 1 and len("\n".join(lines)) > limit:
                lines.pop(0)
            db.execute(SAVE_MEMORY,
                       ("\n".join(lines), companion_id))
            return True

    def correct(self, companion_id: int, old: str, new: str) -> bool:
        """Change a line of her memory to the fact that corrects it, in its place; False if the line is gone."""
        with self.connect() as db, db.transaction():
            row = db.execute(LOCK_MEMORY, (companion_id,)).fetchone()
            if row is None:
                return False
            memory, found = with_line_replaced(row["memory"], old, new)
            if found:
                db.execute(SAVE_MEMORY, (memory, companion_id))
                # The old line's embedding and sort go with it; recall embeds and sorts the new one.
                db.execute("DELETE FROM memory_lines WHERE companion_id = %s AND lower(line) = lower(%s)",
                           (companion_id, old.removeprefix("- ").strip()))
            return found

    def forget_line(self, companion_id: int, line: str) -> bool:
        """Take one line out of her memory, as she was told it is wrong; False if it is not there."""
        with self.connect() as db, db.transaction():
            row = db.execute(LOCK_MEMORY, (companion_id,)).fetchone()
            if row is None:
                return False
            memory, found = without_fact(row["memory"], "them", line)
            if found:
                db.execute(SAVE_MEMORY, (memory, companion_id))
                db.execute("DELETE FROM memory_lines WHERE companion_id = %s AND lower(line) = lower(%s)",
                           (companion_id, line.removeprefix("- ").strip()))
            return found

    # Her memory, line by line (app/recall.py)

    def memory_lines(self, companion_id: int) -> list[dict[str, Any]]:
        with self.connect() as db:
            return db.execute("SELECT line, kind, vector, recalls, embedded_by FROM memory_lines WHERE companion_id = %s",
                              (companion_id,)).fetchall()

    def add_memory_lines(self, companion_id: int, model: str, lines: list[tuple[str, bytes]]) -> None:
        """Each line's vector from ``model``: a new row, or a line embedded again (keeping its kind and recalls)."""
        with self.connect() as db, db.transaction():
            for line, vector in lines:
                db.execute("INSERT INTO memory_lines (companion_id, line, vector, embedded_by) VALUES (%s, %s, %s, %s) "
                           "ON CONFLICT (companion_id, line) DO UPDATE SET vector = EXCLUDED.vector, "
                           "embedded_by = EXCLUDED.embedded_by", (companion_id, line, vector, model))

    def sort_memory_line(self, companion_id: int, line: str, kind: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE memory_lines SET kind = %s WHERE companion_id = %s AND line = %s",
                       (kind, companion_id, line))

    def recalled(self, companion_id: int, lines: list[str]) -> None:
        """She read these lines for a reply: each is a little stronger."""
        with self.connect() as db:
            db.execute("UPDATE memory_lines SET recalls = array_append(recalls, now()) "
                       "WHERE companion_id = %s AND line = ANY(%s)", (companion_id, lines))

    def fade(self, companion_id: int, lines: list[str], keep: list[str]) -> None:
        """Forget these lines from her memory, and drop the rows of lines no longer in it (``keep`` is what is)."""
        gone = {line.casefold() for line in lines}
        with self.connect() as db, db.transaction():
            row = db.execute(LOCK_MEMORY, (companion_id,)).fetchone()
            if row is None:
                return
            if gone:
                kept = [l for l in row["memory"].splitlines() if l.removeprefix("- ").strip().casefold() not in gone]
                db.execute(SAVE_MEMORY,
                           ("\n".join(kept), companion_id))
            db.execute("DELETE FROM memory_lines WHERE companion_id = %s AND (line = ANY(%s) OR NOT line = ANY(%s))",
                       (companion_id, lines, keep))

    def add_to_bio(self, companion_id: int, facts: list[str], limit: int) -> list[str]:
        """What she said about herself, added to her bio (persona "about") as sentences, unless already there and
        while it stays under ``limit``; the sentences added."""
        with self.connect() as db, db.transaction():
            row = db.execute("SELECT persona FROM companions WHERE id = %s FOR UPDATE", (companion_id,)).fetchone()
            if row is None:
                return []
            about = dashed(str((row["persona"] or {}).get("about") or ""))
            added = []
            for fact in facts:
                sentence = fact.removeprefix("- ").strip()
                if not sentence:
                    continue
                sentence = sentence[0].upper() + sentence[1:]
                if not sentence.endswith((".", "!", "?")):
                    sentence += "."
                if sentence.casefold() in about.casefold() or len(about) + len(sentence) + 3 > limit:
                    continue
                about = f"{about}\n- {sentence}".strip()
                added.append(sentence)
            if added:
                db.execute("UPDATE companions SET persona = persona || jsonb_build_object('about', %s::text), "
                           "updated_at = now() WHERE id = %s", (about, companion_id))
            return added

    def unread_source(self) -> dict[str, Any] | None:
        """The next imported conversation to read, of any girlfriend."""
        with self.connect() as db:
            return db.execute("SELECT * FROM memory_sources WHERE facts IS NULL ORDER BY id LIMIT 1").fetchone()

    def set_source_facts(self, source_id: int, facts: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE memory_sources SET facts = %s WHERE id = %s", (facts, source_id))

    def unmerged_facts(self, companion_id: int) -> list[dict[str, Any]]:
        """Facts read from her imported chats but not yet in her memory, oldest chat first."""
        with self.connect() as db:
            return db.execute("SELECT id, facts FROM memory_sources WHERE companion_id = %s AND facts IS NOT NULL "
                              "AND NOT merged ORDER BY started_at NULLS FIRST, id", (companion_id,)).fetchall()

    def merge_memory(self, companion_id: int, memory: str, source_ids: list[int]) -> None:
        """Her new memory, with the chats it was made from marked as merged, in one go."""
        with self.connect() as db, db.transaction():
            db.execute(SAVE_MEMORY, (memory, companion_id))
            db.execute("UPDATE memory_sources SET merged = true WHERE id = ANY(%s)", (source_ids,))

    def forget_sources(self, companion_id: int) -> int:
        """Delete her imported chats; what she remembers from them stays until edited."""
        with self.connect() as db:
            return db.execute("DELETE FROM memory_sources WHERE companion_id = %s", (companion_id,)).rowcount

    # Chats

    def create_chat(self, companion_id: int, title: str = "") -> dict[str, Any]:
        with self.connect() as db:
            return db.execute("INSERT INTO chats (companion_id, title) VALUES (%s, %s) RETURNING *",
                              (companion_id, title)).fetchone()

    def chat(self, chat_id: int) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM chats WHERE id = %s", (chat_id,)).fetchone()

    def chats(self, companion_id: int) -> list[dict[str, Any]]:
        """Her chats, the most recently active first, with its last message."""
        with self.connect() as db:
            return db.execute(
                "SELECT c.*, last.role AS last_role, last.content AS last_content, last.image_id AS last_image_id "
                "FROM chats c LEFT JOIN LATERAL (SELECT role, content, image_id FROM messages "
                "WHERE chat_id = c.id ORDER BY id DESC LIMIT 1) last ON true "
                "WHERE c.companion_id = %s ORDER BY c.updated_at DESC, c.id DESC", (companion_id,)).fetchall()

    def rename_chat(self, chat_id: int, title: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("UPDATE chats SET title = %s, named = 'owner' WHERE id = %s RETURNING *",
                              (title, chat_id)).fetchone()

    def name_chat(self, chat_id: int, title: str) -> dict[str, Any] | None:
        """The model's name for a chat; never over one the owner chose."""
        with self.connect() as db:
            return db.execute("UPDATE chats SET title = %s, named = 'auto' WHERE id = %s AND named <> 'owner' RETURNING *",
                              (title, chat_id)).fetchone()

    def keep_name(self, chat_id: int) -> None:
        """A name the owner gave before chats were named by the model."""
        with self.connect() as db:
            db.execute("UPDATE chats SET named = 'owner' WHERE id = %s", (chat_id,))

    def unnamed_chats(self, limit: int = 20) -> list[dict[str, Any]]:
        """Chats not named yet that she has answered in, oldest first."""
        with self.connect() as db:
            return db.execute(
                "SELECT c.* FROM chats c WHERE c.named = '' AND EXISTS "
                "(SELECT 1 FROM messages m WHERE m.chat_id = c.id AND m.role = 'luna') ORDER BY c.id LIMIT %s",
                (limit,)).fetchall()

    def opening(self, chat_id: int, count: int = 6) -> list[dict[str, Any]]:
        """A chat's first messages, to name it by."""
        with self.connect() as db:
            return db.execute("SELECT role, content, image_id FROM messages WHERE chat_id = %s ORDER BY id LIMIT %s",
                              (chat_id, count)).fetchall()

    def add_note(self, chat_id: int, note: str, limit: int) -> str:
        """Add a line to her notes for a chat, keeping the last ``limit`` characters' worth of lines; her notes."""
        with self.connect() as db:
            row = db.execute("SELECT notes FROM chats WHERE id = %s FOR UPDATE", (chat_id,)).fetchone()
            lines = [*(row["notes"].splitlines() if row else []), note]
            while len(lines) > 1 and len("\n".join(lines)) > limit:
                lines.pop(0)
            notes = "\n".join(lines)
            db.execute("UPDATE chats SET notes = %s WHERE id = %s", (notes, chat_id))
        return notes

    def title_chat(self, chat_id: int, title: str) -> None:
        """Name a chat after its first message, unless it has a name already."""
        with self.connect() as db:
            db.execute("UPDATE chats SET title = %s WHERE id = %s AND title = ''", (title, chat_id))

    def delete_chat(self, chat_id: int) -> list[str] | None:
        """Forget one chat; returns its image files to delete, or None if there is no such chat."""
        with self.connect() as db:
            files = [row["file"] for row in db.execute("SELECT file FROM images WHERE chat_id = %s "
                                                        "UNION ALL SELECT file FROM documents WHERE chat_id = %s",
                                                        (chat_id, chat_id)).fetchall()]
            deleted = db.execute("DELETE FROM chats WHERE id = %s RETURNING id", (chat_id,)).fetchone()
        return files if deleted else None

    # Messages and images

    def add_image(self, chat_id: int, kind: str, file: str, prompt: str | None = None) -> int:
        with self.connect() as db:
            row = db.execute("INSERT INTO images (chat_id, kind, file, prompt) VALUES (%s, %s, %s, %s) RETURNING id",
                             (chat_id, kind, file, prompt)).fetchone()
        return row["id"]

    def add_picture_references(self, companion_id: int, image_id: int, references: list[str]) -> None:
        """Note which of her other pictures a picture of her was made with."""
        with self.connect() as db:
            for reference in references:
                db.execute("INSERT INTO picture_references (companion_id, reference, image_id) VALUES (%s, %s, %s)",
                           (companion_id, reference, image_id))

    def reference_history(self, companion_id: int, liked: list[str]) -> dict[str, dict[str, Any]]:
        """Each of her other pictures: when it was used, and in how many pictures with one of ``liked`` on them."""
        with self.connect() as db:
            rows = db.execute(
                """SELECT r.reference, array_agg(r.used_at) AS uses,
                          count(*) FILTER (WHERE EXISTS (SELECT 1 FROM messages m WHERE m.image_id = r.image_id
                                                         AND m.reaction = ANY(%s))) AS likes
                   FROM picture_references r WHERE r.companion_id = %s GROUP BY r.reference""",
                (liked, companion_id)).fetchall()
        return {row["reference"]: {"uses": list(row["uses"]), "likes": row["likes"]} for row in rows}

    def add_document(self, chat_id: int, file: str, title: str, pages: int | None, text: str) -> int:
        with self.connect() as db:
            return db.execute("INSERT INTO documents (chat_id, file, title, pages, text) VALUES (%s, %s, %s, %s, %s) "
                              "RETURNING id", (chat_id, file, title, pages, text)).fetchone()["id"]

    def document(self, document_id: int) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM documents WHERE id = %s", (document_id,)).fetchone()

    def set_lexia_hidden(self, kind: str, row_id: int, name: str) -> None:
        """Mark a document (``kind`` "document") or a photo ("image") as kept among the owner's hidden documents in
        Luna Lexia, under that name there."""
        table = {"document": "documents", "image": "images"}[kind]
        with self.connect() as db:
            db.execute(f"UPDATE {table} SET lexia_hidden = %s WHERE id = %s", (name, row_id))

    def set_visia_hidden(self, image_id: int, name: str) -> None:
        """Mark a picture as kept among the owner's hidden images in Luna Visia, under that name there."""
        with self.connect() as db:
            db.execute("UPDATE images SET visia_hidden = %s WHERE id = %s", (name, image_id))

    def image(self, image_id: int) -> dict[str, Any] | None:
        with self.connect() as db:
            # With the name of the girlfriend whose chat it is in, for naming a download.
            return db.execute("SELECT i.*, co.name AS companion_name FROM images i "
                              "LEFT JOIN chats c ON c.id = i.chat_id LEFT JOIN companions co ON co.id = c.companion_id "
                              "WHERE i.id = %s", (image_id,)).fetchone()

    def add_message(self, chat_id: int, role: str, content: str, image_id: int | None = None,
                    photo_note: str | None = None, apps: list[dict[str, str]] | None = None,
                    remembered: list[dict[str, str]] | None = None, reply_to: int | None = None,
                    document_id: int | None = None) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute(
                "INSERT INTO messages (chat_id, role, content, image_id, photo_note, apps, remembered, reply_to, document_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (chat_id, role, content, image_id, photo_note, Jsonb(apps) if apps else None,
                 Jsonb(remembered) if remembered else None, reply_to, document_id)).fetchone()
            db.execute("UPDATE chats SET updated_at = now() WHERE id = %s", (chat_id,))
            return db.execute(f"SELECT {MESSAGE_COLUMNS} FROM {MESSAGE_FROM} "
                              "WHERE m.id = %s", (row["id"],)).fetchone()

    def set_photo_note(self, message_id: int, note: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE messages SET photo_note = %s WHERE id = %s", (note, message_id))

    def recent(self, chat_id: int, limit: int, before: int | None = None) -> list[dict[str, Any]]:
        """A chat's latest messages, oldest first; ``before`` pages further back."""
        with self.connect() as db:
            rows = db.execute(
                f"SELECT {MESSAGE_COLUMNS} FROM {MESSAGE_FROM} "
                "WHERE m.chat_id = %(chat)s AND (%(before)s::bigint IS NULL OR m.id < %(before)s) "
                "ORDER BY m.id DESC LIMIT %(limit)s",
                {"chat": chat_id, "before": before, "limit": limit}).fetchall()
        return list(reversed(rows))

    def message(self, message_id: int) -> dict[str, Any] | None:
        """A message, with whose chat it is (companion_id) and her voice."""
        with self.connect() as db:
            return db.execute("SELECT m.*, c.companion_id, g.voice FROM messages m JOIN chats c ON c.id = m.chat_id "
                              "JOIN companions g ON g.id = c.companion_id WHERE m.id = %s", (message_id,)).fetchone()

    def delete_message(self, message_id: int) -> list[str] | None:
        """Forget one message, and its photo, picture or document; returns the files to delete,
        or None if there is no such message. Luna no longer sees it either."""
        with self.connect() as db, db.transaction():
            row = db.execute("DELETE FROM messages WHERE id = %s RETURNING image_id, document_id", (message_id,)).fetchone()
            if row is None:
                return None
            return self._orphans(db, [row])

    def delete_after(self, chat_id: int, message_id: int) -> list[str]:
        """Forget every message in a chat after one, with their photos, pictures and documents; returns the files
        to delete."""
        with self.connect() as db, db.transaction():
            rows = db.execute("DELETE FROM messages WHERE chat_id = %s AND id > %s RETURNING image_id, document_id",
                              (chat_id, message_id)).fetchall()
            return self._orphans(db, rows)

    @staticmethod
    def _orphans(db: psycopg.Connection, rows: list[dict[str, Any]]) -> list[str]:
        """Delete the images and documents of deleted messages that no other message shows; their files."""
        images = [row["image_id"] for row in rows if row["image_id"] is not None]
        documents = [row["document_id"] for row in rows if row.get("document_id") is not None]
        gone = []
        if images:
            gone += db.execute(
                "DELETE FROM images i WHERE i.id = ANY(%s) AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.image_id = i.id) "
                "RETURNING file", (images,)).fetchall()
        if documents:
            gone += db.execute(
                "DELETE FROM documents d WHERE d.id = ANY(%s) "
                "AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.document_id = d.id) RETURNING file", (documents,)).fetchall()
        return [row["file"] for row in gone]

    def edit_message(self, message_id: int, content: str) -> dict[str, Any] | None:
        """New words for a message, marked edited; the message, or None if there is none."""
        with self.connect() as db:
            row = db.execute("UPDATE messages SET content = %s, edited_at = now() WHERE id = %s RETURNING id",
                             (content, message_id)).fetchone()
            if row is None:
                return None
            return db.execute(f"SELECT {MESSAGE_COLUMNS} FROM {MESSAGE_FROM} "
                              "WHERE m.id = %s", (message_id,)).fetchone()

    def forget_remembered(self, message_id: int, index: int) -> tuple[dict[str, Any], bool] | None:
        """Take back a change she made to her memory or bio with this message, and mark it forgotten there: a fact she
        saved comes out, a correction goes back to the line it replaced, a line she forgot comes back. The message
        and whether the change was still there, or None if there is no such change."""
        with self.connect() as db, db.transaction():
            row = db.execute("SELECT m.remembered, c.companion_id FROM messages m JOIN chats c ON c.id = m.chat_id "
                             "WHERE m.id = %s FOR UPDATE OF m", (message_id,)).fetchone()
            items = list((row or {}).get("remembered") or [])
            if not 0 <= index < len(items) or items[index].get("forgotten"):
                return None
            item = items[index]
            her = db.execute("SELECT memory, persona FROM companions WHERE id = %s FOR UPDATE",
                             (row["companion_id"],)).fetchone()
            found = False
            if her is not None and item.get("about") == "them":
                memory, found = undone(her["memory"] or "", item)
                if found:
                    db.execute(SAVE_MEMORY,
                               (memory, row["companion_id"]))
            elif her is not None:
                about, found = without_fact(str((her["persona"] or {}).get("about") or ""), "me", item.get("fact") or "")
                if found:
                    db.execute("UPDATE companions SET persona = persona || jsonb_build_object('about', %s::text), "
                               "updated_at = now() WHERE id = %s", (about, row["companion_id"]))
            items[index] = {**item, "forgotten": True}
            db.execute("UPDATE messages SET remembered = %s WHERE id = %s", (Jsonb(items), message_id))
            message = db.execute(f"SELECT {MESSAGE_COLUMNS} FROM {MESSAGE_FROM} "
                                 "WHERE m.id = %s", (message_id,)).fetchone()
        return message, found

    def set_reaction(self, message_id: int, reaction: str | None) -> dict[str, Any] | None:
        """Put a reaction on a message, or take it off with None; the message, or None if there is none."""
        with self.connect() as db:
            row = db.execute("UPDATE messages SET reaction = %s WHERE id = %s RETURNING id", (reaction, message_id)).fetchone()
            if row is None:
                return None
            return db.execute(f"SELECT {MESSAGE_COLUMNS} FROM {MESSAGE_FROM} "
                              "WHERE m.id = %s", (message_id,)).fetchone()

    def last_photo(self, chat_id: int) -> dict[str, Any] | None:
        """The last photo sent to Luna in this chat, which she can edit or step into."""
        with self.connect() as db:
            return db.execute("SELECT * FROM images WHERE chat_id = %s AND kind = 'photo' ORDER BY id DESC LIMIT 1",
                              (chat_id,)).fetchone()

    # The owner

    def owner_profile(self) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute("SELECT name, about FROM owner_profile").fetchone()
        return row or {"name": "", "about": ""}

    def set_owner_profile(self, name: str, about: str) -> dict[str, Any]:
        with self.connect() as db:
            return db.execute(
                """INSERT INTO owner_profile (name, about) VALUES (%s, %s)
                   ON CONFLICT (singleton) DO UPDATE SET name = EXCLUDED.name, about = EXCLUDED.about,
                     updated_at = now()
                   RETURNING name, about""", (name, about)).fetchone()

    # Medicine reminders

    def reminders_from(self) -> dict[str, Any]:
        """Who texts the owner when a medicine is due: their choice (``chosen``), else the girlfriend they have
        sent the most messages to; ``companion`` is None without any girlfriend."""
        with self.connect() as db:
            chosen = db.execute("SELECT reminders_from FROM owner_profile").fetchone()
            chosen = chosen["reminders_from"] if chosen else None
            most = db.execute(
                "SELECT co.id FROM companions co LEFT JOIN chats c ON c.companion_id = co.id "
                "LEFT JOIN messages m ON m.chat_id = c.id AND m.role = 'user' "
                "GROUP BY co.id ORDER BY count(m.id) DESC, co.id LIMIT 1").fetchone()
        return {"chosen": chosen, "companion": chosen or (most["id"] if most else None)}

    def set_reminders_from(self, companion_id: int | None) -> None:
        with self.connect() as db:
            db.execute("""INSERT INTO owner_profile (reminders_from) VALUES (%s)
                          ON CONFLICT (singleton) DO UPDATE SET reminders_from = EXCLUDED.reminders_from""",
                       (companion_id,))

    def reminded(self, day: Any) -> set[int]:
        """The medicines she has texted about on a day."""
        with self.connect() as db:
            return {row["medicine_id"] for row in
                    db.execute("SELECT medicine_id FROM medicine_reminders WHERE day = %s", (day,)).fetchall()}

    def note_reminded(self, day: Any, medicine_ids: list[int], message_id: int) -> None:
        with self.connect() as db:
            for medicine_id in medicine_ids:
                db.execute("INSERT INTO medicine_reminders (day, medicine_id, message_id) VALUES (%s, %s, %s) "
                           "ON CONFLICT DO NOTHING", (day, medicine_id, message_id))

    # The Luna apps

    def apps_connection(self) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM apps_connection").fetchone()

    def set_apps_client(self, client_id: str, client_secret: str | None, redirect_uri: str) -> dict[str, Any]:
        """A newly registered client; tokens of an earlier one no longer work with it."""
        with self.connect() as db:
            return db.execute(
                """INSERT INTO apps_connection (client_id, client_secret, redirect_uri) VALUES (%s, %s, %s)
                   ON CONFLICT (singleton) DO UPDATE SET client_id = EXCLUDED.client_id,
                     client_secret = EXCLUDED.client_secret, redirect_uri = EXCLUDED.redirect_uri,
                     access_token = NULL, refresh_token = NULL, access_expires = NULL, connected_at = NULL
                   RETURNING *""", (client_id, client_secret, redirect_uri)).fetchone()

    def set_apps_tokens(self, access: str | None, refresh: str | None, expires: float | None) -> None:
        with self.connect() as db:
            db.execute("""UPDATE apps_connection SET access_token = %s, refresh_token = %s, access_expires = %s,
                          connected_at = CASE WHEN %s::text IS NULL THEN NULL ELSE coalesce(connected_at, now()) END""",
                       (access, refresh, expires, refresh))
