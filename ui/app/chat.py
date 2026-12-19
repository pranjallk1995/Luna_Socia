"""One turn of a conversation: what she sees, what she says, and the pictures she sends."""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from PIL import Image, ImageFile, ImageOps

# Pictures saved from some phone apps and sites end a few bytes short (often just the JPEG's end marker).
# Read them anyway rather than refusing the upload: the picture itself is whole.
ImageFile.LOAD_TRUNCATED_IMAGES = True

from app import poses
from app.apps import APPS, DIRECT_SEPARATOR, LunaApps, app_tools_spec, apps_prompt, is_app_call
from app.config import SociaConfig
from app.faces import Faces, faces_line
from app.images import ImageService
from app.ollama import LOOKS_PROMPT, Ollama
from app.persona import EACH_PERSON_ONCE, REACTIONS, TOOLS, clean_persona, image_prompt, system_prompt
from app.store import SociaStore
from app.documents import LexiaError, clean_title, document_note, read_pdf
from app.visia import VisiaError, picture_name, picture_tags

logger = logging.getLogger("socia")
# Photos are kept at most this size on their longer side; the image model uses about 1024.
PHOTO_MAX_SIDE = 2048
# A picture she wrote out in brackets ("[You sent a picture: ...]") instead of calling
# create_image: it is taken out of her text and taken as the call she meant.
WRITTEN_PICTURE = re.compile(
    r"\[\s*(?:(?:you|send|sends|sent|a)\s+)*(?:picture|photo|selfie|image|pic)\s*:([^\]]*)\]?", re.IGNORECASE)
# The tool's own name in brackets, then the picture's description as a paragraph ("[create_image]\nA soft golden
# light..." on 23 November), or inside them ("[create_image: ...]").
WRITTEN_TOOL_PICTURE = re.compile(
    r"\[\s*create[_ ]image\s*(?::([^\]]*))?\]\s*([^\n]*(?:\n(?![ \t]*\n)[^\n]*)*)", re.IGNORECASE)
# The brackets her history puts before the owner's messages ("[Reacted 😘 to your message: ...]"), copied into
# a reply of hers.
COPIED_REACTION = re.compile(r"^[ \t]*\[Reacted [^\]\n]*\][ \t]*\n?", re.MULTILINE)
# A reaction she wrote out ("react: ❤️" on a line of its own) instead of calling the tool, or the call itself typed
# out with its arguments (".react" then {"emoji": "🔥"} on the next line, on 14 December).
WRITTEN_REACTION = re.compile(
    r"^[ \t]*[./]?react(?:ion)?\s*(?:[:(]\s*[\"']?([^\s\"')]+)[\"')]*"
    r"|:?\s*\{\s*\"emoji\"\s*:\s*\"([^\"]+)\"\s*\})[ \t]*$\n?", re.IGNORECASE | re.MULTILINE)
# A remember call she typed out ('remember {"about":"them","fact":"..."}') instead of making it.
WRITTEN_REMEMBER = re.compile(r"\b(remember|forget)\s*(\{[^{}]*\})", re.IGNORECASE)
# A note she wrote out (note("the moon")) instead of calling the tool: taken out and kept as one.
WRITTEN_NOTE = re.compile(r"\bnote\(([^)]*)\)", re.IGNORECASE)
NOTE_LABEL = re.compile(r"text\s*=\s*", re.IGNORECASE)


# Words that mean she is to pick something and keep it secret (a guessing game, a riddle, a surprise).
SECRET_HINT = re.compile(
    r"\b(?:20|twenty|21)\s*questions\b|\bguess(?:ing)?\b|\b(?:think|thinking) of (?:something|someone|a|an)\b|"
    r"\b(?:pick|choose|imagine) (?:something|someone|a|an)\b|\bsecret\b|\briddle\b|\bsurprise\b|\bi spy\b|"
    r"\bwould you rather\b|\btruth or dare\b|\bgame\b", re.IGNORECASE)
# ...unless the owner is the one who picked it, and she is to guess.
OWNER_PICKED = re.compile(
    r"\bi(?:'m| am)\s+thinking\b|\bi(?:'ve| have)?\s+(?:picked|chosen|thought of|got)\b|\bi\s+(?:picked|chose)\b|"
    r"\byou\s+(?:guess|ask)\b|\bguess what i\b", re.IGNORECASE)
# A message about a photo or picture just sent: the vision model then looks at it again to answer.
ABOUT_PICTURE = re.compile(
    r"\b(?:photos?|pics?|pictures?|images?|selfies?|circled?|marked|arrow|differen(?:t|ce)|compare|look(?:ing)? (?:at|closely|again)|"
    r"zoom|in (?:it|this|that)|this one|that one|the one above|who(?:'s| is| are) (?:this|that|there|in)|"
    r"which (?:one|is better))\b", re.IGNORECASE)
# The owner's words asking her for a picture while she looks at photos: a selfie or photo of her, herself put
# into their photo, or their photo changed. Without them, a photo gets words only: the vision model, given the
# camera, took a picture of its own for a plain "LOOK!!!" with a photo.
ASKS_FOR_PICTURE = re.compile(
    r"\b(?:selfies?|pics?|pictures?|photos?|nudes?|snaps?)\s+(?:of\s+)?(?:you|yourself|us|both of us)\b|"
    r"\b(?:send|take|click|snap|make|draw|create|share)\b[^.?!]{0,40}\b(?:selfies?|pics?|pictures?|photos?|nudes?|images?)\b|"
    r"\bshow (?:me )?(?:you|yourself)\b|\byou and me\b|\bus together\b|\bwith me in\b|"
    r"\b(?:put|add|place|insert|photoshop)\b[^.?!]{0,30}\b(?:you|yourself)\b|"
    r"\b(?:join|step|get|be|jump|come)\b[^.?!]{0,20}\b(?:in|into)\b[^.?!]{0,20}\b(?:this|it|photo|pic|picture|frame|here)\b|"
    r"\b(?:improve|edit|retouch|enhance|fix|change|brighten|redo|recreate)\b[^.?!]{0,30}\b(?:this|it|photo|pic|picture|"
    r"image|lighting|light|background|colou?rs?)\b", re.IGNORECASE)
# The owner saying they will send or show something ("imma send you two images"): not a request for her picture.
OWNER_SENDS = re.compile(
    r"\b(?:i|imma|i'?ll|i will|i'?m (?:gonna|going to|about to)|let me|lemme|gonna)\s+(?:\w+\s+){0,2}?"
    r"(?:send|share|show|upload|post)\b[^.?!]*", re.IGNORECASE)


# In a text turn, looser: a picture word alone ("selfie?") or "send me one" after talk of one.
ASKS_IN_TEXT = re.compile(r"\b(?:selfie|pic|picture|photo|nude|snap)s?\b|\bsend (?:me|one|another|it)\b",
                          re.IGNORECASE)


def picture_context(rows: list[dict[str, Any]]) -> bool:
    """Whether the chat is about pictures lately, so a message the word checks pass over may still ask for one: a
    picture of hers or picture talk in the last messages, or the owner's waiting words about a pose or shot."""
    return any(row.get("image_id") or PICTURE_TALK.search(row["content"] or "") for row in rows[-4:])


# A short go-ahead ("another one?", "yes please", "click!!"): asks for a picture only right after picture talk.
FOLLOW_UP = re.compile(
    r"^\W*(?:\w+\W+){0,3}?(?:another|one more|again|more|yes+|yeah|yep|yup|sure|please|pls|ok(?:ay)?|go(?: ahead| on)?|"
    r"do it|click|snap|shoot|take (?:it|one|another|the next)|send it|now|ready|cheese|capture|haan|ha+|ji)\b"
    r"[^.?!]{0,20}[.?!\s]*$", re.IGNORECASE)
# ...unless it says no: "no more", "not now", "enough", "later".
NOT_NOW = re.compile(r"\b(?:no|nope|nah|not|don'?t|do not|stop|enough|later|wait)\b", re.IGNORECASE)
# Her side of picture talk: a picture she sent, or her words about taking or sending one.
PICTURE_TALK = re.compile(
    r"\b(?:photos?|pics?|pictures?|selfies?|snaps?|snapp(?:ed|ing)|shots?|click(?:ed|ing)?|captur(?:e|ed|ing)|camera|"
    r"pose|smile for|say cheese)\b|📸|📷",
    re.IGNORECASE)


def follows_picture_talk(rows: list[dict[str, Any]]) -> bool:
    """Whether the owner's waiting messages are a go-ahead to her last reply that sent or talked about a picture:
    after a picture, "another one?" and then "yes please" and "click!!" asked for one with no picture word
    (23 November), and she got no camera."""
    waiting = unanswered(rows)
    words = (waiting[-1]["content"] or "") if waiting else ""
    if not FOLLOW_UP.search(words) or NOT_NOW.search(words):
        return False
    before = rows[:len(rows) - len(waiting)]
    last = next((row for row in reversed(before) if row["role"] != "user"
                 and ((row["content"] or "").strip() or row.get("image_id"))), None)
    return last is not None and (bool(last.get("image_id")) or bool(PICTURE_TALK.search(last["content"] or "")))


# The owner asking her to save a picture in Luna Visia: "save this in visia", or "keep it hidden" beside a photo.
KEEP_ASK = re.compile(r"\b(?:sav|keep|stor|put|add|mov)\w*\b.{0,40}\b(?:visia|hidden|vault)\b", re.IGNORECASE | re.DOTALL)


def asks_to_keep(text: str, with_photo: bool = False) -> bool:
    """Whether the owner's message asks her to save a picture in Luna Visia. Without Visia's name, "hidden" or "vault"
    counts only beside a photo they sent, so "keep it hidden from mom" saves nothing."""
    match = KEEP_ASK.search(text or "")
    return bool(match and (with_photo or "visia" in match.group(0).casefold()))


# The owner asking for their gallery instead of the hidden images: "in my gallery", "not hidden", "visible".
GALLERY_ASK = re.compile(r"\b(?:gallery|library|visible|public|not\s+(?:in\s+)?hidden|unhidden|don'?t\s+hide)\b",
                         re.IGNORECASE)


def wants_gallery(text: str) -> bool:
    """Whether the owner asked for a picture to go in their visible Visia gallery rather than among hidden images."""
    return bool(GALLERY_ASK.search(text or ""))


# The owner asking her to save a document in Luna Lexia: "save this in lexia", "put the bill in Lexia".
FILE_ASK = re.compile(r"\b(?:sav|keep|stor|put|add|upload|mov|file)\w*\b.{0,40}\blexia\b", re.IGNORECASE | re.DOTALL)


def asks_to_file(text: str) -> bool:
    """Whether the owner's message asks her to save a document (or a photo of one) in Luna Lexia."""
    return bool(FILE_ASK.search(text or ""))


def wants_documents_saved(calls: list[dict[str, Any]], rows: list[dict[str, Any]]) -> bool:
    """Whether this turn saves documents in Lexia: she called save_document, or the owner plainly asked."""
    if any((c.get("function") or {}).get("name") == "save_document" for c in calls):
        return True
    return bool(rows and rows[-1]["role"] == "user" and asks_to_file(rows[-1]["content"] or ""))


def filed_result(filed: list[dict[str, Any]]) -> str:
    """What her save_document call did, as she reads it."""
    saved = [item["name"] for item in filed if item.get("name") and not item.get("already")]
    already = [item["name"] for item in filed if item.get("already")]
    failed = [item["error"] for item in filed if item.get("error")]
    where = "among their hidden documents" if all(item.get("hidden", True) for item in filed if item.get("name")) else "in their library"
    parts = []
    if saved:
        parts.append(f"Saved {where} in Luna Lexia: {', '.join(saved)}. Lexia has read it.")
    if already:
        parts.append(f"Already in Lexia, not saved again: {', '.join(already)}.")
    if failed:
        parts.append(f"Not saved: {failed[0]}")
    return " ".join(parts)


def kept_result(kept: list[dict[str, Any]]) -> str:
    """What her save_picture call did, as she reads it: saved, or why not."""
    saved = [item["name"] for item in kept if item.get("name") and not item.get("already")]
    already = [item["name"] for item in kept if item.get("already")]
    failed = [item["error"] for item in kept if item.get("error")]
    where = "among their hidden images" if all(item.get("hidden", True) for item in kept if item.get("name")) else "in their gallery"
    parts = []
    if saved:
        parts.append(f"Saved {where} in Luna Visia: {', '.join(saved)}.")
    if already:
        parts.append(f"Already saved before, not saved again: {', '.join(already)}.")
    if failed:
        parts.append(f"Not saved: {failed[0]}")
    return " ".join(parts)


def asks_for_picture(text: str, seeing: bool = False) -> bool:
    """Whether the owner's message asks her for a picture, leaving out what they say they will send. Beside a
    photo, only the plain asks: a picture word there is about their photo."""
    words = OWNER_SENDS.sub(" ", text or "")
    return bool(ASKS_FOR_PICTURE.search(words) or (not seeing and ASKS_IN_TEXT.search(words)))


# The owner's words asking for the two of them in a picture: "selfie together", "add me in the photo", "us".
TOGETHER = re.compile(
    r"\b(?:together|us|both of us|the two of us|you and me|me and you|you and i|couple|with me|of me)\b|"
    r"\b(?:add|put|include|insert|get|have)\s+me\b|\bme\s+(?:in|into|too|as well)\b", re.IGNORECASE)
# How the owner's pictures are named in picture_references, beside hers.
OWNER_REFERENCE = "owner/"


def plain_description(value: Any) -> str:
    """A picture's description as words: she sometimes nests the call's arguments inside it, as an object or as
    its text ("{'description': \"A cozy coffee date...\"}" on 23 November), under any key ("{\"scene\": \"Luna in
    her kitchen...\"}" on 13 December, which came out as the fallback selfie)."""
    for _ in range(3):
        if isinstance(value, str) and value.strip().startswith("{"):
            try:
                value = ast.literal_eval(value.strip())
            except (ValueError, SyntaxError):
                try:
                    value = json.loads(value)
                except ValueError:
                    break
        if isinstance(value, dict):
            value = value.get("description") or value.get("prompt") or ". ".join(
                text.strip().rstrip(".") for text in value.values()
                if isinstance(text, str) and text.strip())
    return " ".join(str(value or "").split())


def unanswered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The owner's messages since her last reply with something in it: "selfie babe!", her reply that came out
    empty, then "hey?" still asks for the selfie."""
    waiting = []
    for row in reversed(rows):
        if row["role"] == "user":
            waiting.append(row)
        elif (row["content"] or "").strip() or row.get("image_id"):
            break
    return waiting[::-1]


# How far back the photo a message asks about may be.
PICTURE_ASKED_WITHIN = 4
SEEING = """

Right now you see the pictures themselves: they are attached to {name}'s last message, in the order it lists. Look at
them closely and answer from what you see: who is in them, faces, clothes, anything drawn or written on them, and how
they differ. Under each picture, "Faces:" says whose faces are in it, from face recognition: it is right, so go by it,
not by how a face looks to you. You are in a picture only when its "Faces:" says "you"; a woman it does not call you
is not you, however much she looks like you, and with no face visible you cannot tell who it is. If you said earlier
that one of these was you and its "Faces:" disagrees, you were wrong: say so. Answer about the pictures listed first, the ones
just sent or asked about; one marked "earlier, only for context" is an older photo: never take it for the new one,
and bring it up only if asked. Earlier photos you know only from the descriptions in brackets."""
# Rounds of app use one reply may take: listing an app's tools, reading one, using it, and a retry.
MAX_APP_ROUNDS = 5
SECRET_NUDGE = ("[If you are the one to pick a secret here (the thing to guess, an answer), pick it now and call "
                "note with the secret itself, such as note(\"Secret: a penguin\"), before you reply.]")


def with_secret_nudge(messages: list[dict[str, Any]], notes: str) -> list[dict[str, Any]]:
    """Her messages with a reminder to write a secret down, when the owner's last one starts a game
    and she has no notes yet; a reminder in the system prompt alone she tends to pass over."""
    if notes.strip() or not messages or messages[-1]["role"] != "user":
        return messages
    said = messages[-1]["content"]
    if not SECRET_HINT.search(said) or OWNER_PICKED.search(said):
        return messages
    return [*messages[:-1], {**messages[-1], "content": f"{messages[-1]['content']}\n{SECRET_NUDGE}"}]


QUOTE_CHARS = 280


def quoted(row: dict[str, Any]) -> dict[str, Any] | None:
    """The earlier message a message replies to, as the page quotes it: who sent it, its words (shortened) and its
    picture; None when it replies to nothing, or to a message since deleted."""
    if not row.get("reply_to") or not row.get("reply_role"):
        return None
    content = " ".join((row.get("reply_content") or "").split())
    return {
        "id": row["reply_to"],
        "role": row["reply_role"],
        "content": content if len(content) <= QUOTE_CHARS else content[:QUOTE_CHARS - 1].rstrip() + "…",
        "image_url": f"/api/images/{row['reply_image_id']}" if row.get("reply_image_id") else None,
        "image_kind": row.get("reply_image_kind"),
    }


def reply_note(row: dict[str, Any]) -> str:
    """What the owner is replying to, as a note in brackets before their words, so she knows which message they
    mean: her words or theirs, and what its photo or picture showed. Empty when they reply to nothing."""
    if not row.get("reply_to") or not row.get("reply_role"):
        return ""
    whose = "your" if row["reply_role"] == "luna" else "their own"
    words = " ".join(without_written_pictures(row.get("reply_content") or "").split())
    words = words if len(words) <= QUOTE_CHARS else words[:QUOTE_CHARS - 1].rstrip() + "…"
    shown = ""
    if row.get("reply_image_kind") == "generated":
        shown = f"your picture of {row['reply_image_prompt']}" if row.get("reply_image_prompt") else "your picture"
    elif row.get("reply_image_id"):
        shown = f"their photo: {row['reply_photo_note']}" if row.get("reply_photo_note") else "their photo"
    said = "; ".join(part for part in (f'"{words}"' if words else "", shown) if part)
    return f"[Replying to {whose} message: {said}]" if said else f"[Replying to {whose} message]"


def serialize(row: dict[str, Any]) -> dict[str, Any]:
    """A message as the page shows it."""
    return {
        "id": row["id"],
        "chat_id": row.get("chat_id"),
        "role": row["role"],
        "content": row["content"],
        "image_url": f"/api/images/{row['image_id']}" if row.get("image_id") else None,
        "image_kind": row.get("image_kind"),
        # Its name among the owner's hidden images in Luna Visia, once kept there; and in Lexia, for a photo of a document.
        "visia_hidden": row.get("image_visia_hidden"),
        "lexia_hidden": row.get("image_lexia_hidden"),
        "document": ({"id": row["document_id"], "url": f"/api/documents/{row['document_id']}",
                      "title": row.get("document_title"), "pages": row.get("document_pages"),
                      "lexia_hidden": row.get("document_lexia_hidden")} if row.get("document_id") else None),
        "reaction": row.get("reaction"),
        "apps": row.get("apps") or [],
        "created_at": row["created_at"].isoformat(),
        "edited": row.get("edited_at") is not None,
        "reply_to": quoted(row),
        # What she changed in her memory with this reply, each with its place in the list (to take it back by): a
        # fact saved, one that replaced a line ("replaced"), or a line she forgot ("forgot"); not those taken back.
        "remembered": [{"index": index, "about": item.get("about"), "fact": item.get("fact"),
                        "replaced": item.get("replaced"), "forgot": bool(item.get("forgot"))}
                       for index, item in enumerate(row.get("remembered") or []) if not item.get("forgotten")],
    }


def serialize_companion(row: dict[str, Any]) -> dict[str, Any]:
    """A girlfriend as the page shows her; her memory's progress is added by the web layer."""
    last = row.get("last_active")
    return {
        "id": row["id"],
        "name": row["name"],
        "persona": clean_persona(row.get("persona") or {}),
        "voice": row["voice"],
        "memory": row.get("memory") or "",
        "chats": int(row.get("chats") or 0),
        "last_active": last.isoformat() if last else None,
        "created_at": row["created_at"].isoformat(),
    }


def serialize_chat(row: dict[str, Any]) -> dict[str, Any]:
    """A chat as the page lists it."""
    last = (row.get("last_content") or "").strip() or ("📷 Picture" if row.get("last_image_id") else "")
    if last and row.get("last_role") == "user":
        last = f"You: {last}"
    return {
        "id": row["id"],
        "companion_id": row.get("companion_id"),
        "title": row["title"] or "New chat",
        "last": last,
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


def chat_title(text: str, photo: bool) -> str:
    """A chat's name, from its first message."""
    words = " ".join(text.split())
    if not words:
        return "Photo" if photo else ""
    limit = SociaConfig.CHAT_TITLE_CHARS
    return words if len(words) <= limit else words[:limit - 1].rstrip() + "…"


# Before she answers, which app (if any) the owner's message needs, and which few of its tools: a small
# chat model rarely starts on the apps by itself, so the code takes that first step for her.
ROUTE_PROMPT = """{name}'s apps:
{apps}

The end of {name}'s chat with {her}, their girlfriend:
{transcript}

Does {name}'s last message ask {her} to use, check or look in one of these apps right now (play music, find or look
at photos, lights, meals, money, documents, the server)? Answer with the app's key only (one of: {keys}), or NONE."""
PICK_PROMPT = """{name} asked {her}: "{message}"

{app}'s tools:
{lines}

Which tools does {her} need for this, at most three, most useful first? Answer with their exact names, comma-separated,
and nothing else."""
CHOSEN_APP = ("\n\nFor {name}'s last message, use {app}: your functions {functions} do it. Call the right one now, "
              "in this reply, then tell {name} what it returned, in your own words. Never say you opened, checked or "
              "saw something in an app without calling it.")
# A tool call she wrote into her text instead of making it, as small models sometimes do:
# {"name": ..., "arguments": {...}}, with or without <tool_call> tags around it.
WRITTEN_CALL = re.compile(r"\{\s*\"name\"\s*:\s*\"[^\"]+\"\s*,\s*\"arguments\"\s*:")
CALL_TAG = re.compile(r"</?tool_call>")
CALL_MARKER = re.compile(r"</?tool_call>|\{\s*\"name\"\s*:|\b(?:remember|forget)\s*\{|\[\s*create[_ ]image", re.IGNORECASE)


def read_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """A tool call's arguments, which a model may send as JSON text; ValueError when that cannot be read."""
    arguments = (call.get("function") or {}).get("arguments") or {}
    return json.loads(arguments) if isinstance(arguments, str) else arguments


def arguments_of(call: dict[str, Any] | None) -> dict[str, Any] | None:
    """A tool call's arguments ({} without a call); None when they cannot be read."""
    try:
        return read_arguments(call or {})
    except ValueError:
        return None


def named(call: dict[str, Any]) -> str:
    return (call.get("function") or {}).get("name") or ""


def first_call(calls: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((call for call in calls if named(call) == name), None)


def tool_call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"function": {"name": name, "arguments": arguments}}


def calls_of(calls: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The arguments of each call of one tool, without the calls that cannot be read."""
    read = (arguments_of(call) for call in calls if named(call) == name)
    return [arguments for arguments in read if arguments is not None]


def fact_of(arguments: dict[str, Any]) -> str:
    """The fact of a remember or forget call, on one line and not too long."""
    return " ".join(str(arguments.get("fact") or arguments.get("text") or "").split())[:SociaConfig.NOTE_CHARS]


def how_many(arguments: dict[str, Any], key: str) -> int:
    """How many pictures or documents a call asks for: from 1 to as many as she sees at once."""
    try:
        return min(max(int(arguments.get(key) or 1), 1), SociaConfig.PHOTOS_SEEN)
    except (TypeError, ValueError):
        return 1


def last_message(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The owner's message she is answering, if the chat ends with one."""
    return rows[-1] if rows and rows[-1]["role"] == "user" else None


def stays_hidden(last: dict[str, Any] | None) -> bool:
    """Hidden unless the owner's own words ask for the gallery: her say alone never makes a picture visible."""
    return not (last and wants_gallery(last["content"] or ""))


def written_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """The tool call she wrote out as text, and her text without it (and without stray tags)."""
    calls, cleaned = [], text
    start, end = WRITTEN_CALL.search(text), text.rfind("}") + 1
    if start and end > start.end():
        cleaned = text[:start.start()] + text[end:]
        try:
            call = json.loads(text[start.start():end])
        except ValueError:
            call = None
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            calls.append(tool_call(call["name"]))
            calls[0]["function"]["arguments"] = call.get("arguments") or {}
    if not calls and not CALL_MARKER.search(text):
        return [], text.strip()
    return calls, CALL_TAG.sub("", cleaned).strip()


def shown_part(said: str, shown: int) -> str:
    """What of her reply so far can go to the page: everything before a tool call she started writing out,
    holding back a tail that could be the start of one."""
    marker = CALL_MARKER.search(said)
    if marker:
        end = marker.start()
    else:
        # A "<" or "{" near the end may be a tool call still arriving: wait for the next piece.
        tail = max(len(said) - len("</tool_call>"), 0)
        start = max(said.rfind("<", tail), said.rfind("{", tail))
        end = start if start >= shown else len(said)
    return said[shown:end] if end > shown else ""


NAME_PROMPT = """Here is the start of a private chat between {name} and {her}, {name}'s girlfriend.

{transcript}

Give this chat a short name, two to five words, the way someone would label it in their chat list: what it is
about or its mood, such as "Rainy Sunday plans" or "Missing you tonight". Answer with the name only: no quotes,
no full stop, no emoji, no explanation."""
NAME_WORDS = 6
# Her own words saying a picture of her is sent or on its way. Only her reply is read: the owner talking
# about photos (or sending one) is no promise, and checking on those words sent pictures nobody asked for.
PICTURE_PROMISE = re.compile(
    r"\b(?:here (?:it is|you go|i am)|(?:just )?sent (?:you|it)|sending (?:you|it|this|one)|resend|"
    r"let me (?:show|send|take|snap|get)|i'?ll (?:send|show|take|snap)|"
    r"(?:a|this|my|one|another) (?:pic|pics|picture|photo|selfie|nude|nudes)(?! of (?:her|him|them|it|your))|there!)",
    re.IGNORECASE)
PROMISE_PROMPT = """The end of a private chat between {name} and {her}, {name}'s girlfriend:

{transcript}

Does {her}'s last message send a picture of herself, or say she is sending or about to send one now? If not,
answer only NONE. If it does, describe that picture in detail in English, as {her} would for her camera: the place,
the light, what she wears (or that she is naked, if that is what was asked for), her pose and expression, and the
camera (selfie, mirror shot, candid). Answer only the description, starting with "I"."""
# Asked of the chat model when the word checks find no ask for a picture, in a chat about pictures.
ASK_PROMPT = """The end of a private chat between {name} and {her}, {name}'s girlfriend ([sent a picture] marks a
picture {her} sent):

{transcript}

{name}'s last message: "{last}"

Copy, word for word, the words of that last message that ask {her} to take or send a new picture of herself (a
photo, selfie, pose, shot or look she has not sent yet), and nothing else. If no words in it ask for that (praise or
reactions to a picture she already sent do not), answer only NONE."""
PICTURE_SENT = "The picture was sent."
# How often chats that could not be named are tried again.
NAME_RECHECK_SECONDS = 600


def clean_name(reply: str) -> str:
    """The model's name for a chat, as one short line; '' if it gave nothing usable."""
    line = next((line for line in reply.splitlines() if line.strip()), "")
    line = line.strip().strip("\"'`*#").removeprefix("Name:").strip().strip("\"'`*").rstrip(".!")
    words = line.split()[:NAME_WORDS]
    name = " ".join(words)
    return chat_title(name, False) if name else ""


def owner_content(row: dict[str, Any], reacted: list[str]) -> str:
    """One of the owner's messages as the model reads it, after their reactions to her messages before it."""
    content = row["content"]
    if row.get("photo_note"):
        content = f"{content}\n[Photo: {row['photo_note']}]".strip()
    if row.get("document_id"):
        note = document_note(row.get("document_title") or "document.pdf", row.get("document_pages"),
                             row.get("document_text") or "")
        content = f"{content}\n{note}".strip()
    return "\n".join(part for part in [*reacted, reply_note(row), content] if part).strip()


def her_messages(content: str, picture: str | None) -> list[dict[str, Any]]:
    """One of her replies as the model reads it. Her pictures appear as the create_image calls they were, so she
    learns to call the tool again rather than to write a picture out in words."""
    if not picture:
        return [{"role": "assistant", "content": content}]
    return [{"role": "assistant", "content": content, "tool_calls": [picture_call(picture)]},
            {"role": "tool", "content": PICTURE_SENT}]


def model_messages(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation as the chat model reads it: photos and pictures become notes in brackets.

    A reply she already sent once is left out the second time: a model that sees itself
    repeat a line (a refusal, say) tends to send it again and again. The owner's reactions to
    her messages come before their next message, as a note in brackets.
    """
    messages, said, reacted = [], set(), []
    for row in rows:
        if row["role"] == "user":
            messages.append({"role": "user", "content": owner_content(row, reacted)})
            reacted = []
            continue
        content = without_written_pictures(row["content"])
        if row.get("reaction"):
            said_what = " ".join(content.split())[:80] or "your picture"
            reacted.append(f'[Reacted {row["reaction"]} to your message: "{said_what}"]')
        picture = row.get("image_prompt") if row.get("image_kind") == "generated" else None
        key = " ".join(f"{content} {picture or ''}".split()).casefold()
        # A reply that came out empty is left out too: an empty turn of hers in the history makes the
        # next one likelier to be empty.
        if key and key not in said:
            said.add(key)
            messages += her_messages(content, picture)
    return messages


def without_written_pictures(text: str) -> str:
    """Her text without any picture she wrote out in brackets, or note she wrote out."""
    text = WRITTEN_NOTE.sub("", WRITTEN_PICTURE.sub("", WRITTEN_TOOL_PICTURE.sub("", COPIED_REACTION.sub("", text))))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in text.splitlines())).strip()


def written_reactions(text: str) -> tuple[list[dict[str, Any]], str]:
    """react calls for the reactions she wrote out instead of calling the tool, and her text without them."""
    calls = [{"function": {"name": "react", "arguments": {"emoji": match.group(1) or match.group(2)}}}
             for match in WRITTEN_REACTION.finditer(text)]
    return calls, WRITTEN_REACTION.sub("", text).strip() if calls else text


def written_remembers(text: str) -> tuple[list[dict[str, Any]], str]:
    """remember and forget calls she typed out instead of making them, and her text without them."""
    calls = []
    for match in WRITTEN_REMEMBER.finditer(text):
        try:
            arguments = json.loads(match.group(2))
        except ValueError:
            continue
        if isinstance(arguments, dict) and arguments.get("fact"):
            calls.append({"function": {"name": match.group(1).lower(), "arguments": arguments}})
    return calls, WRITTEN_REMEMBER.sub("", text).strip() if calls else text


def note_text(written: str) -> str:
    """A written-out note's text, without its label and quotes."""
    text = written.strip()
    text = text[label.end():] if (label := NOTE_LABEL.match(text)) else text
    text = text[1:] if text[:1] in ('"', "'", "“") else text
    return (text[:-1] if text[-1:] in ('"', "'", "”") else text).strip()


def written_notes(text: str) -> list[dict[str, Any]]:
    """note calls for the notes she wrote out instead of calling the tool."""
    notes = (note_text(match.group(1)) for match in WRITTEN_NOTE.finditer(text))
    return [tool_call("note", text=note) for note in notes if note]


def picture_call(description: str) -> dict[str, Any]:
    """A create_image call for a picture of her."""
    return tool_call("create_image", description=description, include_luna=True, use_their_photo=False)


def written_picture(text: str) -> dict[str, Any] | None:
    """A create_image call for a picture she wrote out in brackets, if she did."""
    description = ""
    if tool := WRITTEN_TOOL_PICTURE.search(text):
        description = (tool.group(1) or "").strip() or tool.group(2)
    elif match := WRITTEN_PICTURE.search(text):
        description = match.group(1)
    description = " ".join(description.split())
    return picture_call(description) if description else None


def normalized_photo(data: bytes) -> bytes:
    """A photo upright, at most PHOTO_MAX_SIDE, as JPEG."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def sees_pictures(rows: list[dict[str, Any]]) -> bool:
    """Whether she is to see the pictures themselves for this reply: the owner's last message has a photo,
    or asks about a photo or picture of the last few messages."""
    if not rows or rows[-1]["role"] != "user":
        return False
    if rows[-1].get("image_id"):
        return True
    recent = rows[-PICTURE_ASKED_WITHIN - 1:-1]
    return any(row.get("image_file") for row in recent) and bool(ABOUT_PICTURE.search(rows[-1]["content"] or ""))


def recency(back: int) -> float:
    """How much a picture sent ``back`` messages ago still counts: ACT-R's decay for one look, (1 + age) ** -0.5.
    1 just now, 0.71 one message ago, 0.5 three ago, 0.33 eight ago."""
    return (1 + back) ** -0.5


def shown_pictures(rows: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any], bool]]:
    """The pictures she sees, newest first, as (messages ago, row, whether it is one she is answering).

    She answers the newest set: the photos sent together just now, or, for a question about them, the last ones
    sent together. An earlier picture comes along, marked as only for context, while it still counts
    (``recency`` at least PICTURE_RECENCY): shown again many messages later, she took an old photo for the new one."""
    # The owner's last messages together (several photos sent at once) were all sent just now.
    together = next((i for i in range(len(rows) - 1, -1, -1) if rows[i]["role"] != "user"), -1) + 1
    found = [(0 if index >= together else len(rows) - 1 - index, index, row)
             for index, row in enumerate(rows) if row.get("image_file")]
    if not found:
        return []
    # The newest set: the newest picture and the ones sent right before it, by the same sender.
    newest = [found[-1]]
    for item in reversed(found[:-1]):
        if item[1] == newest[-1][1] - 1 and item[2]["role"] == newest[-1][2]["role"]:
            newest.append(item)
        else:
            break
    current = {id(row) for _, _, row in newest}
    # The set in the order it was sent ("the first one" is the first), then earlier pictures, newest first.
    shown = [(back, row, True) for back, _, row in reversed(newest)]
    shown += [(back, row, False) for back, _, row in reversed(found) if id(row) not in current
              and recency(back) >= SociaConfig.PICTURE_RECENCY]
    return shown[:SociaConfig.PHOTOS_SEEN]


def seen_size(data: bytes, side: int) -> bytes:
    """A picture at most ``side`` on its longer side, as JPEG: what the vision model reads."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image.thumbnail((side, side))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def ago(count: int) -> str:
    if count == 0:
        return "just now"
    return "1 message ago" if count == 1 else f"{count} messages ago"


def failure_reason(error: Exception) -> str:
    """Why a picture did not come out."""
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return f"it took longer than {SociaConfig.IMAGE_TIMEOUT_SECONDS / 60:.0f} minutes"
    return str(error) or type(error).__name__


def same_line(memory: str, wording: str) -> str | None:
    """The line of her memory with exactly these words."""
    lines = (line.removeprefix("- ").strip() for line in memory.splitlines())
    return next((line for line in lines if line.rstrip(".").casefold() == wording.rstrip(".").casefold()), None)


def about_herself(fact: str) -> str:
    """Her own words for her bio, which is about "she"."""
    fact = re.sub(r"^(?:I'm|I am)\b", "She is", fact)
    return re.sub(r"^My\b", "Her", re.sub(r"^I\b", "She", fact))


@dataclass
class Turn:
    """One reply of hers in the making: what she answers, and what came of it so far."""

    companion: dict[str, Any]
    chat_id: int
    name: str
    rows: list[dict[str, Any]]
    seeing: bool
    # Whether the owner asked for a picture, so that one she takes is sent.
    may_draw: bool
    tools: list[dict[str, Any]]
    messages: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    used_apps: list[dict[str, Any]] = field(default_factory=list)
    noted: list[str] = field(default_factory=list)
    remembered: list[dict[str, Any]] = field(default_factory=list)
    reaction: dict[str, Any] | None = None
    # Her call for a picture, or the one dropped because nobody asked for it.
    call: dict[str, Any] | None = None
    dropped: dict[str, Any] | None = None
    # The picture taken this turn, once she tried to take one.
    fresh: list[int] | None = None
    image_id: int | None = None
    kept: list[dict[str, Any]] = field(default_factory=list)

    @property
    def love(self) -> str:
        return self.name or "love"

    def did(self) -> list[tuple[dict[str, Any], str]]:
        """What she did besides talking, as tool calls with their results."""
        done = [(tool_call("note", text=note), "Noted. Only you can see it.") for note in self.noted]
        done += [memory_result(item) for item in self.remembered]
        if self.reaction:
            done.append((tool_call("react", emoji=self.reaction["reaction"]), "Your reaction is on their message."))
        pictures = [item for item in self.kept if not item.get("document")]
        documents = [item for item in self.kept if item.get("document")]
        if pictures:
            done.append((tool_call("save_picture", pictures=len(pictures)), kept_result(pictures)))
        if documents:
            done.append((tool_call("save_document", documents=len(documents)), filed_result(documents)))
        if self.call:
            done.append((self.call, PICTURE_SENT if self.image_id else "The camera failed."))
        if self.dropped:
            done.append((self.dropped, "Not sent: they did not ask for a picture. Answer their photo in words."))
        return done


def memory_result(item: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """A change to her memory, as the call she made and its result."""
    if item.get("forgot"):
        return tool_call("forget", fact=item["fact"]), "Forgotten for every chat."
    result = f"Corrected: it replaces \"{item['replaced']}\"." if item.get("replaced") else "Remembered for every chat."
    return tool_call("remember", fact=item["fact"]), result


def called_tool(function: str, arguments: dict[str, Any]) -> tuple[str, str, bool]:
    """Which app and tool of it a call of hers uses, and whether it named the tool directly."""
    key, direct, tool_name = function.partition(DIRECT_SEPARATOR)
    if direct:
        return key, tool_name, True
    app = str(arguments.get("app", "")).lower().removeprefix("luna ").strip()
    return app, str(arguments.get("tool") or ""), False


class Conversation:
    def __init__(self, config: SociaConfig, store: SociaStore, ollama: Ollama, images: ImageService,
                 apps: LunaApps | None = None, faces: Faces | None = None, rememberer: Any = None,
                 recall: Any = None, vault: Any = None, lexia: Any = None) -> None:
        self.config = config
        # Luna Lexia (app/documents.py), where her save_document tool keeps what the owner sends, hidden by default.
        self.lexia = lexia
        # Luna Visia (app/visia.py), where her save_picture tool keeps the chat's pictures, hidden by default.
        self.vault = vault
        # Decides after each text turn what is worth remembering (app/remembering.py); None leaves it to her tool.
        self.rememberer = rememberer
        self.recall = recall
        self.upkeeps: set[asyncio.Task] = set()
        # Face recognition, paired with the vision model: whose faces are in the pictures it sees.
        self.faces = faces
        self.store = store
        self.ollama = ollama
        self.images = images
        # The owner's Luna apps, once connected.
        self.apps = apps
        # One reply at a time, as in a real conversation.
        self.turn = asyncio.Lock()
        # Whether the last reply looked at pictures (with the vision model), and work left running after a reply.
        self.saw = False
        self.background: set[asyncio.Task] = set()

    def save_file(self, data: bytes, suffix: str) -> str:
        self.config.images_dir.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex}{suffix}"
        (self.config.images_dir / name).write_bytes(data)
        return name

    async def send(self, companion: dict[str, Any], chat_id: int | None, text: str,
                   photo: bytes | list[bytes] | None, name: str, timezone: str | None,
                   reply_to: int | None = None,
                   documents: list[tuple[str, bytes]] | None = None) -> AsyncIterator[dict[str, Any]]:
        """Store what was sent, then stream her answer as events for the page.

        Several photos (up to PHOTOS_SEEN, as many as she sees at once) are a message each, the text with
        the last, and she answers them together. ``reply_to`` is an earlier message of the chat that the
        words (the last message) answer, quoted above them. ``documents`` are PDFs as (file name, bytes), a message
        each after the photos, the words with the last; she reads their text. Without a chat, a new one with her is
        started and named after this message.
        """
        photos = [p for p in (photo if isinstance(photo, list) else [photo]) if p][:SociaConfig.PHOTOS_SEEN]
        documents = [(title, data) for title, data in (documents or []) if data][:SociaConfig.PHOTOS_SEEN]
        async with self.turn:
            if chat_id is None:
                chat = await asyncio.to_thread(self.store.create_chat, companion["id"])
                chat_id = chat["id"]
            await asyncio.to_thread(self.store.title_chat, chat_id, chat_title(text, bool(photos or documents)))
            chat = await asyncio.to_thread(self.store.chat, chat_id)
            yield {"type": "chat", "chat": serialize_chat(chat)}
            sent_photos: list[tuple[dict[str, Any], bytes]] = []
            async for event in self.store_sent(chat_id, text, photos, documents, reply_to, sent_photos):
                yield event
            if photos:
                yield {"type": "status", "text": "Looking at your photo" + ("s" if len(photos) > 1 else "")}
            async for event in self.answer(companion, chat_id, name, timezone):
                yield event
            for sent, data in sent_photos:
                await self.note_photo(sent, data, companion, name)
            self.swap_back()
            if chat["named"] == "":
                # Her first answer is in: name the chat after how it began.
                renamed = await self.name_chat(chat_id, companion["name"], name)
                if renamed:
                    yield {"type": "chat", "chat": serialize_chat(renamed)}

    async def store_sent(self, chat_id: int, text: str, photos: list[bytes], documents: list[tuple[str, bytes]],
                         reply_to: int | None,
                         sent_photos: list[tuple[dict[str, Any], bytes]]) -> AsyncIterator[dict[str, Any]]:
        """Store the owner's photos, documents and words as messages, the words with the last one; the photos, as
        stored, are added to ``sent_photos``."""
        for index, data in enumerate(photos):
            data = await asyncio.to_thread(normalized_photo, data)
            image_id = await asyncio.to_thread(self.store.add_image, chat_id, "photo", self.save_file(data, ".jpg"))
            last = index == len(photos) - 1 and not documents
            sent = await asyncio.to_thread(self.store.add_message, chat_id, "user", text if last else "", image_id,
                                           reply_to=reply_to if last else None)
            sent_photos.append((sent, data))
            yield {"type": "user", "message": serialize(sent)}
        for index, (title, data) in enumerate(documents):
            pages, words = await asyncio.to_thread(read_pdf, data)
            document_id = await asyncio.to_thread(self.store.add_document, chat_id, self.save_file(data, ".pdf"),
                                                  clean_title(title), pages or None, words)
            last = index == len(documents) - 1
            sent = await asyncio.to_thread(self.store.add_message, chat_id, "user", text if last else "", None,
                                           reply_to=reply_to if last else None, document_id=document_id)
            yield {"type": "user", "message": serialize(sent)}
        if not photos and not documents:
            sent = await asyncio.to_thread(self.store.add_message, chat_id, "user", text, None, reply_to=reply_to)
            yield {"type": "user", "message": serialize(sent)}

    async def note_photo(self, sent: dict[str, Any], data: bytes, companion: dict[str, Any], name: str) -> None:
        """Keep a description of a photo she saw, for her later replies, which only read text. The vision model is
        still loaded, so this takes a second."""
        try:
            note = await self.ollama.describe_photo(data)
        except Exception as error:  # noqa: BLE001 - later replies go without it
            logger.warning("Could not describe the photo: %s", error)
            note = "(the photo did not load for you)"
        people = await asyncio.to_thread(self.faces_in, data, companion, name or "love")
        if people:
            note = f"{note} {people}"
        await asyncio.to_thread(self.store.set_photo_note, sent["id"], note)

    def swap_back(self) -> None:
        """After a reply that looked at pictures, the vision model has the chat model's place on the GPU: swap
        back while the owner reads."""
        if self.saw:
            task = asyncio.create_task(self.back_to_chat())
            self.background.add(task)
            task.add_done_callback(self.background.discard)

    async def resend(self, companion: dict[str, Any], chat_id: int, message_id: int, name: str,
                     timezone: str | None) -> AsyncIterator[dict[str, Any]]:
        """Answer one of the owner's messages again, after they edited it: what came after it is forgotten."""
        async with self.turn:
            files = await asyncio.to_thread(self.store.delete_after, chat_id, message_id)
            for file in files:
                (self.config.images_dir / file).unlink(missing_ok=True)
            chat = await asyncio.to_thread(self.store.chat, chat_id)
            yield {"type": "chat", "chat": serialize_chat(chat)}
            async for event in self.answer(companion, chat_id, name, timezone):
                yield event
            self.swap_back()

    async def choose_app_tools(self, rows: list[dict[str, Any]], running: list[Any], her: str,
                               name: str) -> tuple[Any, list[dict[str, Any]]] | None:
        """The app the owner's last message needs and its few tools as her functions, or None."""
        if not rows or rows[-1]["role"] != "user" or not (rows[-1]["content"] or "").strip():
            return None
        transcript = "\n".join(f"{her if row['role'] == 'luna' else name}: {' '.join((row['content'] or '').split())[:300]}"
                               for row in rows[-4:] if row["content"])
        keys = [app.key for app in running]
        try:
            answer = await self.ollama.complete(ROUTE_PROMPT.format(
                name=name, her=her, transcript=transcript, keys=", ".join(keys),
                apps="\n".join(f"- {app.key}: {app.purpose}" for app in running)))
            key = next((k for k in keys if re.search(rf"\b{k}\b", answer.lower())), None)
            if key is None:
                return None
            lines = await self.apps.tool_lines(key)
            picked = await self.ollama.complete(PICK_PROMPT.format(
                name=name, her=her, message=" ".join(rows[-1]["content"].split())[:300], app=APPS[key].name, lines=lines))
            names = [n.strip(" `'\"-.") for n in re.split(r"[,\n]", picked) if n.strip(" `'\"-.")][:3]
            specs = await self.apps.direct_specs(key, names)
        except Exception as error:  # noqa: BLE001 - she answers with the three app tools alone
            logger.warning("Could not choose an app for the message: %s", error)
            return None
        return (APPS[key], specs) if specs else None

    async def back_to_chat(self) -> None:
        """Her chat model back on the GPU after a reply that looked at pictures, before her next reply."""
        async with self.turn:
            if not self.saw:
                return
            try:
                await self.ollama.back_to_chat()
                self.saw = False
            except Exception as error:  # noqa: BLE001 - her next reply loads it instead
                logger.warning("Could not bring her chat model back: %s", error)
            finally:
                # The face models came with the vision model, and leave with it.
                if self.faces is not None:
                    await asyncio.to_thread(self.faces.unload)

    async def name_chat(self, chat_id: int, her: str, name: str = "You") -> dict[str, Any] | None:
        """A short name for a chat from its first messages, by the chat model; None if it gave none."""
        rows = await asyncio.to_thread(self.store.opening, chat_id)
        lines = []
        for row in rows:
            content = " ".join((row["content"] or "").split())[:300] or ("(a photo)" if row["image_id"] else "")
            if content:
                lines.append(f"{her if row['role'] == 'luna' else name}: {content}")
        if not lines:
            return None
        try:
            reply = await self.ollama.complete(NAME_PROMPT.format(name=name, her=her, transcript="\n".join(lines)))
        except Exception as error:  # noqa: BLE001 - the first message stays its name
            logger.warning("Could not name chat %s: %s", chat_id, error)
            return None
        title = clean_name(reply)
        return await asyncio.to_thread(self.store.name_chat, chat_id, title) if title else None

    async def name_old_chats(self) -> None:
        """Keep naming chats that have no name yet: those from before chats were named, and any the model missed."""
        while True:
            try:
                await self.name_waiting_chats()
            except Exception:  # noqa: BLE001 - tried again later
                logger.exception("Naming old chats failed")
            await asyncio.sleep(NAME_RECHECK_SECONDS)

    async def name_waiting_chats(self) -> None:
        """Name each chat without a name, one at a time, between her replies.

        A chat whose name is not its first message was renamed by the owner, so it keeps it.
        """
        for chat in await asyncio.to_thread(self.store.unnamed_chats):
            first = next(iter(await asyncio.to_thread(self.store.opening, chat["id"], 1)), None)
            stand_in = chat_title(first["content"] or "", bool(first["image_id"])) if first else ""
            if chat["title"] and chat["title"] != stand_in:
                await asyncio.to_thread(self.store.keep_name, chat["id"])
                continue
            companion = await asyncio.to_thread(self.store.companion, chat["companion_id"])
            async with self.turn:
                await self.name_chat(chat["id"], companion["name"] if companion else "Luna")

    def now(self, timezone: str | None) -> datetime:
        try:
            return datetime.now(ZoneInfo(timezone)) if timezone else datetime.now()
        except (KeyError, ValueError):
            return datetime.now()

    async def looks(self, companion_id: int) -> str:
        """How she looks, read once from her profile picture and again when it changes."""
        profile = self.config.profile_path(companion_id)
        notes = profile.with_suffix(".txt")
        if not profile.exists():
            return ""
        if notes.exists() and notes.stat().st_mtime >= profile.stat().st_mtime:
            return notes.read_text()
        try:
            looks = await self.ollama.describe_photo(profile.read_bytes(), LOOKS_PROMPT)
        except Exception as error:  # noqa: BLE001 - she can talk without it
            logger.warning("Could not describe the profile picture: %s", error)
            return ""
        notes.write_text(looks)
        return looks

    def faces_in(self, picture: bytes, companion: dict[str, Any], name: str) -> str:
        """Whose faces are in a picture, by face recognition: her (her profile picture and other pictures)
        and the owner (their photos), or someone else; '' without face recognition."""
        if self.faces is None:
            return ""
        try:
            return faces_line(self.faces.who(picture, self.known_people(companion, name)), companion["name"], name)
        except Exception as error:  # noqa: BLE001 - the vision model looks without it
            logger.warning("Could not read the faces: %s", error)
            return ""

    def known_people(self, companion: dict[str, Any], name: str) -> dict[str, list[Path]]:
        """The pictures face recognition knows each of them by: hers (her profile picture and her other pictures)
        and the owner's photos of their face."""
        profile = self.config.profile_path(companion["id"])
        return {companion["name"]: [profile, *self.config.references(companion["id"])] if profile.exists() else [],
                name: self.config.owner_faces()}

    def with_pictures(self, messages: list[dict[str, Any]], rows: list[dict[str, Any]], companion: dict[str, Any],
                      name: str) -> list[dict[str, Any]]:
        """Her messages with the newest pictures of the chat attached to the owner's last message, and a list
        there of what each one is, with whose faces face recognition finds in it.

        Her profile picture is not attached: shown as picture 1, she took it for one of the owner's photos
        and said "the first one is me" of every set he sent. Face recognition tells her whose faces she sees."""
        pictures, labels = [], []
        for back, row, current in shown_pictures(rows):
            path = self.config.images_dir / row["image_file"]
            if not path.exists():
                continue
            data = path.read_bytes()
            pictures.append(seen_size(data, SociaConfig.PHOTO_SEEN_SIDE))
            if row.get("image_kind") == "generated":
                label = f"the picture you sent of yourself {ago(back)}"
            else:
                said = " ".join((row["content"] or "").split())[:80]
                label = f"the photo {name} sent {ago(back)}" + (f' with "{said}"' if said else "")
            people = self.faces_in(data, companion, name)
            label = f"{label}. {people}" if people else label
            labels.append(label if current else f"earlier, only for context: {label}")
        if not pictures:
            return messages
        listed = "; ".join(f"{number}) {label}" for number, label in enumerate(labels, start=1))
        last = messages[-1]
        return [*messages[:-1], {**last, "content": f"{last['content']}\n[Pictures you see now: {listed}]".strip(),
                                 "images": [base64.b64encode(picture).decode() for picture in pictures]}]

    async def reply_or_retry(self, pieces: AsyncIterator[dict[str, Any]], messages: list[dict[str, Any]],
                             tools: list[dict[str, Any]] | None, seeing: bool) -> AsyncIterator[dict[str, Any]]:
        """Her reply; if it came out with no words and no tool call, asked again, letting her think first.

        Her chat model (an abliterated Qwen3 8B) sometimes reasons even when told not to. Ollama drops the
        reasoning, and when she stops right after it nothing is left: every reply from 22 to 23 November was
        empty. Allowed to think, she answers after it, and only the answer is shown.
        """
        # Then, if that is empty too, without tools: in a test on her chat of 23 November that always had words.
        tries = [pieces, self.ollama.chat(messages, tools, seeing=seeing, think=True),
                 self.ollama.chat(messages, seeing=seeing)]
        for number, attempt in enumerate(tries):
            if number:
                logger.warning("Her reply came out empty; asking again (%s)",
                               "thinking allowed" if number == 1 else "without tools")
            empty = True
            async for piece in attempt:
                if piece.get("text", "").strip() or piece.get("tool_calls"):
                    empty = False
                yield piece
            if not empty:
                return

    async def answer(self, companion: dict[str, Any], chat_id: int, name: str,
                     timezone: str | None) -> AsyncIterator[dict[str, Any]]:
        turn = await self.prepare(companion, chat_id, name, timezone)
        try:
            async for event in self.speak(turn):
                yield event
        except Exception as error:  # noqa: BLE001 - shown in the chat
            logger.exception("Chat model failed")
            yield {"type": "error", "text": f"{companion['name']} could not answer: {error}"}
            return
        for part in (self.note_down, self.take_picture, self.keep_things, self.say_something, self.learn):
            async for event in part(turn):
                yield event
        saved = await asyncio.to_thread(self.store.add_message, chat_id, "luna", turn.text.strip(), turn.image_id, None,
                                        turn.used_apps, turn.remembered or None)
        if self.recall is not None:
            # Sorting new lines and forgetting the weakest, after she has answered.
            task = asyncio.create_task(self.recall.upkeep(companion["id"]))
            self.upkeeps.add(task)
            task.add_done_callback(self.upkept)
        yield {"type": "done", "message": serialize(saved)}

    async def prepare(self, companion: dict[str, Any], chat_id: int, name: str, timezone: str | None) -> Turn:
        """Her turn, ready to be answered: what she reads and sees, and her tools."""
        rows = await asyncio.to_thread(self.store.recent, chat_id, SociaConfig.HISTORY_MESSAGES)
        chat = await asyncio.to_thread(self.store.chat, chat_id)
        seeing = sees_pictures(rows)
        # The vision model does not keep a secret as her chat model does: it told the owner the one she
        # picked for a guessing game while answering a photo. Her notes wait for her next text reply.
        notes = "" if seeing else (chat or {}).get("notes") or ""
        owner = await asyncio.to_thread(self.store.owner_profile)
        companion = await self.recalled(companion, rows)
        # What the owner said lately picks the lines of her persona she reads; her own words would keep her on
        # the topics she keeps coming back to.
        talk = " ".join(row["content"] or "" for row in rows[-6:] if row["role"] == "user")
        prompt = system_prompt(companion, name, self.now(timezone), await self.looks(companion["id"]), notes,
                               owner.get("about") or "", talk,
                               [row["content"] or "" for row in rows if row["role"] == "luna"])
        self.saw = seeing
        # She gets the camera only when the owner's message asks for a picture: a picture takes the GPU for
        # minutes, and "imma send you two images" got one nobody asked for.
        may_draw = (any(asks_for_picture(row["content"] or "", seeing) for row in unanswered(rows))
                    or (not seeing and follows_picture_talk(rows)))
        if not may_draw and not seeing and picture_context(rows):
            may_draw = await self.asks_by_meaning(companion["name"], name, rows)
        tools = TOOLS if may_draw else [tool for tool in TOOLS if tool["function"]["name"] != "create_image"]
        turn = Turn(companion, chat_id, name, rows, seeing, may_draw, tools)
        if seeing:
            # A photo, or a question about one: the vision model looks at the pictures and answers as her,
            # with the last few messages that fit beside them.
            turn.rows = rows[-SociaConfig.PHOTO_HISTORY_MESSAGES:]
            prompt += SEEING.format(name=turn.love)
        elif self.apps:
            prompt += await self.offer_apps(turn)
        turn.messages = [{"role": "system", "content": prompt},
                         *with_secret_nudge(model_messages(turn.rows), notes)]
        if seeing:
            await self.show_pictures(turn)
        return turn

    async def recalled(self, companion: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Her with her core memories, and the details your message is about (app/recall.py)."""
        if self.recall is None or not companion.get("memory"):
            return companion
        last = last_message(rows)
        said = (last["content"] or "") if last else ""
        try:
            return {**companion, "memory": await self.recall.memory(companion, " ".join(said.split()))}
        except Exception:  # noqa: BLE001 - she reads all of it instead
            logger.exception("Could not recall by topic")
            return companion

    async def offer_apps(self, turn: Turn) -> str:
        """Give her the owner's running Luna apps as tools; what her prompt says about them."""
        try:
            running = await self.apps.running()
        except Exception:  # noqa: BLE001 - she answers without the apps
            logger.exception("Could not reach the Luna apps")
            return ""
        if not running:
            return ""
        prompt = apps_prompt(running, turn.love)
        turn.tools = [*TOOLS, *app_tools_spec([app.key for app in running])]
        chosen = await self.choose_app_tools(turn.rows, running, turn.companion["name"], turn.love)
        if chosen:
            app, specs = chosen
            turn.tools = [*turn.tools, *specs]
            functions = ", ".join(spec["function"]["name"] for spec in specs)
            prompt += CHOSEN_APP.format(name=turn.love, app=app.name, functions=functions)
        return prompt

    async def show_pictures(self, turn: Turn) -> None:
        """Put the pictures in her messages; the vision model swaps in while the face models read them beside it."""
        swapping = asyncio.create_task(self.ollama.to_vision())
        turn.messages = await asyncio.to_thread(self.with_pictures, turn.messages, turn.rows, turn.companion, turn.love)
        try:
            await swapping
        except Exception as error:  # noqa: BLE001 - the reply loads it instead
            logger.warning("Could not start loading the vision model: %s", error)

    async def speak(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """Her words, using the apps she calls on the way; her other calls wait in ``turn.calls``."""
        for _ in range(MAX_APP_ROUNDS + 1):
            heard: dict[str, Any] = {"said": "", "asked": []}
            async for event in self.hear(turn, heard):
                yield event
            said, asked = heard["said"], heard["asked"]
            if not asked and CALL_MARKER.search(said):
                asked, said = written_calls(said)
            turn.text += said
            app_calls = [call for call in asked if is_app_call(named(call))]
            turn.calls += [call for call in asked if call not in app_calls]
            if not app_calls or not self.apps:
                return
            # She used an app: run it, show her the answer, and let her go on.
            results: list[dict[str, Any]] = []
            async for event in self.use_apps(turn, app_calls, results):
                yield event
            turn.messages = [*turn.messages, {"role": "assistant", "content": said, "tool_calls": app_calls}, *results]

    async def hear(self, turn: Turn, heard: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """One reply of the model as it arrives, without any tool call she writes out: its words go to
        ``heard["said"]`` and its tool calls to ``heard["asked"]``."""
        shown = 0
        pieces = self.ollama.chat(turn.messages, turn.tools, seeing=turn.seeing)
        async for piece in self.reply_or_retry(pieces, turn.messages, turn.tools, turn.seeing):
            if "text" in piece:
                heard["said"] += piece["text"]
                # A tool call she writes out as text never reaches the page.
                out = shown_part(heard["said"], shown)
                if out:
                    shown += len(out)
                    yield {"type": "text", "text": out}
            heard["asked"] += piece.get("tool_calls", [])
        # The held-back tail, unless a written tool call starts in it.
        rest = heard["said"][shown:]
        if rest and not CALL_MARKER.search(rest):
            yield {"type": "text", "text": rest}

    async def use_apps(self, turn: Turn, calls: list[dict[str, Any]],
                       results: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Run the app tools she called, their answers into ``results``."""
        for call in calls:
            arguments, function = read_arguments(call), named(call)
            key, tool_name, direct = called_tool(function, arguments)
            app = APPS.get(key)
            yield {"type": "status", "text": f"Using {app.name if app else 'an app'}"}
            results.append({"role": "tool", "content": await self.apps.handle(function, arguments)})
            used = {"app": app.key, "tool": tool_name} if app else None
            if used and (direct or function == "use_app") and used not in turn.used_apps:
                # Shown under her reply, so the owner sees what she did.
                turn.used_apps.append(used)

    async def note_down(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """Her notes, what she remembers and forgets, and her reaction."""
        reacted, turn.text = written_reactions(turn.text)
        typed, turn.text = written_remembers(turn.text)
        turn.calls = [*turn.calls, *reacted, *typed]
        turn.noted = await self.write_notes(turn.chat_id, [*turn.calls, *written_notes(turn.text)])
        turn.remembered = await self.remember(turn.companion["id"], turn.calls)
        turn.remembered += await self.forget(turn.companion["id"], turn.calls)
        if turn.remembered:
            yield {"type": "remembered", "facts": [item["fact"] for item in turn.remembered]}
        turn.reaction = await self.react(turn.calls, turn.rows)
        if turn.reaction:
            yield {"type": "reaction", **turn.reaction}

    async def wanted_picture(self, turn: Turn) -> dict[str, Any] | None:
        """The picture she means to send: one she called for, wrote out or promised, if the owner asked for one."""
        call = first_call(turn.calls, "create_image") or written_picture(turn.text)
        turn.text = without_written_pictures(turn.text)
        if call is not None and not turn.may_draw:
            # A picture nobody asked for, in a call she typed out: dropped, her words stay.
            logger.info("Dropped a picture she was not asked for")
            turn.dropped = call
            return None
        if call is not None or not turn.may_draw or not turn.rows or turn.rows[-1].get("image_id"):
            return call
        # She said a picture is coming but did not take it: ask what she meant to send, and take that. Any
        # picture talk counts, once she was asked: "Clicked! Here's your photo!" (23 November) matched no
        # promise phrase, and the check below answers NONE when her words send nothing.
        if PICTURE_PROMISE.search(turn.text) or PICTURE_TALK.search(turn.text):
            return await self.promised_picture(turn.companion["name"], turn.name, turn.rows, turn.text)
        return None

    async def take_picture(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        turn.call = await self.wanted_picture(turn)
        if not turn.call:
            return
        arguments = read_arguments(turn.call)
        yield {"type": "image_started"}
        turn.fresh = []
        try:
            turn.image_id = await self.picture(turn.companion, turn.love, turn.chat_id, arguments)
            turn.fresh.append(turn.image_id)
            yield {"type": "image", "url": f"/api/images/{turn.image_id}"}
        except Exception as error:  # noqa: BLE001 - shown in the chat
            logger.exception("Image failed")
            yield {"type": "error", "text": f"The picture did not come out: {failure_reason(error)}"}

    async def keep_things(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """Save pictures in Luna Visia and documents in Luna Lexia. After the picture: "take a selfie and save it in
        Visia" saves the new one, and nothing older if it failed."""
        turn.kept = await self.save_pictures(turn.companion, turn.calls, turn.rows, turn.fresh)
        if turn.kept:
            yield {"type": "kept", "pictures": turn.kept}
        if wants_documents_saved(turn.calls, turn.rows):
            yield {"type": "status", "text": "Saving it in Luna Lexia"}
            filed = await self.save_documents(turn.calls, turn.rows)
            yield {"type": "filed", "documents": filed}
            turn.kept = [*turn.kept, *filed]

    async def say_something(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """When she only sent a picture, a reaction or a note: let her say something with it."""
        done = turn.did()
        if turn.text.strip() or not done:
            return
        follow = [*turn.messages,
                  {"role": "assistant", "content": "", "tool_calls": [call for call, _ in done]},
                  *({"role": "tool", "content": result} for _, result in done)]
        try:
            async for piece in self.ollama.chat(follow, seeing=turn.seeing):
                if "text" in piece:
                    turn.text += piece["text"]
                    yield {"type": "text", "text": piece["text"]}
        except Exception:  # noqa: BLE001 - the picture or reaction alone is enough
            logger.exception("Caption failed")

    async def learn(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """What this turn taught her, besides what her remember tool saved: shown with it under her reply."""
        yours = last_message(turn.rows)
        if self.rememberer is None or turn.seeing or yours is None:
            return
        before = next((row["content"] or "" for row in reversed(turn.rows[:-1]) if row["role"] != "user"), "")
        try:
            learnt = await self.rememberer.after_turn(turn.companion["id"], " ".join(before.split()),
                                                      " ".join((yours["content"] or "").split()),
                                                      " ".join(turn.text.split()))
        except Exception:  # noqa: BLE001 - her reply stands without it
            logger.exception("Remembering after the turn failed")
            return
        known = {item["fact"] for item in turn.remembered}
        new = [{key: item[key] for key in ("about", "fact", "replaced") if key in item}
               for item in learnt if item["fact"] not in known]
        if new:
            turn.remembered = [*turn.remembered, *new]
            yield {"type": "remembered", "facts": [item["fact"] for item in turn.remembered]}

    def upkept(self, task: asyncio.Task) -> None:
        self.upkeeps.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Her memory's upkeep failed", exc_info=task.exception())

    async def placement(self, companion_id: int, who: str, fact: str) -> tuple[bool, str | None]:
        """Whether a fact she chose to remember says something she does not have yet, by meaning, and the line of
        her memory it corrects, if any (app/remembering.py)."""
        if self.rememberer is None:
            return True, None
        companion = await asyncio.to_thread(self.store.companion, companion_id)
        if companion is None:
            return False, None
        placed = await self.rememberer.placed(companion, who, [fact])
        return (True, placed[0][1]) if placed else (False, None)

    async def remember(self, companion_id: int, calls: list[dict[str, Any]]) -> list[dict[str, str]]:
        """The facts she chose to remember, added to her memory for every chat; the ones that are new, each with
        whom it is about ("them": her memory of you, "me": her bio)."""
        remembered = []
        for arguments in calls_of(calls, "remember"):
            fact = fact_of(arguments)
            about_her = str(arguments.get("about") or "").lower() == "me"
            saved = await self.remember_fact(companion_id, about_herself(fact) if about_her else fact, about_her)
            if saved:
                remembered.append(saved)
        return remembered

    async def remember_fact(self, companion_id: int, fact: str, about_her: bool) -> dict[str, str] | None:
        """One fact into her memory, or into her bio when it is about herself, so she says the same next time; None
        when she has it."""
        if not fact:
            return None
        keep, replaces = await self.placement(companion_id, "her" if about_her else "you", fact)
        if not keep:
            return None
        if replaces and await asyncio.to_thread(self.store.correct, companion_id, replaces, fact):
            return {"about": "them", "fact": fact, "replaced": replaces}
        if about_her:
            added = await asyncio.to_thread(self.store.add_to_bio, companion_id, [fact], SociaConfig.ABOUT_CHARS)
        else:
            added = await asyncio.to_thread(self.store.remember, companion_id, fact, SociaConfig.MEMORY_CHARS)
        if not added:
            return None
        return {"about": "me" if about_her else "them", "fact": fact}

    async def forget(self, companion_id: int, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The lines of her memory she was told are wrong and forgot, found by their words or meaning; each shown
        under her reply as forgotten, so the owner can put it back."""
        forgot = []
        for arguments in calls_of(calls, "forget"):
            line = await self.line_meant(companion_id, fact_of(arguments))
            if line and await asyncio.to_thread(self.store.forget_line, companion_id, line):
                logger.info("Forgot, as told: %s", line)
                forgot.append({"about": "them", "fact": line, "forgot": True})
        return forgot

    async def line_meant(self, companion_id: int, wording: str) -> str | None:
        """The line of her memory ``wording`` is about, by meaning or by its exact words."""
        companion = await asyncio.to_thread(self.store.companion, companion_id)
        if not wording or companion is None:
            return None
        line = await self.rememberer.find_line(companion, wording) if self.rememberer is not None else None
        return line if line is not None else same_line(companion.get("memory") or "", wording)

    async def write_notes(self, chat_id: int, calls: list[dict[str, Any]]) -> list[str]:
        """What she wrote down with note, added to the chat's private notes."""
        noted = []
        for arguments in calls_of(calls, "note"):
            note = " ".join(str(arguments.get("text") or "").split())[:SociaConfig.NOTE_CHARS]
            if note:
                await asyncio.to_thread(self.store.add_note, chat_id, note, SociaConfig.NOTES_CHARS)
                noted.append(note)
        return noted

    async def save_pictures(self, companion: dict[str, Any], calls: list[dict[str, Any]],
                            rows: list[dict[str, Any]], fresh: list[int] | None = None) -> list[dict[str, Any]]:
        """Save the chat's latest pictures in Luna Visia when she called save_picture, or when the owner plainly asked
        and she only said she would: among their hidden images, unless the owner asked for their gallery. Each picture
        with its Visia name, whether it is hidden, or the error. ``fresh`` is the picture she took this turn, when she
        tried to take one: then that is what is saved, and nothing older if it did not come out."""
        call, last = first_call(calls, "save_picture"), last_message(rows)
        if call is None and not (last and asks_to_keep(last["content"] or "", bool(last.get("image_id")))):
            return []
        if fresh is not None:
            pictures = [{"image_id": image_id} for image_id in fresh]
            if not pictures:
                return [{"error": "The picture did not come out, so there was nothing new to save."}]
        else:
            count = how_many(arguments_of(call) or {}, "pictures")
            pictures = [row for row in reversed(rows) if row.get("image_id")][:count]
        if not pictures:
            return [{"error": "There is no picture in this chat to save."}]
        hidden = stays_hidden(last)
        return [await self.save_picture(companion, row, hidden) for row in pictures]

    async def save_picture(self, companion: dict[str, Any], row: dict[str, Any], hidden: bool) -> dict[str, Any]:
        """Save one picture in Luna Visia, unless it is among the hidden images already."""
        url = f"/api/images/{row['image_id']}"
        if hidden and row.get("image_visia_hidden"):
            return {"url": url, "name": row["image_visia_hidden"], "hidden": True, "already": True}
        image = await asyncio.to_thread(self.store.image, row["image_id"])
        path = self.config.images_dir / image["file"] if image else None
        if self.vault is None or path is None or not path.exists():
            return {"url": url, "error": "That picture could not be saved here."}
        try:
            answer = await self.vault.keep(await asyncio.to_thread(path.read_bytes), picture_name(image, companion["name"]),
                                           picture_tags(image, companion["name"]), hidden)
        except VisiaError as error:
            return {"url": url, "error": str(error)}
        if hidden:
            await asyncio.to_thread(self.store.set_visia_hidden, row["image_id"], answer["name"])
            row["image_visia_hidden"] = answer["name"]
        return {"url": url, "name": answer["name"], "hidden": hidden,
                **({"already": True} if answer.get("status") == "duplicate" else {})}

    async def save_documents(self, calls: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Save the documents (or photos of documents) the owner sent last in Luna Lexia: among their hidden
        documents, unless their own words ask for their library. Each with its Lexia name, or the error."""
        count = how_many(arguments_of(first_call(calls, "save_document")) or {}, "documents")
        hidden = stays_hidden(last_message(rows))
        sent = [row for row in reversed(rows) if row["role"] == "user"
                and (row.get("document_id") or (row.get("image_id") and row.get("image_kind") == "photo"))][:count]
        if not sent:
            return [{"document": True, "error": "They have not sent a document or a photo of one in this chat."}]
        return [{"document": True, **await self.save_document(row, hidden)} for row in sent]

    async def save_document(self, row: dict[str, Any], hidden: bool) -> dict[str, Any]:
        """Save one document, or photo of one, in Luna Lexia, unless it is among the hidden documents already."""
        if row.get("document_id"):
            kind, row_id = "document", row["document_id"]
            stored = await asyncio.to_thread(self.store.document, row_id)
            name, already = (stored or {}).get("title"), row.get("document_lexia_hidden")
        else:
            kind, row_id = "image", row["image_id"]
            stored = await asyncio.to_thread(self.store.image, row_id)
            name, already = picture_name(stored or {}), row.get("image_lexia_hidden")
        url = f"/api/{kind}s/{row_id}"
        if hidden and already:
            return {"url": url, "name": already, "hidden": True, "already": True}
        path = self.config.images_dir / stored["file"] if stored else None
        if self.lexia is None or path is None or not path.exists():
            return {"url": url, "error": "That document could not be saved here."}
        try:
            answer = await self.lexia.keep(await asyncio.to_thread(path.read_bytes), name, hidden)
        except LexiaError as error:
            return {"url": url, "error": str(error)}
        if hidden:
            await asyncio.to_thread(self.store.set_lexia_hidden, kind, row_id, answer["name"])
        return {"url": url, "name": answer["name"], "title": answer.get("title"), "hidden": hidden,
                **({"already": True} if answer.get("status") == "duplicate" else {})}

    async def react(self, calls: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Her reaction on the owner's last message, if she called react with one she has; else None."""
        call = next((c for c in calls if (c.get("function") or {}).get("name") == "react"), None)
        if call is None or not rows or rows[-1]["role"] != "user":
            return None
        arguments = call["function"].get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                return None
        emoji = str(arguments.get("emoji") or "").strip()
        # A model may drop the emoji's variation selector (❤ for ❤️); either is the same reaction.
        emoji = next((r for r in REACTIONS if emoji and emoji.replace("\ufe0f", "") == r.replace("\ufe0f", "")), None)
        if emoji is None:
            return None
        await asyncio.to_thread(self.store.set_reaction, rows[-1]["id"], emoji)
        return {"message_id": rows[-1]["id"], "reaction": emoji}

    async def asks_by_meaning(self, her: str, name: str, rows: list[dict[str, Any]]) -> bool:
        """Whether the owner's last message asks for a picture of her, as the chat model reads it: the word checks
        missed "yeah sure... can you do another pose in this outfit?" after her "Want another shot?" (15 December),
        and she described a picture she could not take."""
        lines = [f"{her if row['role'] == 'luna' else name}: {' '.join((row['content'] or '').split())[:300]}"
                 + (" [sent a picture]" if row.get("image_id") and row["role"] == "luna" else "")
                 for row in rows[-6:] if row["content"] or row.get("image_id")]
        try:
            last = " ".join((rows[-1]["content"] or "").split())[:300] if rows else ""
            answer = await self.ollama.complete(ASK_PROMPT.format(her=her, name=name, transcript="\n".join(lines),
                                                                  last=last))
        except Exception as error:  # noqa: BLE001 - no camera, as before
            logger.warning("Could not check for a picture asked for: %s", error)
            return False
        # The words must be in the message: a quote it made up asks for nothing.
        quote = " ".join(answer.strip().strip("\"'*").split()).casefold().rstrip(".!?… ")
        asked = len(quote) > 3 and not quote.startswith("none") and quote in " ".join(last.split()).casefold()
        logger.info("Picture asked for, by meaning: %s (%r)", "yes" if asked else "no", answer[:40])
        return asked

    async def promised_picture(self, her: str, name: str, rows: list[dict[str, Any]],
                               text: str) -> dict[str, Any] | None:
        """A create_image call for the picture her reply promises, or None if it promises none."""
        lines = [f"{her if row['role'] == 'luna' else name}: {' '.join((row['content'] or '').split())[:300]}"
                 for row in rows[-6:] if row["content"]]
        lines.append(f"{her}: {' '.join(text.split())}")
        try:
            answer = await self.ollama.complete(PROMISE_PROMPT.format(her=her, name=name, transcript="\n".join(lines)))
        except Exception as error:  # noqa: BLE001 - her text alone goes out
            logger.warning("Could not check for a promised picture: %s", error)
            return None
        answer = answer.strip().strip('"')
        if len(answer) < 20 or answer.upper().startswith("NONE"):
            return None
        return picture_call(answer)

    async def picture(self, companion: dict[str, Any], love: str, chat_id: int, arguments: dict[str, Any]) -> int:
        companion_id = companion["id"]
        description = plain_description(arguments.get("description")) or "a cosy selfie"
        # Her pictures, her profile picture among them, drawn at random, the ones used lately less likely
        # (app/poses.py): no one picture of hers sets her face and look in every picture.
        profile = self.config.profile_path(companion_id)
        pool = [profile] * profile.exists() + self.config.references(companion_id)
        lunas: list[Path] = []
        if arguments.get("include_luna") and pool:
            history = await asyncio.to_thread(self.store.reference_history, companion_id,
                                              list(SociaConfig.LIKED_REACTIONS))
            lunas = poses.chosen(pool, history, datetime.now(timezone.utc), SociaConfig.PICTURE_REFERENCES)
        photo = await asyncio.to_thread(self.store.last_photo, chat_id) if arguments.get("use_their_photo") else None
        # The owner too, in a new picture of the two of them (in their own photo they are already): one of their
        # pictures, drawn the same way.
        them: list[Path] = []
        if lunas and not photo and (arguments.get("include_them") or await self.asked_together(chat_id)):
            history = await asyncio.to_thread(self.store.reference_history, companion_id,
                                              list(SociaConfig.LIKED_REACTIONS))
            theirs = {name.removeprefix(OWNER_REFERENCE): past for name, past in history.items()
                      if name.startswith(OWNER_REFERENCE)}
            them = poses.chosen(self.config.owner_faces(), theirs, datetime.now(timezone.utc), 1)
        prompt, order = image_prompt(description, len(lunas), photo is not None, bool(them))
        pictures = {"luna": iter(lunas), "them": iter(them),
                    "photo": iter([self.config.images_dir / photo["file"]] if photo else [])}
        references = [next(pictures[name]).read_bytes() for name in order]
        image = await self.drawn(prompt, references, self.known_people(companion, love))
        file = await asyncio.to_thread(self.save_file, image, ".png")
        image_id = await asyncio.to_thread(self.store.add_image, chat_id, "generated", file, description)
        if lunas or them:
            await asyncio.to_thread(self.store.add_picture_references, companion_id, image_id,
                                    [path.name for path in lunas] + [OWNER_REFERENCE + path.name for path in them])
        return image_id

    async def drawn(self, prompt: str, references: list[bytes], people: dict[str, list[Path]]) -> bytes:
        """The picture, with each person in it once, by face recognition before and after the image model draws.

        Before: a reference with someone in it twice is cut down to one of them (Faces.once_each), since the
        image model copies its references' people. After: a picture with someone in it twice is drawn again, with
        another seed and told more firmly, up to PICTURE_ATTEMPTS times; if none comes out right, the one with the
        fewest extra faces is kept. Without face recognition, the first picture is kept as it is.
        """
        if self.faces is not None:
            references = await asyncio.to_thread(self.once_each, references)
        best, fewest = b"", None
        for attempt in range(SociaConfig.PICTURE_ATTEMPTS):
            # Sentia's image service empties the GPU of Ollama's models first, and leaves it empty after; it draws
            # each picture with a new random seed.
            image = await self.images.generate(prompt if not attempt else f"{prompt} {EACH_PERSON_ONCE}", references)
            extra = await asyncio.to_thread(self.extra_faces, image, people)
            if fewest is None or extra < fewest:
                best, fewest = image, extra
            if not extra:
                break
            logger.info("Picture %d of %d shows someone twice (%d extra faces)", attempt + 1,
                        SociaConfig.PICTURE_ATTEMPTS, extra)
        return best

    def once_each(self, references: list[bytes]) -> list[bytes]:
        try:
            return [self.faces.once_each(data) for data in references]
        except Exception as error:  # noqa: BLE001 - drawn from the references as they are
            logger.warning("Could not read the references' faces: %s", error)
            return references
        finally:
            # Off the GPU while the image model draws.
            self.faces.unload()

    def extra_faces(self, image: bytes, people: dict[str, list[Path]]) -> int:
        """Faces too many in a drawn picture (someone seen twice); 0 without face recognition, or if it fails."""
        if self.faces is None:
            return 0
        try:
            return self.faces.repeats(image, people)
        except Exception as error:  # noqa: BLE001 - the picture is kept as it is
            logger.warning("Could not check the picture's faces: %s", error)
            return 0
        finally:
            self.faces.unload()

    async def asked_together(self, chat_id: int) -> bool:
        """Whether the owner's messages she has not answered ask for the two of them in a picture."""
        rows = await asyncio.to_thread(self.store.recent, chat_id, SociaConfig.HISTORY_MESSAGES)
        return any(TOGETHER.search(row["content"] or "") for row in unanswered(rows))
