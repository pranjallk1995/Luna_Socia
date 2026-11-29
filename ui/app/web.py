"""Luna Socia's page and API, for the owner only, behind Luna's single sign-on.

The page lists the owner's girlfriends (companions) and creates new ones; everything else
(chats, pictures, memory, voice) belongs to one of them.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import json
import logging
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from app.apps import LunaApps
from app.avatar import Avatar
from app.chat import Conversation, normalized_photo, serialize, serialize_chat, serialize_companion
from app.config import SociaConfig
from app.documents import Lexia, LexiaError, is_pdf
from app.images import ImageService
from app import model_usage
from app.memory import ExportError, MemoryReader, parse_export
from app.persona import CHOICES, DEFAULT_PERSONA, REACTIONS, STYLES, VOICE_IDS, VOICES, clean_persona, example
from app.store import SociaStore
from app.visia import HiddenVault, VisiaError, picture_name, picture_tags
from app.voice import SAMPLE, Voice

logger = logging.getLogger("socia")
# While she takes a picture nothing else is sent; a comment this often keeps tunnels and phones connected.
KEEPALIVE_SECONDS = 15

STATIC = Path(__file__).parent / "static"
REFERENCE_NAME = re.compile(r"\d+-[0-9a-f]{8}\.jpg")


def asset_version() -> str:
    """A short hash of the page's own files, so a new release gets new asset URLs."""
    digest = hashlib.sha256()
    for name in ("app.js", "styles.css"):
        digest.update((STATIC / name).read_bytes())
    return digest.hexdigest()[:12]


class Assets(StaticFiles):
    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def message_page(title: str, message: str, status: int) -> HTMLResponse:
    return HTMLResponse(
        "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title>"
        "<body style='font-family:ui-monospace,monospace;background:#111;color:#f5f5f5;display:grid;place-items:center;"
        f"min-height:90vh;margin:0 16px'><main style='max-width:40rem'><h1>{html.escape(title)}</h1><p>{message}</p></main>",
        status_code=status,
    )


class Sessions:
    """Who a luna_sso cookie belongs to, asked of Sentia's auth service and remembered briefly."""

    def __init__(self, config: SociaConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url = f"{config.auth_internal_url}/session"
        self.client = httpx.AsyncClient(transport=transport, timeout=5.0)
        self.known: dict[str, tuple[dict[str, Any] | None, float]] = {}

    async def user(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        cached = self.known.get(token)
        if cached and time.monotonic() - cached[1] < SociaConfig.SESSION_RECHECK_SECONDS:
            return cached[0]
        try:
            response = await self.client.get(self.url, headers={SociaConfig.SESSION_HEADER: token})
            user = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return cached[0] if cached else None
        if len(self.known) > 256:
            self.known.clear()
        self.known[token] = (user, time.monotonic())
        return user


def download_name(image: dict[str, Any], suffix: str) -> str:
    """A downloaded picture's file name: "luna-2026-11-11-1615.png", or "photo-..." for the owner's photos."""
    sender = (image.get("companion_name") or "picture") if image.get("kind") == "generated" else "photo"
    sender = re.sub(r"[^a-z0-9]+", "-", sender.casefold()).strip("-") or "picture"
    created = image.get("created_at")
    stamp = created.astimezone().strftime("%Y-%m-%d-%H%M") if created else str(image.get("id", ""))
    return f"{sender}-{stamp}{suffix}"


def first_name(user: dict[str, Any]) -> str:
    return (str(user.get("name") or "").split() or [""])[0]


def create_app(config: SociaConfig, store: SociaStore, conversation: Conversation, images: ImageService, voice: Voice,
               auth_transport: httpx.AsyncBaseTransport | None = None, reader: MemoryReader | None = None,
               apps: LunaApps | None = None, vault: HiddenVault | None = None, lexia: Lexia | None = None) -> Starlette:
    sessions = Sessions(config, auth_transport)
    vault = vault or HiddenVault(config)
    lexia = lexia or Lexia(config)
    samples: dict[str, bytes] = {}

    async def owner(request: Request) -> dict[str, Any] | Response:
        """The owner's session, or the page or error to answer with."""
        user = await sessions.user(request.cookies.get(SociaConfig.COOKIE_NAME))
        wants_page = not request.url.path.startswith("/api/")
        if user is None:
            if wants_page:
                here = f"{config.public_url}{request.url.path}"
                return RedirectResponse(f"{config.auth_public_url}/login?next={quote(here, safe='')}", 303)
            return JSONResponse({"error": "not signed in"}, 401)
        if user.get("user_id") != SociaConfig.OWNER_ID:
            if wants_page:
                return message_page("Owner only", "Luna Socia is the owner's private conversation.", 403)
            return JSONResponse({"error": "owner only"}, 403)
        return user

    async def her(request: Request) -> dict[str, Any] | Response:
        """The girlfriend named in the path, for the owner, or the error to answer with."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        row = await asyncio.to_thread(store.companion, request.path_params["companion_id"])
        return row if row else JSONResponse({"error": "no such girlfriend"}, 404)

    def companion_json(row: dict[str, Any]) -> dict[str, Any]:
        found = serialize_companion(row)
        found["has_profile"] = config.profile_path(row["id"]).exists()
        found["memory_progress"] = reader.progress(row) if reader else {
            "sources": int(row.get("sources") or 0), "read": int(row.get("read") or 0), "reading": False, "error": None}
        return found

    def her_fields(body: dict[str, Any], current: dict[str, Any] | None) -> dict[str, Any] | str:
        """What a create or edit changes, checked; or what is wrong with it."""
        fields: dict[str, Any] = {}
        if "name" in body or current is None:
            name = " ".join(str(body.get("name") or "").split())[:SociaConfig.NAME_CHARS]
            if not name:
                return "Give her a name."
            fields["name"] = name
        if "persona" in body or current is None:
            if not isinstance(body.get("persona", {}), dict):
                return "persona must be an object."
            fields["persona"] = clean_persona(body.get("persona") or {}, current and current.get("persona"))
        if "voice" in body:
            if body["voice"] not in VOICE_IDS:
                return "Choose one of her voices."
            fields["voice"] = body["voice"]
        if "memory" in body:
            fields["memory"] = str(body.get("memory") or "").strip()[:SociaConfig.MEMORY_CHARS]
        return fields

    page = (STATIC / "index.html").read_text().replace("__ASSETS__", asset_version()).replace("__BRAND__", SociaConfig.BRAND)

    async def index(request: Request) -> Response:
        user = await owner(request)
        return user if isinstance(user, Response) else HTMLResponse(page, headers={"Cache-Control": "no-store"})

    async def options(request: Request) -> Response:
        """The choices a girlfriend is made from, for the page's create and edit form."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        styles = [{"id": key, "label": style["label"], "example": example({**DEFAULT_PERSONA, "style": key})}
                  for key, style in STYLES.items()]
        return JSONResponse({"styles": styles, "lengths": list(CHOICES["length"]), "emoji": list(CHOICES["emoji"]),
                             "languages": list(CHOICES["language"]), "voices": VOICES, "reactions": REACTIONS,
                             "default_persona": DEFAULT_PERSONA,
                             "default_voice": config.tts_voice if config.tts_voice in VOICE_IDS else VOICES[0]["id"],
                             "limits": {"name": SociaConfig.NAME_CHARS, "about": SociaConfig.ABOUT_CHARS,
                                        "memory": SociaConfig.MEMORY_CHARS, "references": SociaConfig.MAX_REFERENCES,
                                        "photos": SociaConfig.PHOTOS_SEEN,
                                        "export_bytes": SociaConfig.MAX_EXPORT_BYTES}})

    async def companions(request: Request) -> Response:
        """Every girlfriend (GET), or a new one (POST {name, persona, voice})."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        if request.method == "POST":
            try:
                body = await request.json()
            except ValueError:
                return JSONResponse({"error": "Send her as JSON."}, 400)
            fields = her_fields(body if isinstance(body, dict) else {}, None)
            if isinstance(fields, str):
                return JSONResponse({"error": fields}, 400)
            voice_id = fields.get("voice") or config.tts_voice
            row = await asyncio.to_thread(store.create_companion, fields["name"], fields["persona"],
                                          voice_id if voice_id in VOICE_IDS else VOICES[0]["id"])
            return JSONResponse({"companion": companion_json(row)}, 201)
        rows = await asyncio.to_thread(store.companions)
        return JSONResponse({"companions": [companion_json(row) for row in rows]})

    async def companion(request: Request) -> Response:
        row = await her(request)
        if isinstance(row, Response):
            return row
        if request.method == "DELETE":
            if conversation.turn.locked():
                return JSONResponse({"error": "She is still answering."}, 409)
            files = await asyncio.to_thread(store.delete_companion, row["id"])
            for file in files or []:
                (config.images_dir / file).unlink(missing_ok=True)
            shutil.rmtree(config.companion_dir(row["id"]), ignore_errors=True)
            return JSONResponse({"deleted": True})
        if request.method == "PATCH":
            try:
                body = await request.json()
            except ValueError:
                return JSONResponse({"error": "Send the changes as JSON."}, 400)
            fields = her_fields(body if isinstance(body, dict) else {}, row)
            if isinstance(fields, str):
                return JSONResponse({"error": fields}, 400)
            row = await asyncio.to_thread(store.update_companion, row["id"], fields)
        return JSONResponse({"companion": companion_json(row)})

    async def chats(request: Request) -> Response:
        """Her chats, newest activity first. Chats start with their first message (see send)."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        rows = await asyncio.to_thread(store.chats, row["id"])
        return JSONResponse({"chats": [serialize_chat(chat) for chat in rows]})

    async def chat(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        chat_id = request.path_params["chat_id"]
        if request.method == "DELETE":
            if conversation.turn.locked():
                return JSONResponse({"error": "She is still answering."}, 409)
            files = await asyncio.to_thread(store.delete_chat, chat_id)
            if files is None:
                return JSONResponse({"error": "no such chat"}, 404)
            for file in files:
                (config.images_dir / file).unlink(missing_ok=True)
            return JSONResponse({"deleted": True})
        if request.method == "PATCH":
            body = await request.json()
            title = " ".join(str(body.get("title") or "").split())[:SociaConfig.CHAT_TITLE_CHARS]
            if not title:
                return JSONResponse({"error": "Give the chat a name."}, 400)
            row = await asyncio.to_thread(store.rename_chat, chat_id, title)
            if row is None:
                return JSONResponse({"error": "no such chat"}, 404)
        else:
            row = await asyncio.to_thread(store.chat, chat_id)
            if row is None:
                return JSONResponse({"error": "no such chat"}, 404)
        return JSONResponse({"chat": serialize_chat(row)})

    async def messages(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        chat_id = request.path_params["chat_id"]
        try:
            before = int(request.query_params["before"]) if request.query_params.get("before") else None
        except ValueError:
            return JSONResponse({"error": "before must be a message id"}, 400)
        if await asyncio.to_thread(store.chat, chat_id) is None:
            return JSONResponse({"error": "no such chat"}, 404)
        rows = await asyncio.to_thread(store.recent, chat_id, SociaConfig.MESSAGES_PAGE, before)
        return JSONResponse({"messages": [serialize(row) for row in rows], "page": SociaConfig.MESSAGES_PAGE})

    async def message(request: Request) -> Response:
        """Change the words of one of your messages (PUT), or forget a message (DELETE)."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        if conversation.turn.locked():
            return JSONResponse({"error": "She is still answering."}, 409)
        if request.method == "PUT":
            return await edit_message(request)
        # Forgotten with its photo or picture; she no longer sees it either.
        files = await asyncio.to_thread(store.delete_message, request.path_params["message_id"])
        if files is None:
            return JSONResponse({"error": "no such message"}, 404)
        for file in files:
            (config.images_dir / file).unlink(missing_ok=True)
        return JSONResponse({"deleted": True})

    async def edit_message(request: Request) -> Response:
        """Your message with new words, marked edited; she reads the new words from her next reply on."""
        body = await request.json()
        content = str(body.get("content") or "").strip() if isinstance(body, dict) else ""
        if not content:
            return JSONResponse({"error": "Say something, or delete the message."}, 400)
        found = await asyncio.to_thread(store.message, request.path_params["message_id"])
        if found is None:
            return JSONResponse({"error": "no such message"}, 404)
        if found["role"] != "user":
            return JSONResponse({"error": "Only your own messages can be edited."}, 400)
        if not found["content"]:
            return JSONResponse({"error": "A photo without words has nothing to edit."}, 400)
        row = await asyncio.to_thread(store.edit_message, found["id"], content)
        return JSONResponse({"message": serialize(row)})

    async def forget(request: Request) -> Response:
        """Take back a fact she saved with one of her replies: out of her memory of you, or out of her bio."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        forgotten = await asyncio.to_thread(store.forget_remembered, request.path_params["message_id"],
                                            request.path_params["index"])
        if forgotten is None:
            return JSONResponse({"error": "She has no such fact from that message."}, 404)
        row, found = forgotten
        return JSONResponse({"message": serialize(row), "found": found})

    async def react(request: Request) -> Response:
        """The owner's reaction on one of her messages: an emoji to put it on, or null to take it off."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        body = await request.json()
        reaction = body.get("reaction") if isinstance(body, dict) else None
        if reaction is not None and reaction not in REACTIONS:
            return JSONResponse({"error": f"React with one of {' '.join(REACTIONS)}."}, 400)
        message = await asyncio.to_thread(store.message, request.path_params["message_id"])
        if message is None:
            return JSONResponse({"error": "no such message"}, 404)
        if message["role"] != "luna":
            return JSONResponse({"error": "Only her messages take your reactions."}, 400)
        row = await asyncio.to_thread(store.set_reaction, message["id"], reaction)
        return JSONResponse({"message": serialize(row)})

    # Answers still running after their page went away; kept so they are not garbage-collected.
    answering: set[asyncio.Task[None]] = set()

    async def send(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        form = await request.form(max_part_size=SociaConfig.MAX_UPLOAD_BYTES)
        text = str(form.get("text") or "").strip()
        uploads = [u for u in form.getlist("photo") if hasattr(u, "read")]
        if len(uploads) > SociaConfig.PHOTOS_SEEN:
            return JSONResponse({"error": f"Send {SociaConfig.PHOTOS_SEEN} photos at most at once."}, 400)
        photo = [await upload.read() for upload in uploads]
        # PDFs sent beside (or instead of) photos; she reads their text.
        sent_documents = [u for u in form.getlist("document") if hasattr(u, "read")]
        if len(sent_documents) > SociaConfig.PHOTOS_SEEN:
            return JSONResponse({"error": f"Send {SociaConfig.PHOTOS_SEEN} documents at most at once."}, 400)
        documents = [(upload.filename or "document.pdf", await upload.read()) for upload in sent_documents]
        if any(not is_pdf(data) for _, data in documents):
            return JSONResponse({"error": "Only PDF documents can be sent."}, 400)
        try:
            companion_id = int(form.get("companion_id") or "")
            chat_id = int(form["chat_id"]) if form.get("chat_id") else None
            # One of your messages to answer again, after you edited it; what came after it goes.
            resend = int(form["resend"]) if form.get("resend") else None
            # An earlier message of this chat that yours answers, quoted above it.
            reply_to = int(form["reply_to"]) if form.get("reply_to") else None
        except ValueError:
            return JSONResponse({"error": "companion_id, chat_id, resend and reply_to must be ids"}, 400)
        if reply_to is not None:
            quoted = await asyncio.to_thread(store.message, reply_to)
            if quoted is None or chat_id is None or quoted["chat_id"] != chat_id:
                return JSONResponse({"error": "The message you replied to is not in this chat any more."}, 404)
        if resend is not None:
            again = await asyncio.to_thread(store.message, resend)
            if again is None or again["role"] != "user" or chat_id is None or again["chat_id"] != chat_id:
                return JSONResponse({"error": "That message is not one of yours in this chat."}, 404)
        elif not text and not photo and not documents:
            return JSONResponse({"error": "Say something or send a photo."}, 400)
        row = await asyncio.to_thread(store.companion, companion_id)
        if row is None:
            return JSONResponse({"error": "That girlfriend was deleted."}, 404)
        if chat_id is not None:
            existing = await asyncio.to_thread(store.chat, chat_id)
            if existing is None or existing["companion_id"] != companion_id:
                return JSONResponse({"error": "That chat was deleted."}, 404)
        if conversation.turn.locked():
            return JSONResponse({"error": "She is still answering the last message."}, 409)

        # Her answer runs on its own, so a page that drops off (a phone losing signal mid-picture)
        # does not cancel it: the picture and her reply are saved and appear when the chat reloads.
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def reply() -> None:
            try:
                answer = (conversation.resend(row, chat_id, resend, await owner_name(user), str(form.get("timezone") or ""))
                          if resend is not None else
                          conversation.send(row, chat_id, text, photo or None, await owner_name(user),
                                            str(form.get("timezone") or ""), reply_to, documents))
                async for event in answer:
                    queue.put_nowait(event)
            except Exception as error:  # noqa: BLE001 - shown in the chat
                logger.exception("Her answer failed")
                queue.put_nowait({"type": "error", "text": f"{row['name']} could not answer: {error}"})
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(reply())
        answering.add(task)
        task.add_done_callback(answering.discard)

        async def events():
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), KEEPALIVE_SECONDS)
                except TimeoutError:
                    yield ": still here\n\n"
                    continue
                if event is None:
                    return
                yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    async def image(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        row = await asyncio.to_thread(store.image, int(request.path_params["image_id"]))
        path = config.images_dir / row["file"] if row else None
        if not path or not path.exists():
            return JSONResponse({"error": "no such image"}, 404)
        if request.query_params.get("download"):
            # Named for who sent it and when: "luna-2026-11-11-1615.png", or "photo-..." for yours.
            return FileResponse(path, filename=download_name(row, path.suffix),
                                headers={"Cache-Control": "private, no-cache"})
        return FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    async def document(request: Request) -> Response:
        """A document sent in the chat, opened in the browser under the name it was sent with."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        row = await asyncio.to_thread(store.document, int(request.path_params["document_id"]))
        path = config.images_dir / row["file"] if row else None
        if not path or not path.exists():
            return JSONResponse({"error": "no such document"}, 404)
        disposition = "attachment" if request.query_params.get("download") else "inline"
        return FileResponse(path, media_type="application/pdf", filename=row["title"], content_disposition_type=disposition,
                            headers={"Cache-Control": "private, max-age=31536000, immutable"})

    async def keep_document(request: Request) -> Response:
        """Keep a document sent in the chat among your hidden documents in Luna Lexia, once."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        row = await asyncio.to_thread(store.document, int(request.path_params["document_id"]))
        path = config.images_dir / row["file"] if row else None
        if not path or not path.exists():
            return JSONResponse({"error": "no such document"}, 404)
        if row.get("lexia_hidden"):
            return JSONResponse({"name": row["lexia_hidden"], "status": "duplicate"})
        try:
            kept = await lexia.keep(await asyncio.to_thread(path.read_bytes), row["title"])
        except LexiaError as error:
            return JSONResponse({"error": str(error)}, 502)
        await asyncio.to_thread(store.set_lexia_hidden, "document", row["id"], kept["name"])
        return JSONResponse({"name": kept["name"], "status": kept.get("status", "created"), "title": kept.get("title")})

    async def keep_hidden(request: Request) -> Response:
        """Keep a chat picture (hers or your photo) among your hidden images in Luna Visia, once."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        row = await asyncio.to_thread(store.image, int(request.path_params["image_id"]))
        path = config.images_dir / row["file"] if row else None
        if not path or not path.exists():
            return JSONResponse({"error": "no such image"}, 404)
        if row.get("visia_hidden"):
            return JSONResponse({"name": row["visia_hidden"], "status": "duplicate"})
        try:
            kept = await vault.keep(await asyncio.to_thread(path.read_bytes), picture_name(row), picture_tags(row))
        except VisiaError as error:
            return JSONResponse({"error": str(error)}, 502)
        await asyncio.to_thread(store.set_visia_hidden, row["id"], kept["name"])
        return JSONResponse({"name": kept["name"], "status": kept.get("status", "created")})

    async def profile(request: Request) -> Response:
        row = await her(request)
        if isinstance(row, Response):
            return row
        path = config.profile_path(row["id"])
        if request.method == "POST":
            form = await request.form(max_part_size=SociaConfig.MAX_UPLOAD_BYTES)
            upload = form.get("photo")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "Choose a picture."}, 400)
            data = await asyncio.to_thread(normalized_photo, await upload.read())
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            await new_profile(row, path)
            return JSONResponse({"saved": True})
        if not path.exists():
            return JSONResponse({"error": "She has no profile picture yet."}, 404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def new_profile(row: dict[str, Any], path: Path) -> None:
        """What follows a new profile picture: her looks are read again from it on her next reply."""
        # A crop chosen for the old picture would cut the new one anywhere.
        Avatar(path).reset()
        # A new face needs its own confirmation that it is AI-generated before nude pictures.
        persona = clean_persona({"nude_pictures": "off"}, row.get("persona"))
        await asyncio.to_thread(store.update_companion, row["id"], {"persona": persona})

    async def reference_to_profile(request: Request) -> Response:
        """One of her other pictures becomes her profile picture; the old profile picture takes its place."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        name = request.path_params["name"]
        chosen = config.references_dir(row["id"]) / name
        if not REFERENCE_NAME.fullmatch(name) or not chosen.exists():
            return JSONResponse({"error": "no such picture"}, 404)
        profile = config.profile_path(row["id"])
        data = chosen.read_bytes()
        if profile.exists():
            # A new name: a picture's address is cached for good, so the old profile picture must not reuse this one's.
            (config.references_dir(row["id"]) / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.jpg").write_bytes(profile.read_bytes())
        chosen.unlink()
        profile.write_bytes(data)
        await new_profile(row, profile)
        return JSONResponse({"saved": True})

    async def avatar(request: Request) -> Response:
        """Her round avatar, cut from the profile picture where the owner chose."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        path = config.profile_path(row["id"])
        if not path.exists():
            return JSONResponse({"error": "She has no profile picture yet."}, 404)
        image = await asyncio.to_thread(Avatar(path).render)
        return Response(image, media_type="image/png", headers={"Cache-Control": "no-cache"})

    async def avatar_crop(request: Request) -> Response:
        """Where the avatar is cut: read, chosen (PUT), or back to the default (DELETE)."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        path = config.profile_path(row["id"])
        if not path.exists():
            return JSONResponse({"error": "She has no profile picture yet."}, 404)
        avatar = Avatar(path)
        if request.method == "PUT":
            try:
                body = await request.json()
                return JSONResponse(await asyncio.to_thread(avatar.save, body))
            except (ValueError, TypeError, KeyError):
                return JSONResponse({"error": "A crop needs numbers x, y and zoom."}, 400)
        if request.method == "DELETE":
            await asyncio.to_thread(avatar.reset)
        return JSONResponse(await asyncio.to_thread(avatar.crop))

    async def references(request: Request) -> Response:
        """Her other pictures: listed, added (several at once), or one served."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        companion_id = row["id"]
        folder = config.references_dir(companion_id)
        if request.method == "POST":
            form = await request.form(max_part_size=SociaConfig.MAX_UPLOAD_BYTES)
            uploads = [u for u in form.getlist("photos") if hasattr(u, "read")]
            if not uploads:
                return JSONResponse({"error": "Choose a picture."}, 400)
            if len(config.references(companion_id)) + len(uploads) > SociaConfig.MAX_REFERENCES:
                return JSONResponse({"error": f"She can have {SociaConfig.MAX_REFERENCES} other pictures at most."}, 400)
            folder.mkdir(parents=True, exist_ok=True)
            for upload in uploads:
                data = await asyncio.to_thread(normalized_photo, await upload.read())
                # Named by the time they were added, so they keep their order.
                (folder / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.jpg").write_bytes(data)
        base = f"/api/companions/{companion_id}/references"
        return JSONResponse({"references": [{"name": path.name, "url": f"{base}/{path.name}"}
                                            for path in config.references(companion_id)],
                             "max": SociaConfig.MAX_REFERENCES})

    async def reference(request: Request) -> Response:
        row = await her(request)
        if isinstance(row, Response):
            return row
        name = request.path_params["name"]
        path = config.references_dir(row["id"]) / name
        if not REFERENCE_NAME.fullmatch(name) or not path.exists():
            return JSONResponse({"error": "no such picture"}, 404)
        if request.method == "DELETE":
            path.unlink()
            return JSONResponse({"deleted": True})
        return FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    async def owner_name(user: dict[str, Any]) -> str:
        """What she calls the owner: the name they chose, or their sign-in's first name."""
        chosen = (await asyncio.to_thread(store.owner_profile)).get("name") or ""
        return chosen or first_name(user)

    async def me(request: Request) -> Response:
        """The owner's details, as every girlfriend knows them: read, or changed (PUT)."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        if request.method == "PUT":
            try:
                body = await request.json()
            except ValueError:
                return JSONResponse({"error": "Send the details as JSON."}, 400)
            name = " ".join(str(body.get("name") or "").split())[:SociaConfig.NAME_CHARS]
            about = str(body.get("about") or "").strip()[:SociaConfig.ABOUT_CHARS]
            await asyncio.to_thread(store.set_owner_profile, name, about)
        profile = await asyncio.to_thread(store.owner_profile)
        return JSONResponse({"name": profile.get("name") or "", "about": profile.get("about") or "",
                             "signed_in_as": first_name(user), "called": profile.get("name") or first_name(user),
                             "has_picture": config.owner_picture_path.exists(),
                             "limits": {"name": SociaConfig.NAME_CHARS, "about": SociaConfig.ABOUT_CHARS}})

    async def my_picture(request: Request) -> Response:
        """The owner's profile picture: shown, changed (POST) or removed (DELETE)."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        path = config.owner_picture_path
        if request.method == "POST":
            form = await request.form(max_part_size=SociaConfig.MAX_UPLOAD_BYTES)
            upload = form.get("photo")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "Choose a picture."}, 400)
            data = await asyncio.to_thread(normalized_photo, await upload.read())
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            Avatar(path).reset()
            note = ""
            faces = conversation.faces
            if faces is not None:
                found, _ = await asyncio.to_thread(faces.read, data)
                if not conversation.saw:
                    await asyncio.to_thread(faces.unload)
                if not found:
                    note = "She could not find a face in it, so she will not know you by it in photos."
            return JSONResponse({"saved": True, **({"note": note} if note else {})})
        if request.method == "DELETE":
            path.unlink(missing_ok=True)
            Avatar(path).reset()
            return JSONResponse({"deleted": True})
        if not path.exists():
            return JSONResponse({"error": "No picture of you yet."}, 404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def my_avatar(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        path = config.owner_picture_path
        if not path.exists():
            return JSONResponse({"error": "No picture of you yet."}, 404)
        image = await asyncio.to_thread(Avatar(path).render)
        return Response(image, media_type="image/png", headers={"Cache-Control": "no-cache"})

    async def my_avatar_crop(request: Request) -> Response:
        """Where the owner's avatar is cut: read, chosen (PUT), or back to the default (DELETE)."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        path = config.owner_picture_path
        if not path.exists():
            return JSONResponse({"error": "No picture of you yet."}, 404)
        avatar = Avatar(path)
        if request.method == "PUT":
            try:
                body = await request.json()
                return JSONResponse(await asyncio.to_thread(avatar.save, body))
            except (ValueError, TypeError, KeyError):
                return JSONResponse({"error": "A crop needs numbers x, y and zoom."}, 400)
        if request.method == "DELETE":
            await asyncio.to_thread(avatar.reset)
        return JSONResponse(await asyncio.to_thread(avatar.crop))

    def owner_photos_json(note: str = "") -> dict[str, Any]:
        return {"photos": [{"name": path.name, "url": f"/api/owner/photos/{path.name}"} for path in config.owner_photos()],
                "max": SociaConfig.MAX_OWNER_PHOTOS, **({"note": note} if note else {})}

    async def owner_photos(request: Request) -> Response:
        """Photos of the owner's face (listed, or added), so she knows them in the photos they send."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        if request.method == "POST":
            form = await request.form(max_part_size=SociaConfig.MAX_UPLOAD_BYTES)
            uploads = [u for u in form.getlist("photos") if hasattr(u, "read")]
            if not uploads:
                return JSONResponse({"error": "Choose a photo."}, 400)
            if len(config.owner_photos()) + len(uploads) > SociaConfig.MAX_OWNER_PHOTOS:
                return JSONResponse({"error": f"Keep {SociaConfig.MAX_OWNER_PHOTOS} photos of you at most."}, 400)
            folder = config.owner_photos_dir
            folder.mkdir(parents=True, exist_ok=True)
            skipped = 0
            for upload in uploads:
                data = await asyncio.to_thread(normalized_photo, await upload.read())
                faces = conversation.faces
                if faces is not None:
                    found, _ = await asyncio.to_thread(faces.read, data)
                    if not found:
                        skipped += 1
                        continue
                (folder / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.jpg").write_bytes(data)
            if conversation.faces is not None and not conversation.saw:
                # Loaded only to check these photos: off the GPU again unless she is looking at a photo.
                await asyncio.to_thread(conversation.faces.unload)
            note = f"{skipped} of them had no face she could find, so they were not kept." if skipped else ""
            return JSONResponse(owner_photos_json(note))
        return JSONResponse(owner_photos_json())

    async def owner_photo(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        name = request.path_params["name"]
        path = config.owner_photos_dir / name
        if not REFERENCE_NAME.fullmatch(name) or not path.exists():
            return JSONResponse({"error": "no such photo"}, 404)
        if request.method == "DELETE":
            path.unlink()
            return JSONResponse({"deleted": True})
        return FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    async def owner_photo_to_picture(request: Request) -> Response:
        """One of the owner's photos becomes their picture; their old picture becomes a photo in its place."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        name = request.path_params["name"]
        chosen = config.owner_photos_dir / name
        if not REFERENCE_NAME.fullmatch(name) or not chosen.exists():
            return JSONResponse({"error": "no such photo"}, 404)
        picture = config.owner_picture_path
        data = chosen.read_bytes()
        if picture.exists():
            # A new name: a photo's address is cached for good, so the old picture must not reuse this one's.
            (config.owner_photos_dir / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.jpg").write_bytes(picture.read_bytes())
        chosen.unlink()
        picture.parent.mkdir(parents=True, exist_ok=True)
        picture.write_bytes(data)
        Avatar(picture).reset()
        return JSONResponse({"saved": True})

    async def memory(request: Request) -> Response:
        """What she remembers (GET), or the owner's edit of it (PUT {memory})."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        if request.method == "PUT":
            body = await request.json()
            row = await asyncio.to_thread(store.update_companion, row["id"], her_fields({"memory": body.get("memory")}, row))
        found = companion_json(row)
        return JSONResponse({"memory": found["memory"], "progress": found["memory_progress"]})

    async def memory_imports(request: Request) -> Response:
        """Chats exported from ChatGPT or Claude, added to her memory (POST), or forgotten (DELETE)."""
        row = await her(request)
        if isinstance(row, Response):
            return row
        if request.method == "DELETE":
            forgotten = await asyncio.to_thread(store.forget_sources, row["id"])
            return JSONResponse({"forgotten": forgotten})
        form = await request.form(max_files=1)
        upload = form.get("export")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "Choose your ChatGPT or Claude export."}, 400)
        if (upload.size or 0) > SociaConfig.MAX_EXPORT_BYTES:
            return JSONResponse({"error": "That export is too large."}, 400)
        try:
            source, found = await asyncio.to_thread(parse_export, await upload.read())
        except ExportError as error:
            return JSONResponse({"error": str(error)}, 400)
        finally:
            # An export can be hundreds of MB, spooled to disk: freed now, not when collected.
            await form.close()
        added = await asyncio.to_thread(store.add_memory_sources, row["id"], source, found)
        if reader:
            reader.start()
        row = await asyncio.to_thread(store.companion, row["id"])
        return JSONResponse({"source": source, "conversations": len(found), "added": added,
                             "progress": companion_json(row)["memory_progress"]})

    async def voice_sample(request: Request) -> Response:
        """A few words in one of the voices, for choosing hers."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        voice_id = request.path_params["voice"]
        if voice_id not in VOICE_IDS:
            return JSONResponse({"error": "no such voice"}, 404)
        if voice_id not in samples:
            try:
                samples[voice_id] = await asyncio.to_thread(voice.speak, SAMPLE, voice_id)
            except Exception as error:  # noqa: BLE001 - shown on the page
                return JSONResponse({"error": f"The voice is not available: {error}"}, 502)
        return Response(samples[voice_id], media_type="audio/wav", headers={"Cache-Control": "private, max-age=86400"})

    async def transcribe(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        audio = await request.body()
        if not audio or len(audio) > SociaConfig.MAX_UPLOAD_BYTES:
            return JSONResponse({"error": "Send a short voice clip."}, 400)
        try:
            text = await asyncio.to_thread(voice.transcribe, audio)
        except Exception as error:  # noqa: BLE001 - shown on the page
            return JSONResponse({"error": f"Could not hear that: {error}"}, 502)
        return JSONResponse({"text": text})

    async def speech(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        row = await asyncio.to_thread(store.message, int(request.path_params["message_id"]))
        if not row or row["role"] != "luna" or not row["content"].strip():
            return JSONResponse({"error": "nothing to say"}, 404)
        try:
            audio = await asyncio.to_thread(voice.speak, row["content"], row.get("voice"))
        except Exception as error:  # noqa: BLE001 - shown on the page
            return JSONResponse({"error": f"Her voice is not available: {error}"}, 502)
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "private, max-age=86400"})

    async def status(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        pictures = await images.available()
        voice_where = "GPU" if config.voice_device == "cuda" else "CPU"
        models = [
            {"role": "Chat", "name": config.chat_model, "where": "Her replies · Ollama, on the GPU"},
            {"role": "Photos", "name": config.vision_model, "where": "Sees your photos and answers about them · Ollama"},
            {"role": "Memory", "name": config.embed_model, "where": "Finds what she remembers about a message · Ollama"},
            {"role": "Pictures", "name": "Qwen-Image 2.1 Turbo",
             "where": "Her pictures · Sentia's image service" + ("" if pictures else " · not running"), "ok": pictures},
            {"role": "Voice", "name": "Kokoro 82M", "where": f"Reads her replies aloud · {voice_where}"},
            {"role": "Hearing", "name": f"Whisper {config.stt_model}", "where": f"Your voice messages to text · {voice_where}"},
            {"role": "Faces", "name": "InsightFace buffalo_l", "where": "Whose faces are in a photo · with the photo model"},
        ]
        return JSONResponse({"chat_model": config.chat_model, "images": pictures, "models": models,
                             "brand": SociaConfig.BRAND})

    async def models(request: Request) -> Response:
        """For Luna Sentia's model monitor: the voice models Socia runs itself, outside Ollama.

        The monitor sends LUNASOCIA_API_TOKEN; the owner's session works too.
        """
        scheme, _, credential = request.headers.get("authorization", "").partition(" ")
        trusted = (config.api_token and scheme.lower() == "bearer"
                   and hmac.compare_digest(credential.strip().encode(), config.api_token.encode()))
        if not trusted:
            user = await owner(request)
            if isinstance(user, Response):
                return user
        return JSONResponse(model_usage.report("socia"))

    async def apps_status(request: Request) -> Response:
        """Whether Socia is connected to the owner's Luna apps, and which of them answer."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        if apps is None:
            return JSONResponse({"connected": False, "apps": []})
        if request.method == "DELETE":
            await apps.disconnect()
        return JSONResponse(await apps.status())

    async def apps_connect(request: Request) -> Response:
        """Send the owner to Luna Sentia's sign-on to approve Socia using their Luna apps."""
        user = await owner(request)
        if isinstance(user, Response):
            return user
        try:
            return RedirectResponse(await apps.start(), 303)
        except Exception as error:  # noqa: BLE001 - shown on the page
            return message_page("Could not connect", f"Luna Sentia's sign-on did not answer: {error}", 502)

    async def apps_callback(request: Request) -> Response:
        user = await owner(request)
        if isinstance(user, Response):
            return user
        params = request.query_params
        if params.get("error"):
            return RedirectResponse("/?apps=declined", 303)
        try:
            await apps.finish(params.get("code", ""), params.get("state", ""))
        except Exception as error:  # noqa: BLE001 - shown on the page
            return message_page("Could not connect", str(error), 400)
        return RedirectResponse("/?apps=connected", 303)

    async def logout(request: Request) -> Response:
        return RedirectResponse(f"{config.auth_public_url}/logout?next={quote(config.public_url + '/', safe='')}", 303)

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok", "version": SociaConfig.VERSION})

    @asynccontextmanager
    async def lifespan(app: Starlette):
        # Imported chats left unread when Socia last stopped are read on.
        if reader:
            reader.start()
        # Chats started before chats were named get a name, between her replies.
        naming = asyncio.create_task(conversation.name_old_chats())
        yield
        naming.cancel()

    her_path = "/api/companions/{companion_id:int}"
    return Starlette(lifespan=lifespan, routes=[
        Route("/", index),
        Route("/api/options", options),
        Route("/api/companions", companions, methods=["GET", "POST"]),
        Route(her_path, companion, methods=["GET", "PATCH", "DELETE"]),
        Route(f"{her_path}/chats", chats),
        Route(f"{her_path}/profile", profile, methods=["GET", "POST"]),
        Route(f"{her_path}/avatar", avatar),
        Route(f"{her_path}/avatar/crop", avatar_crop, methods=["GET", "PUT", "DELETE"]),
        Route(f"{her_path}/references", references, methods=["GET", "POST"]),
        Route(f"{her_path}/references/{{name}}", reference, methods=["GET", "DELETE"]),
        Route(f"{her_path}/references/{{name}}/profile", reference_to_profile, methods=["POST"]),
        Route(f"{her_path}/memory", memory, methods=["GET", "PUT"]),
        Route(f"{her_path}/memory/imports", memory_imports, methods=["POST", "DELETE"]),
        Route("/api/owner", me, methods=["GET", "PUT"]),
        Route("/api/owner/picture", my_picture, methods=["GET", "POST", "DELETE"]),
        Route("/api/owner/avatar", my_avatar),
        Route("/api/owner/avatar/crop", my_avatar_crop, methods=["GET", "PUT", "DELETE"]),
        Route("/api/owner/photos", owner_photos, methods=["GET", "POST"]),
        Route("/api/owner/photos/{name}", owner_photo, methods=["GET", "DELETE"]),
        Route("/api/owner/photos/{name}/profile", owner_photo_to_picture, methods=["POST"]),
        Route("/api/voices/{voice}/sample", voice_sample),
        Route("/api/chats/{chat_id:int}", chat, methods=["GET", "PATCH", "DELETE"]),
        Route("/api/chats/{chat_id:int}/messages", messages),
        Route("/api/messages/{message_id:int}", message, methods=["PUT", "DELETE"]),
        Route("/api/messages/{message_id:int}/reaction", react, methods=["PUT"]),
        Route("/api/messages/{message_id:int}/remembered/{index:int}", forget, methods=["DELETE"]),
        Route("/api/send", send, methods=["POST"]),
        Route("/api/images/{image_id:int}", image),
        Route("/api/images/{image_id:int}/visia-hidden", keep_hidden, methods=["POST"]),
        Route("/api/documents/{document_id:int}", document),
        Route("/api/documents/{document_id:int}/lexia-hidden", keep_document, methods=["POST"]),
        Route("/api/transcribe", transcribe, methods=["POST"]),
        Route("/api/speech/{message_id:int}", speech),
        Route("/api/status", status),
        Route("/api/models", models),
        Route("/api/apps", apps_status, methods=["GET", "DELETE"]),
        Route("/apps/connect", apps_connect),
        Route("/apps/callback", apps_callback),
        Route("/logout", logout),
        Route("/health", health),
        Mount("/static", Assets(directory=STATIC), name="static"),
    ])
