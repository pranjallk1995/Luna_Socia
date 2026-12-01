"""Documents (PDFs) the owner sends in a chat: what they are, and Luna Lexia, where she keeps them for the owner.

She does not see a document's pages: she reads its text layer, as much as fits beside the chat
(``EXCERPT_CHARS``). A scan has no text layer; she is told it is a scanned document. Saved in Lexia,
a document goes among the owner's hidden documents unless they asked for their library, through a
route that only takes documents in, so Socia can never read Lexia back.
"""

from __future__ import annotations

import base64
import re
from typing import Any

import httpx

from app.config import SociaConfig

# How much of a document's text she reads with the chat, and how much is kept for later replies.
EXCERPT_CHARS = 1500
KEPT_CHARS = 6000
LEXIA_SECONDS = 600.0  # Lexia reads the whole document (Docling, then its model) before it answers.


class LexiaError(RuntimeError):
    """Lexia did not take the document; the message says why, for the page and for her."""


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def read_pdf(data: bytes) -> tuple[int, str]:
    """A PDF's page count and its text layer, spacing evened out; ("", 0 pages) when it cannot be opened."""
    import pypdfium2 as pdfium

    try:
        document = pdfium.PdfDocument(data)
    except Exception:  # noqa: BLE001 - a broken or locked PDF is sent all the same
        return 0, ""
    try:
        pages = len(document)
        text = " ".join(page.get_textpage().get_text_range() for page in document)
    except Exception:  # noqa: BLE001
        return len(document), ""
    finally:
        document.close()
    return pages, re.sub(r"\s+", " ", text).strip()[:KEPT_CHARS]


def document_note(title: str, pages: int | None, text: str) -> str:
    """What she reads for a document in the chat: its name, its length, and the start of its text."""
    size = ""
    if pages:
        size = f", {pages} page{'s' if pages != 1 else ''}"
    if not text:
        return f"[Document: {title}{size}; scanned, with no text to read]"
    excerpt = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS - 1].rstrip() + "…"
    return f"[Document: {title}{size}. It reads: {excerpt}]"


def clean_title(name: str) -> str:
    """A sent file's name, without folders or odd characters, ending in .pdf."""
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", (name or "").replace("\\", "/").rsplit("/", 1)[-1]).strip() or "document.pdf"
    return name if name.casefold().endswith(".pdf") else f"{name}.pdf"


class Lexia:
    """Luna Lexia's route for documents from Socia: in among the hidden documents unless told otherwise."""

    def __init__(self, config: SociaConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url = f"{config.lexia_url}/api/companion/documents"
        self.token = config.lexia_token
        self.transport = transport

    async def keep(self, data: bytes, name: str, hidden: bool = True) -> dict[str, Any]:
        """Store a document in Lexia; its answer: status ("created" or "duplicate"), name, title and type."""
        if not self.token:
            raise LexiaError("Saving to Luna Lexia is off: set LUNALEXIA_COMPANION_TOKEN in Luna_Socia/.env to the "
                             "value in Luna_Lexia/.env.")
        body = {"name": name, "content_base64": base64.b64encode(data).decode("ascii"), "hidden": hidden}
        headers = {"Authorization": f"Bearer {self.token}", "X-Luna-User": SociaConfig.OWNER_ID}
        try:
            async with httpx.AsyncClient(transport=self.transport, timeout=LEXIA_SECONDS) as client:
                reply = await client.post(self.url, json=body, headers=headers)
        except httpx.HTTPError as error:
            raise LexiaError(f"Luna Lexia could not be reached: {error or type(error).__name__}") from error
        if reply.status_code not in (200, 201):
            try:
                detail = reply.json().get("error") or reply.text
            except ValueError:
                detail = reply.text
            raise LexiaError(f"Luna Lexia did not keep it: {detail or f'HTTP {reply.status_code}'}")
        return reply.json()
