"""Luna Visia's Hidden Vault, for the owner's chat pictures.

A picture saved there goes straight in as hidden: it never shows in the gallery, its searches,
or any app's tools, and only opens with the owner's hidden-items PIN. Visia's route for this is
write-only, so Socia can put a picture in and can never read the vault back. Only when the owner
asks for their gallery does a picture go in visible, through the route the other apps use.
"""

from __future__ import annotations

import base64
import re
from typing import Any

import httpx

from app.config import SociaConfig

TAGS = ["luna socia"]
SECONDS = 120.0  # Visia captions the picture with its vision model before answering.


def picture_name(image: dict[str, Any], companion_name: str | None = None) -> str:
    """A picture's name in Visia: "luna-2026-11-29-0558" for hers, "photo-..." for the owner's photos."""
    sender = (companion_name or image.get("companion_name") or "picture") if image.get("kind") == "generated" else "photo"
    sender = re.sub(r"[^a-z0-9]+", "-", sender.casefold()).strip("-") or "picture"
    created = image.get("created_at")
    stamp = created.astimezone().strftime("%Y-%m-%d-%H%M") if created else str(image.get("id", ""))
    return f"{sender}-{stamp}"


def picture_tags(image: dict[str, Any], companion_name: str | None = None) -> list[str]:
    """Her name on her pictures, "photo" on the owner's, beside "luna socia"."""
    name = companion_name or image.get("companion_name")
    return [name.casefold()] if image.get("kind") == "generated" and name else ["photo"]


class VisiaError(RuntimeError):
    """Visia did not take the picture; the message says why, for the page."""


class HiddenVault:
    def __init__(self, config: SociaConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url = f"{config.visia_url}/api/companion/hidden-images"
        self.gallery_url = f"{config.visia_url}/api/companion/images"
        self.token = config.visia_token
        self.transport = transport

    @property
    def ready(self) -> bool:
        return bool(self.token)

    async def keep(self, data: bytes, name: str, tags: list[str], hidden: bool = True) -> dict[str, Any]:
        """Store a picture among the owner's hidden images, or (``hidden`` False) in their gallery; Visia's answer:
        status, name, caption and tags."""
        if not self.token:
            raise VisiaError("Saving to Luna Visia is off: set LUNAVISIA_COMPANION_TOKEN in Luna_Socia/.env to "
                             "the value in Luna_Visia/.env.")
        body = {"name": name, "content_base64": base64.b64encode(data).decode("ascii"), "tags": [*TAGS, *tags]}
        headers = {"Authorization": f"Bearer {self.token}", "X-Luna-User": SociaConfig.OWNER_ID}
        try:
            async with httpx.AsyncClient(transport=self.transport, timeout=SECONDS) as client:
                reply = await client.post(self.url if hidden else self.gallery_url, json=body, headers=headers)
        except httpx.HTTPError as error:
            raise VisiaError(f"Luna Visia could not be reached: {error}") from error
        if reply.status_code not in (200, 201):
            try:
                detail = reply.json().get("error") or reply.text
            except ValueError:
                detail = reply.text
            raise VisiaError(f"Luna Visia did not keep it: {detail or f'HTTP {reply.status_code}'}")
        return reply.json()
