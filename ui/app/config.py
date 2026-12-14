"""Settings for Luna Socia, read from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True)
class SociaConfig:
    VERSION: ClassVar[str] = os.getenv("LUNA_VERSION", "").strip()
    BRAND: ClassVar[str] = f"Luna Socia · v{VERSION}" if VERSION else "Luna Socia"
    PORT: ClassVar[int] = 8501
    # Header the auth service reads a luna_sso token from, and the owner's fixed account id.
    SESSION_HEADER: ClassVar[str] = "X-Luna-Session"
    OWNER_ID: ClassVar[str] = "owner"
    COOKIE_NAME: ClassVar[str] = "luna_sso"
    SESSION_RECHECK_SECONDS: ClassVar[float] = 60.0
    # Messages of the conversation Luna sees on each reply. 20, not 40: an 8B model copies the chat it sees, and
    # twenty of her own long replies taught her to write longer, with the same lines at the end (notebook 04).
    HISTORY_MESSAGES: ClassVar[int] = 20
    # Messages the page loads at a time, and the longest chat title, taken from its first message.
    MESSAGES_PAGE: ClassVar[int] = 50
    CHAT_TITLE_CHARS: ClassVar[int] = 60
    # Largest photo or voice clip accepted from the page.
    MAX_UPLOAD_BYTES: ClassVar[int] = 25 * 1024 * 1024
    # More pictures of Luna besides her profile picture: they keep her face the same at other angles. Each
    # picture of her takes PICTURE_REFERENCES of these and her profile picture, drawn at random, the ones used most
    # lately least likely (app/poses.py), so her face and poses vary; each one more makes a picture slower.
    # One at a time: the image model draws each reference's person, so three pictures of her came out as her
    # two or three times, and every reference adds to the GPU memory a picture needs.
    MAX_REFERENCES: ClassVar[int] = 6
    PICTURE_REFERENCES: ClassVar[int] = 1
    # The owner's reactions on a picture of her that count as liking it, and how much each like raises the
    # chance of the pictures it used being drawn again (times ln(1 + likes)).
    LIKED_REACTIONS: ClassVar[tuple[str, ...]] = ("❤️", "😘", "🔥", "👍")
    LIKE_WEIGHT: ClassVar[float] = 0.5
    # When the vision model answers about photos: the messages it reads, the photos and pictures it
    # sees (newest first), and their longer side; it reads about one token per 32 x 32 pixels.
    PHOTO_HISTORY_MESSAGES: ClassVar[int] = 16
    # Face prints at least this similar are the same person: her pictures scored 0.60-0.88 against her
    # others, women drawn to look like her 0.30-0.52 (model_evaluations/self_recognition.py).
    FACE_MATCH: ClassVar[float] = 0.55
    # A picture face recognition finds someone in twice (Sophia drew the owner twice from his split-screen selfie,
    # 7 December) is drawn again, with another seed and told more firmly, up to this many times in all; about a
    # minute each. If none comes out right, the one with the fewest extra faces is kept.
    PICTURE_ATTEMPTS: ClassVar[int] = 3
    # Faces named for one picture, largest first; and photos of the owner's face kept.
    FACES_NAMED: ClassVar[int] = 4
    MAX_OWNER_PHOTOS: ClassVar[int] = 5
    PHOTOS_SEEN: ClassVar[int] = 3
    # An earlier picture is shown again, for context only, while it still counts this much (app/chat.py recency):
    # 0.5 is up to 3 messages ago.
    PICTURE_RECENCY: ClassVar[float] = 0.5
    PHOTO_SEEN_SIDE: ClassVar[int] = 1024
    # The longest one picture may take, waiting for the image service included (about 2 minutes each).
    IMAGE_TIMEOUT_SECONDS: ClassVar[float] = 600.0
    # The longest name a girlfriend can have, and what the owner writes about her.
    NAME_CHARS: ClassVar[int] = 40
    ABOUT_CHARS: ClassVar[int] = 2000
    # Chats exported from ChatGPT or Claude (a .zip or its conversations.json), and the
    # largest conversations.json read from one.
    MAX_EXPORT_BYTES: ClassVar[int] = 512 * 1024 * 1024
    MAX_EXPORT_JSON_BYTES: ClassVar[int] = 400 * 1024 * 1024
    # What she remembers about the owner goes into every reply, so it stays short:
    # about 1,200 tokens of the 8k context.
    MEMORY_CHARS: ClassVar[int] = 4800
    # What she reads of it for one reply (app/recall.py, from notebooks/04_memory_recall): every core line (name,
    # family, pets, home, work, dates), and the details your message is about: up to RECALL_LINES whose embedding is
    # at least RECALL_THRESHOLD close to it. All of it within MEMORY_TOKENS.
    MEMORY_TOKENS: ClassVar[int] = 500
    RECALL_THRESHOLD: ClassVar[float] = 0.5
    RECALL_LINES: ClassVar[int] = 6
    # Past this many details, the weakest fades: a detail grows stronger each time she reads it, and weaker with
    # time since (ACT-R's base-level activation). Core lines never fade.
    MEMORY_DETAILS: ClassVar[int] = 60
    # Her private notes for one chat: a line is at most NOTE_CHARS, and the oldest lines go past NOTES_CHARS.
    NOTE_CHARS: ClassVar[int] = 300
    NOTES_CHARS: ClassVar[int] = 1500
    # The owner's own words from one imported chat that the model reads for facts.
    MEMORY_READ_CHARS: ClassVar[int] = 6000

    database_url: str
    auth_internal_url: str
    auth_public_url: str
    public_url: str
    ollama_url: str = "http://luna-sentia-ollama:11434"
    # Luna Sentia's image service (Qwen-Image 2.1 Turbo with diffusers).
    imagegen_url: str = "http://luna-sentia-imagegen:8000"
    chat_model: str = "huihui_ai/qwen3-abliterated:8b"
    vision_model: str = "huihui_ai/qwen3-vl-abliterated:8b-instruct"
    # 8k holds the last 20 messages and leaves room on the GPU; it must equal
    # SENTIA_RESIDENT_CONTEXT, or Ollama reloads the model for every reply.
    context_tokens: int = 8192
    # The vision model's context. It sees the photos and answers as her, with her prompt and the
    # last PHOTO_HISTORY_MESSAGES messages. 16k, the context every Luna app asks this shared model
    # for, so Ollama does not reload it between a photo and another app's call (8k would hold it all).
    vision_context_tokens: int = 16384
    temperature: float = 0.8
    # Qwen-Image 2.1's pixel budget: about resolution x resolution, keeping the aspect ratio.
    image_resolution: int = 1024
    stt_model: str = "large-v3-turbo"
    # The languages voice messages are in: Whisper picks the likeliest of these instead of any of its
    # 99, which on a short or noisy clip can be a language nobody spoke.
    stt_languages: tuple[str, ...] = ("en", "hi")
    tts_voice: str = "af_heart"
    # Where her voice runs: "cuda" (the GPU, loaded at start and kept) or "cpu".
    voice_device: str = "cuda"
    # Read her chats, once quiet, for lasting facts (LUNASOCIA_READ_CHATS=1). Off until it is reliable on real
    # chats: on 17 November it filled her memory with what photos showed and gave her the owner's cats.
    read_chats: bool = False
    # After each text turn, a small classifier decides whether your message or her reply holds a lasting fact, and
    # her chat model writes it into her memory or bio (app/remembering.py). LUNASOCIA_REMEMBER_AUTO=0 leaves it to
    # her remember tool alone. Its embedding model is Ollama's, the one Lexia's search uses (1 GB of the GPU, kept
    # loaded by Sentia); it also finds the lines of her memory a message is about.
    remember_auto: bool = True
    embed_model: str = "qwen3-embedding:0.6b"
    data_dir: Path = Path("/data")
    # Shared with Luna Sentia (LUNASOCIA_API_TOKEN in both .env files), whose model monitor
    # asks GET /api/models about the voice models; blank lets only the owner's session ask.
    api_token: str = ""
    # Luna Visia, where the owner can keep a chat picture among their hidden images; the token is
    # LUNAVISIA_COMPANION_TOKEN, the same value as in Luna_Visia/.env. Blank: the button says so.
    visia_url: str = "http://luna-visia-mcp:8000"
    visia_token: str = ""
    # Luna Lexia, where she keeps the documents the owner sends, among their hidden documents by default; the token
    # is LUNALEXIA_COMPANION_TOKEN, the same value as in Luna_Lexia/.env. Blank: saving says so.
    lexia_url: str = "http://luna-lexia-mcp:8000"
    lexia_token: str = ""

    @classmethod
    def from_env(cls) -> SociaConfig:
        def required(name: str) -> str:
            value = os.getenv(name, "").strip()
            if not value:
                raise RuntimeError(f"{name} is required.")
            return value

        def setting(name: str, default: str) -> str:
            return os.getenv(name, "").strip() or default

        return cls(
            database_url=required("DATABASE_URL"),
            auth_internal_url=setting("LUNA_SSO_INTERNAL_URL", "http://luna-sentia-auth:8000").rstrip("/"),
            auth_public_url=required("LUNA_SSO_URL").rstrip("/"),
            public_url=required("UI_PUBLIC_URL").rstrip("/"),
            ollama_url=setting("LUNASOCIA_OLLAMA_URL", cls.ollama_url).rstrip("/"),
            imagegen_url=setting("LUNASOCIA_IMAGEGEN_URL", cls.imagegen_url).rstrip("/"),
            chat_model=setting("LUNASOCIA_CHAT_MODEL", cls.chat_model),
            vision_model=setting("LUNASOCIA_VISION_MODEL", cls.vision_model),
            context_tokens=int(setting("LUNASOCIA_CONTEXT_TOKENS", str(cls.context_tokens))),
            vision_context_tokens=int(setting("LUNASOCIA_VISION_CONTEXT_TOKENS", str(cls.vision_context_tokens))),
            temperature=float(setting("LUNASOCIA_TEMPERATURE", str(cls.temperature))),
            image_resolution=int(setting("LUNASOCIA_IMAGE_RESOLUTION", str(cls.image_resolution))),
            stt_model=setting("LUNASOCIA_STT_MODEL", cls.stt_model),
            stt_languages=tuple(code.strip().lower() for code in setting("LUNASOCIA_STT_LANGUAGES", "en,hi").split(",")
                                if code.strip()),
            tts_voice=setting("LUNASOCIA_TTS_VOICE", cls.tts_voice),
            voice_device=setting("LUNASOCIA_VOICE_DEVICE", cls.voice_device).lower(),
            read_chats=setting("LUNASOCIA_READ_CHATS", "") == "1",
            remember_auto=setting("LUNASOCIA_REMEMBER_AUTO", "1") != "0",
            embed_model=setting("LUNASOCIA_EMBED_MODEL", cls.embed_model),
            data_dir=Path(setting("LUNASOCIA_DATA_DIR", "/data")),
            api_token=os.getenv("LUNASOCIA_API_TOKEN", "").strip(),
            visia_url=setting("LUNAVISIA_API_URL", cls.visia_url).rstrip("/"),
            visia_token=os.getenv("LUNAVISIA_COMPANION_TOKEN", "").strip(),
            lexia_url=setting("LUNALEXIA_API_URL", cls.lexia_url).rstrip("/"),
            lexia_token=os.getenv("LUNALEXIA_COMPANION_TOKEN", "").strip(),
        )

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    def companion_dir(self, companion_id: int) -> Path:
        """One girlfriend's own files: her profile picture, avatar crop and other pictures."""
        return self.data_dir / "companions" / str(companion_id)

    def profile_path(self, companion_id: int) -> Path:
        """Her profile picture: one of the pictures of her face that her pictures are drawn from."""
        return self.companion_dir(companion_id) / "profile.png"

    @property
    def owner_photos_dir(self) -> Path:
        """Photos of the owner's face, so she knows them in the photos they send."""
        return self.data_dir / "owner" / "photos"

    def owner_photos(self) -> list[Path]:
        folder = self.owner_photos_dir
        return sorted(folder.glob("*.jpg"))[:self.MAX_OWNER_PHOTOS] if folder.is_dir() else []

    @property
    def owner_picture_path(self) -> Path:
        """The owner's own profile picture, shown at the top right."""
        return self.data_dir / "owner" / "profile.png"

    def owner_faces(self) -> list[Path]:
        """Every picture of the owner face recognition knows them by: their profile picture and photos."""
        picture = self.owner_picture_path
        return [*([picture] if picture.exists() else []), *self.owner_photos()]

    def references_dir(self, companion_id: int) -> Path:
        """More pictures of her, so her face stays the same at other angles and expressions."""
        return self.companion_dir(companion_id) / "references"

    def references(self, companion_id: int) -> list[Path]:
        """Her other pictures, in the order they were added."""
        folder = self.references_dir(companion_id)
        return sorted(folder.glob("*.jpg"))[:self.MAX_REFERENCES] if folder.is_dir() else []

    @property
    def legacy_dir(self) -> Path:
        """Where Luna's files were before there could be more than one girlfriend."""
        return self.data_dir / "luna"

    @property
    def models_dir(self) -> Path:
        """Voice models, downloaded on first use."""
        return self.data_dir / "models"
