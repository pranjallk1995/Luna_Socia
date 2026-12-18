"""Helpers for notebook 02: Luna Sentia's image model, run here one step at a time with imagegen's own code.

Only in the "Luna pictures (diffusers)" kernel, which has imagegen's libraries; imagegen's code and weights are
mounted read-only at IMAGEGEN_CODE and IMAGEGEN_DATA (.devcontainer/devcontainer.json).
"""

from __future__ import annotations

import asyncio
import gc
import io
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import numpy as np
from PIL import Image

from app.config import SociaConfig

QUIET_SECONDS = 10


def imagegen_code() -> tuple[ModuleType, ModuleType]:
    """imagegen's app.passes and app.weights, imported from its source without taking the name `app` from Socia.

    Both packages are called `app`: Socia's modules are set aside while imagegen's import, then put back.
    imagegen's modules keep working after, since each holds its own references.
    """
    code = os.getenv("IMAGEGEN_CODE", "/sentia-imagegen")
    os.environ.setdefault("IMAGEGEN_DATA", "/imagegen")
    if not Path(code, "app", "passes.py").exists():
        raise FileNotFoundError(f"imagegen's code is not at {code}: rebuild the notebooks' container")
    socia = {name: sys.modules.pop(name) for name in list(sys.modules) if name == "app" or name.startswith("app.")}
    sys.path.insert(0, code)
    try:
        import app.passes as passes
        import app.weights as weights
    finally:
        sys.path.remove(code)
        for name in [n for n in sys.modules if n == "app" or n.startswith("app.")]:
            sys.modules[f"imagegen_{name}"] = sys.modules.pop(name)
        sys.modules.update(socia)
    return passes, weights


class GpuHold:
    """The GPU for this notebook, the way Sentia's image service takes it for a picture.

    Waits until the image service is idle, unloads every Ollama model (through Sentia's model monitor), then asks
    the monitor something every QUIET_SECONDS so it counts as busy and does not load Socia's models back meanwhile.
    Socia's voice keeps its share: only her own picture call frees it. ``release()`` gives the GPU back; the
    monitor reloads her models about 30 seconds later.
    """

    def __init__(self, config: SociaConfig) -> None:
        self.config = config
        self.task: asyncio.Task | None = None

    async def start(self) -> "GpuHold":
        async with httpx.AsyncClient(timeout=10) as client:
            while (await client.get(f"{self.config.imagegen_url}/status")).json().get("busy"):
                print("The image service is making a picture; waiting…")
                await asyncio.sleep(5)
        async with httpx.AsyncClient(base_url=self.config.ollama_url, timeout=120) as client:
            for model in (await client.get("/api/ps")).json().get("models") or []:
                reply = await client.post("/api/generate", json={"model": model["name"], "keep_alive": 0})
                if reply.status_code == 400:  # an embedding model takes no generate
                    await client.post("/api/embed", json={"model": model["name"], "input": [], "keep_alive": 0})
                print("Unloaded", model["name"])
        self.task = asyncio.create_task(self.keep_quiet())
        return self

    async def keep_quiet(self) -> None:
        async with httpx.AsyncClient(base_url=self.config.ollama_url, timeout=10) as client:
            while True:
                try:
                    await client.get("/api/tags")
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(QUIET_SECONDS)

    def release(self) -> None:
        if self.task:
            self.task.cancel()
            self.task = None
        free()
        print("The GPU is given back: Sentia's monitor loads Socia's models again in about 30 s.")


def free(*objects: Any) -> None:
    """Drop models off the GPU: delete what is passed, collect, and empty PyTorch's cache."""
    import torch

    for item in objects:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gib(value: float) -> float:
    return round(value / 2**30, 2)


class Timer:
    """Times a block, waiting for the GPU to finish its queued work first and last."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextmanager
    def __call__(self, what: str):
        import torch

        torch.cuda.synchronize()
        start = time.monotonic()
        yield
        torch.cuda.synchronize()
        self.seconds[what] = round(time.monotonic() - start, 2)
        print(f"{what}: {self.seconds[what]} s, the GPU holds {gib(torch.cuda.memory_reserved())} GB "
              f"(peak {gib(torch.cuda.max_memory_reserved())} GB)")


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


# The VAE: pictures to latents and back.

def vae_in(processor, image: Image.Image, width: int, height: int, device: str = "cuda"):
    """A picture as the VAE takes it: RGBA in [-1, 1], with a time axis of one frame (1, 4, 1, H, W)."""
    import torch

    tensor = processor.preprocess(image.convert("RGBA"), width=width, height=height).unsqueeze(2)
    return tensor.to(device, torch.bfloat16)


def normalised(vae, latents, back: bool = False):
    """The VAE's latents scaled to mean 0 and spread 1 per channel, as the transformer sees them (or back)."""
    import torch

    shape = (1, vae.config.z_dim, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean).view(shape).to(latents.device, latents.dtype)
    std = torch.tensor(vae.config.latents_std).view(shape).to(latents.device, latents.dtype)
    return latents * std + mean if back else (latents - mean) / std


def decoded(vae, processor, latents) -> Image.Image:
    """Normalised latents (1, 64, 1, h, w) back to a picture."""
    import torch

    with torch.no_grad():
        image = vae.decode(normalised(vae, latents.to(vae.dtype), back=True), return_dict=False)[0][:, :, 0]
    return processor.postprocess(image, output_type="pil")[0]


def latent_colours(latents, side: int = 16) -> Image.Image:
    """64 channels shown as 3: their three main directions (PCA) as red, green and blue, one square per token."""
    grid = latents[0, :, 0].float().cpu().numpy()  # (64, h, w)
    channels, h, w = grid.shape
    flat = grid.reshape(channels, -1).T
    flat = flat - flat.mean(0)
    _, _, directions = np.linalg.svd(flat, full_matrices=False)
    rgb = flat @ directions[:3].T
    rgb = (rgb - rgb.min(0)) / (rgb.max(0) - rgb.min(0) + 1e-6)
    image = Image.fromarray((rgb.reshape(h, w, 3) * 255).astype(np.uint8))
    return image.resize((w * side // 4, h * side // 4), Image.NEAREST)


def channel_strip(latents, count: int = 8, side: int = 3) -> Image.Image:
    """The first ``count`` of the 64 channels side by side, each in grey."""
    grid = latents[0, :count, 0].float().cpu().numpy()
    tiles = []
    for channel in grid:
        channel = (channel - channel.min()) / (channel.max() - channel.min() + 1e-6)
        tiles.append(np.pad(channel, 1, constant_values=1))
    image = Image.fromarray((np.concatenate(tiles, axis=1) * 255).astype(np.uint8))
    return image.resize((image.width * side, image.height * side), Image.NEAREST)


def psnr(a: Image.Image, b: Image.Image) -> float:
    """How close two pictures are, in dB: above 30 is hard to tell apart."""
    x = np.asarray(a.convert("RGB").resize(b.size), dtype=np.float64)
    y = np.asarray(b.convert("RGB"), dtype=np.float64)
    mse = ((x - y) ** 2).mean()
    return round(10 * math.log10(255**2 / mse), 1) if mse else float("inf")


# The diffusion model: the denoising steps.

def packed_noise(height: int, width: int, seed: int, channels: int = 64):
    """The starting noise as the pipeline makes it for a seed, packed: one row of 64 numbers per 16x16 pixels."""
    import torch

    h, w = height // 16, width // 16
    noise = torch.randn((1, 1, channels, h, w), generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.bfloat16)
    return noise.view(1, channels, h * w).transpose(1, 2)


def unpacked(latents, height: int, width: int):
    """Packed latents (1, h*w, 64) back to the VAE's shape (1, 64, 1, h, w)."""
    h, w = height // 16, width // 16
    return latents.transpose(1, 2).reshape(1, latents.shape[2], 1, h, w)


def clean_guesses(states: list, sigmas: list[float]) -> list:
    """At each step, the picture the model is heading for: x0 = x_t - sigma_t * v_t.

    The scheduler steps x_next = x_t + (sigma_next - sigma_t) * v_t, so the model's velocity v_t is found from two
    states in a row. ``states`` holds the noise and the latents after every step; ``sigmas`` the noise levels.
    """
    guesses = []
    for i in range(len(states) - 1):
        velocity = (states[i + 1].float() - states[i].float()) / (sigmas[i + 1] - sigmas[i])
        guesses.append((states[i].float() - sigmas[i] * velocity).to(states[i].dtype))
    return guesses
