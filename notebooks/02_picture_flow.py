# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Luna pictures (diffusers)
#     name: luna-pictures
# ---

# %% [markdown]
# # 02 · How she takes a picture, and how the image model draws it
#
# From her `create_image` call to the picture you get: first Socia's side, with her real code, then
# **inside Sentia's image service**, step by step. Here the image model runs in this notebook with
# imagegen's own code (`app/passes.py`), libraries and weights. You can watch the text encoder read, the VAE
# turn pictures into latents and back, and the diffusion model's 8 steps go from noise to the picture.
# Part 3 measures what makes it slow and tries ways to make it faster without drawing anyone twice.
#
# **Kernel:** "Luna pictures (diffusers)". Nothing is written to her database; pictures and tables go to
# `results/02_picture_flow/` (never in git).
#
# | Step | Code | What happens |
# |---|---|---|
# | 1 | her reply | she calls `create_image(description, include_luna, use_their_photo)` (or the promise check does) |
# | 2 | `Conversation.picture`, `poses.chosen` | which pictures go with it: one of hers (`PICTURE_REFERENCES`, 1 since Socia 3.2.5) drawn at random by weight, one of yours for a picture of the two of you, or your last photo |
# | 3 | `image_prompt` | the instruction, naming the pictures `<image1>`, `<image2>`… |
# | 4 | `Conversation.drawn`, `Faces.once_each` | a reference with someone in it twice is cut to one of them |
# | 5 | `ImageService.generate` → `POST /pictures` | the request; Sentia's service empties Ollama off the GPU |
# | 6–7 | imagegen's **read** pass | the text encoder (Qwen3-VL 8B, 4-bit) reads the instruction and the pictures |
# | 8 | the **VAE** | each reference becomes latents: 64 numbers for every 16×16 pixels |
# | 9 | imagegen's **draw** pass | the diffusion model (int8) turns noise into the picture's latents in 8 steps, next to the references' latents; the VAE turns them into pixels |
# | 11 | `Conversation.drawn` | face recognition counts extra faces; a picture with one is drawn again, up to `PICTURE_ATTEMPTS` times |
#
# The GPU: steps 6–12 take it the way the image service does (Ollama emptied, Socia's models kept off until
# the last cell). **Run the last cell when you are done**, even after an error, or her models stay unloaded.

# %%
import dataclasses
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from app import poses
from app.chat import OWNER_REFERENCE
from app.config import SociaConfig
from app.faces import Faces, repeated
from app.persona import image_prompt
from app.store import SociaStore
from lab import gpu, her_pictures, models_on_gpu, table, thumb, thumbs
from picture_lab import (GpuHold, Timer, channel_strip, clean_guesses, decoded, free, gib, imagegen_code,
                         latent_colours, normalised, packed_noise, png, psnr, unpacked, vae_in)

passes, weights = imagegen_code()
import diffusers
from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.qwenimage21 import pipeline_qwenimage21 as pipeline_module
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

config = SociaConfig.from_env()
store = SociaStore(config.database_url)
# Face recognition on the CPU here: this kernel's PyTorch brings a newer cuDNN than Socia's onnxruntime takes on
# the GPU, and the GPU is the image model's while this notebook runs.
faces = Faces(dataclasses.replace(config, voice_device="cpu"))
timer = Timer()
OUT = Path("results/02_picture_flow") / time.strftime("%Y-%m-%d_%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)
SHARE = passes.REFERENCE_PICTURES
print("torch", torch.__version__, "| diffusers", diffusers.__version__, "| CUDA:", torch.cuda.is_available())
print("imagegen's weights ready:", weights.ready(), "at", weights.ROOT)
print("picture size:", config.image_resolution, "px | her references per picture:", SociaConfig.PICTURE_REFERENCES,
      "| attempts:", SociaConfig.PICTURE_ATTEMPTS, "| the references share", SHARE, "pictures' worth of pixels")
print("the card:", gpu())
await models_on_gpu(config)


# %% [markdown]
# ## Part 1 · Socia's side
#
# ### Step 1 · Pick one of her pictures
#
# Her latest pictures, with the description she gave her camera. Leave `IMAGE_ID = None` for the newest, or
# change `DESCRIPTION` to try your own.

# %%
IMAGE_ID = None
pictures = her_pictures(store)
table(pictures, ["id", "chat_id", "prompt"], 110)
picture = next(p for p in pictures if IMAGE_ID in (None, p["id"]))
thumb(config.images_dir / picture["file"], 420, label=f"picture {picture['id']}")
DESCRIPTION = picture["prompt"]
with store.connect() as db:
    companion = db.execute("SELECT co.* FROM chats c JOIN companions co ON co.id = c.companion_id WHERE c.id = %s",
                           (picture["chat_id"],)).fetchone()
    noted = [row["reference"] for row in db.execute(
        "SELECT reference FROM picture_references WHERE image_id = %s ORDER BY used_at", (picture["id"],)).fetchall()]
print(f"{companion['name']}: {DESCRIPTION}")
print("references Socia noted for it:", noted or "none")

# %% [markdown]
# ### Step 2 · Which pictures go with it
#
# Today's `Conversation.picture`: when she is in it, `PICTURE_REFERENCES` of her pictures (one since Socia 3.2.5:
# three drew her two or three times), drawn from her profile picture and her other pictures at random by weight, the ones used lately less likely and the liked ones more
# (`app/poses.py`); for a picture of the two of you, one of yours, drawn the same way; when she steps into your
# photo, that photo first.
#
# `REPLAY = True` takes the pictures Socia noted for this picture; `False` draws new ones the way she
# does now. `WITH_YOU = None` follows what was noted.

# %%
REPLAY = True
INCLUDE_LUNA = True
WITH_YOU = None
USE_THEIR_PHOTO = False


def reference_path(name: str) -> Path:
    if name.startswith(OWNER_REFERENCE):
        return config.owner_photos_dir / name.removeprefix(OWNER_REFERENCE)
    if name == config.profile_path(companion["id"]).name:
        return config.profile_path(companion["id"])
    return config.references_dir(companion["id"]) / name


with_you = any(n.startswith(OWNER_REFERENCE) for n in noted) if WITH_YOU is None else WITH_YOU
profile = config.profile_path(companion["id"])
pool = [profile] * profile.exists() + config.references(companion["id"])
if REPLAY and noted:
    lunas = [reference_path(n) for n in noted if not n.startswith(OWNER_REFERENCE)] if INCLUDE_LUNA else []
    them = [reference_path(n) for n in noted if n.startswith(OWNER_REFERENCE)][:1] if with_you else []
else:
    now = datetime.now(timezone.utc)
    history = store.reference_history(companion["id"], list(SociaConfig.LIKED_REACTIONS))
    lunas = poses.chosen(pool, history, now, SociaConfig.PICTURE_REFERENCES) if INCLUDE_LUNA and pool else []
    theirs = {n.removeprefix(OWNER_REFERENCE): past for n, past in history.items() if n.startswith(OWNER_REFERENCE)}
    them = poses.chosen(config.owner_faces(), theirs, now, 1) if with_you and lunas else []
photo = store.last_photo(picture["chat_id"]) if USE_THEIR_PHOTO else None
them = them if not photo else []

# %% [markdown]
# ### Step 3 · The instruction the image model reads

# %%
prompt, order = image_prompt(DESCRIPTION, len(lunas), photo is not None, bool(them))
sources = {"luna": iter(lunas), "them": iter(them), "photo": iter([config.images_dir / photo["file"]] if photo else [])}
references = [next(sources[kind]) for kind in order]
thumbs([(path, f"<image{n}> {kind}") for n, (path, kind) in enumerate(zip(references, order), start=1)], 200)
print(prompt)

# %% [markdown]
# ### Step 4 · Each person once in the references
#
# `Faces.once_each`, as `Conversation.drawn` runs it first: a reference with someone in it twice (a
# split-screen selfie) is cut down to their largest face. The others come back unchanged.

# %%
originals = [Path(p).read_bytes() for p in references]
cut = [faces.once_each(data) for data in originals]
faces.unload()
for n, (before, after) in enumerate(zip(originals, cut), start=1):
    if after is not before:
        thumbs([(before, f"<image{n}> as it was"), (after, "cut")], 260)
print(sum(a is not b for a, b in zip(originals, cut)), "of", len(cut), "references cut")

# %% [markdown]
# ### Step 5 · The request, and how big each picture is inside the model
#
# What Socia sends (`POST /pictures`), and what the service makes of it. All the references together get
# `REFERENCE_PICTURES` pictures' worth of pixels (`SHARE` here), each keeping its shape. Each is read twice:
#
# - by the **text encoder**, as vision tokens beside the instruction's words: about one per 32×32 pixels;
# - by the **VAE**, as latents: one token of 64 numbers per 16×16 pixels, which sit in the diffusion model's
#   sequence next to the picture being drawn. Every step attends to all of them.
#
# The new picture takes the last reference's shape at about `resolution × resolution` pixels.

# %%
refs_dir = OUT / "references"
refs_dir.mkdir()
paths = []
for n, data in enumerate(cut, start=1):
    paths.append(refs_dir / f"image{n}.png")
    paths[-1].write_bytes(data)
job = {"prompt": prompt, "refs": [str(p) for p in paths], "resolution": config.image_resolution, "seed": 7}


def sizes(job: dict, share: int = SHARE) -> tuple[list[dict], dict]:
    """Each reference's size inside the model, and the picture's."""
    area = config.image_resolution ** 2 * min(1.0, share / max(len(job["refs"]), 1))
    rows = []
    for n, path in enumerate(job["refs"], start=1):
        image = Image.open(path)
        w, h, _ = calculate_dimensions(area, image.width / image.height)
        rows.append({"image": f"<image{n}>", "size": f"{image.width}×{image.height}", "read at": f"{w}×{h}",
                     "encoder tokens": (w // 32) * (h // 32), "VAE tokens": (w // 16) * (h // 16)})
    last = Image.open(job["refs"][-1]) if job["refs"] else None
    w, h, _ = calculate_dimensions(config.image_resolution ** 2, last.width / last.height) if last else (
        config.image_resolution, config.image_resolution, None)
    return rows, {"width": w, "height": h, "tokens": (w // 16) * (h // 16)}


rows, target = sizes(job)
table(rows, ["image", "size", "read at", "encoder tokens", "VAE tokens"])
print(f"The picture: {target['width']}×{target['height']} = {target['tokens']} tokens; the references' latents: "
      f"{sum(r['VAE tokens'] for r in rows)} tokens beside it. Each step works on all of them, plus the instruction.")

# %% [markdown]
# ## Part 2 · Inside the image service
#
# ### Step 6 · Take the GPU
#
# As the service does for each picture: wait until it is idle, then empty Ollama. Sentia's monitor is kept from
# loading Socia's models back until the last cell.

# %%
hold = await GpuHold(config).start()
torch.cuda.reset_peak_memory_stats()
print("the card:", gpu())

# %% [markdown]
# ### Step 7 · The read pass: the text encoder
#
# Qwen3-VL 8B, kept in 4-bit (6 GB), reads the instruction **and looks at every reference**, as one
# conversation. Its last hidden states (4096 numbers per token) are what the diffusion model is conditioned
# on. `image_pad_mask` marks the tokens that are pictures. The service runs this in its own process and
# saves the result to a small file, so the encoder and the diffusion model are never on the GPU together.

# %%
from transformers import Qwen3VLForConditionalGeneration

with timer("load the text encoder"):
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(weights.TEXT_ENCODER, device_map="cuda")
    reader = QwenImage21Pipeline.from_pretrained(weights.PIPELINE, text_encoder=encoder, transformer=None, vae=None,
                                                 dtype=torch.bfloat16)


def read(job: dict, share: int = SHARE):
    """imagegen's read pass: the references sized as it sizes them, then the encoder's embeddings."""
    passes.REFERENCE_PICTURES = share
    try:
        images = passes.references(reader, job)
        with torch.no_grad():
            return reader.encode_prompt(prompt=job["prompt"], image=images or None, device="cuda")
    finally:
        passes.REFERENCE_PICTURES = SHARE


with timer("read the instruction and the references"):
    embeds, mask, pad = read(job)
picture_tokens = int(pad.sum())
print(f"embeddings: {tuple(embeds.shape)} (batch, tokens, numbers per token): {embeds.shape[1] - picture_tokens} "
      f"tokens of words, {picture_tokens} of pictures")
print(f"the read pass's template: {reader.prompt_template_ti2i[:160]!r}…")
del reader, encoder
free()
print("the card after unloading the encoder:", gpu())

# %% [markdown]
# ### Step 8 · The VAE: pictures to latents and back
#
# The VAE (Qwen-Image 2.1's, 0.25 GB) squeezes every 16×16 pixels of a picture (with its alpha channel) into
# 64 numbers, and its decoder turns those back into pixels. The diffusion model never sees pixels: it works
# on these latents: 64 numbers where the picture has 768 (16 × 16 pixels × red, green, blue). Each latent
# channel is then scaled to mean 0 and spread 1 (`latents_mean`, `latents_std` in the VAE's config).
#
# For each reference: the picture as the model reads it, its latents (their three main directions as
# colours, one square per token), and the VAE's decoding of them. PSNR says how close the round trip is:
# above 30 dB is hard to tell apart.

# %%
with timer("load the VAE"):
    vae = AutoencoderKLQwenImage21.from_pretrained(weights.PIPELINE / "vae", dtype=torch.bfloat16).to("cuda")
processor = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=vae.config.z_dim)
vae.enable_tiling()
latents_of = []
for n, row in enumerate(rows, start=1):
    w, h = map(int, row["read at"].split("×"))
    image = processor.resize(Image.open(job["refs"][n - 1]).convert("RGBA"), width=w, height=h)
    with timer(f"<image{n}>: encode {w}×{h}"), torch.no_grad():
        z = normalised(vae, vae.encode(vae_in(processor, image, w, h)).latent_dist.mode())
    with timer(f"<image{n}>: decode"):
        back = decoded(vae, processor, z)
    latents_of.append(z)
    print(f"<image{n}>: latents {tuple(z.shape)} (batch, channels, frames, height, width) = "
          f"{z.shape[3] * z.shape[4]} tokens of {z.shape[1]} numbers")
    thumbs([(png(image.convert("RGB")), f"<image{n}> as read"), (png(latent_colours(z)), "its latents"),
            (png(back), f"decoded: {psnr(image, back)} dB")], 260)
if latents_of:
    thumb(png(channel_strip(latents_of[0])), 900, label="the first 8 of the 64 channels of <image1>")

# %% [markdown]
# Decoding a whole 1024-pixel picture at once needs about 5 GB more of the GPU, so imagegen decodes in tiles
# (`enable_tiling`). Here is the cost of each way, on the first reference.

# %%
if latents_of:
    for tiled in (True, False):
        (vae.enable_tiling if tiled else vae.disable_tiling)()
        torch.cuda.reset_peak_memory_stats()
        try:
            with timer(f"decode {'in tiles' if tiled else 'whole'}"):
                decoded(vae, processor, latents_of[0])
        except torch.OutOfMemoryError:
            print("whole: out of GPU memory")
            free()
    vae.enable_tiling()

# %% [markdown]
# ### Step 9 · The draw pass: 8 steps from noise to the picture
#
# The diffusion model (Qwen-Image 2.1 Turbo, 14 GB in bf16, kept as int8: 6.7 GB) is a transformer of 32
# blocks. Its sequence is the instruction's embeddings, then the references' latents, then the picture's
# latents, which start as pure noise. At each step it predicts a **velocity** for the picture's latents, and
# the scheduler (flow matching, Euler) moves them towards the picture by the next noise level (`sigma`). Turbo
# is distilled to 8 steps, with its own noise levels (`sample_sigmas`); there is no guidance (one pass per step).
#
# `USE_KV_CACHE`: the instruction's and the references' tokens come out the same at every step
# (`causal_condition`), so the pipeline can work them out once in step 1 and only redo the picture's tokens
# after. imagegen turns it off (`use_kv_cache=False`); part 3 measures it.

# %%
USE_KV_CACHE = False
SEED = 7

with timer("load the diffusion model"):
    transformer = QwenImage21Transformer2DModel.from_pretrained(weights.TRANSFORMER, dtype=torch.bfloat16,
                                                                use_safetensors=False)
    drawer = QwenImage21Pipeline.from_pretrained(weights.PIPELINE, text_encoder=None, transformer=transformer, vae=vae,
                                                 dtype=torch.bfloat16)
    drawer.to("cuda")
print("noise levels:", [round(s, 3) for s in drawer.config.sample_sigmas])


def draw(job: dict, embeds, mask, pad, seed: int, share: int = SHARE, use_kv_cache: bool = False,
         sigmas: list[float] | None = None, keep_states: bool = False) -> dict:
    """imagegen's draw pass, timed: each step, then the VAE's decoding; with keep_states, every step's latents."""
    images = passes.originals(job)
    original = pipeline_module.calculate_dimensions
    area = config.image_resolution ** 2 * min(1.0, share / max(len(job["refs"]), 1))
    if images:
        width, height, _ = calculate_dimensions(job["resolution"] ** 2, images[-1].size[0] / images[-1].size[1])
        # As imagegen does: the references at the read pass's smaller area, the picture at its own.
        pipeline_module.calculate_dimensions = lambda target_area, ratio: calculate_dimensions(area, ratio)
    else:
        width = height = job["resolution"]
    noise = packed_noise(height, width, seed).to("cuda")
    states, steps, mark = [noise.cpu()], [], [0.0]

    def step(pipeline, index, timestep, kwargs):
        torch.cuda.synchronize()
        now = time.monotonic()
        steps.append(round(now - mark[0], 2))
        mark[0] = now
        if keep_states:
            states.append(kwargs["latents"].detach().cpu())
        return kwargs

    drawer.encode_prompt = lambda **kwargs: (embeds, mask, pad)
    torch.cuda.empty_cache()  # so the peak below is this drawing's own
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = mark[0] = time.monotonic()
    try:
        latents = drawer(prompt_embeds=embeds, prompt_embeds_mask=mask, image=images or None,
                         output_resolution=job["resolution"], width=width, height=height, latents=noise,
                         sigmas=sigmas, use_kv_cache=use_kv_cache, callback_on_step_end=step,
                         output_type="latent").images
        torch.cuda.synchronize()
        denoised = time.monotonic()
        image = decoded(vae, processor, unpacked(latents, height, width))
        torch.cuda.synchronize()
    finally:
        pipeline_module.calculate_dimensions = original
    return {"image": image, "width": width, "height": height, "steps": steps,
            "denoise": round(denoised - start, 2), "decode": round(time.monotonic() - denoised, 2),
            "peak_gb": gib(torch.cuda.max_memory_reserved()), "states": states if keep_states else [],
            "sigmas": [float(s) for s in drawer.scheduler.sigmas]}


result = draw(job, embeds, mask, pad, SEED, use_kv_cache=USE_KV_CACHE, keep_states=True)
(OUT / "picture.png").write_bytes(png(result["image"]))
thumb(png(result["image"]), 520, label=f"seed {SEED}, {result['width']}×{result['height']}")
table([{"step": i + 1, "sigma": round(result["sigmas"][i], 3), "seconds": s} for i, s in enumerate(result["steps"])],
      ["step", "sigma", "seconds"])
print(f"denoising {result['denoise']} s (step 1 also turns the references into latents), "
      f"decoding {result['decode']} s, GPU peak {result['peak_gb']} GB")

# %% [markdown]
# **Watch it denoise.** Top: the picture's latents after each step, decoded as they are (still noisy).
# Bottom: at each step, the picture the model is heading for, `x0 = x_t − sigma_t · v_t`, worked out from
# two states in a row. The layout (who is where, how many people) is settled in the first steps; the last
# ones add detail. That is why redrawing with a new seed, but the same references, gives the same layout.

# %%
PREVIEWS = True
if PREVIEWS:
    h, w = result["height"], result["width"]
    states = result["states"]
    guesses = clean_guesses(states, result["sigmas"])
    with timer("decode the previews"):
        noisy = [png(decoded(vae, processor, unpacked(s.to("cuda"), h, w)).resize((w // 4, h // 4))) for s in states]
        heading = [png(decoded(vae, processor, unpacked(g.to("cuda"), h, w)).resize((w // 4, h // 4))) for g in guesses]
    thumbs([(image, f"after step {i}" if i else "noise") for i, image in enumerate(noisy)], 150)
    thumbs([(image, f"step {i + 1}: heading for") for i, image in enumerate(heading)], 150)

# %% [markdown]
# ### Step 10 · Where the time goes
#
# This notebook keeps the models loaded between cells; the service does not. It starts a new process for each
# pass and loads the models from disk each time, so the GPU and the RAM come back whole between pictures. For
# each picture it also empties Ollama, and Sentia's monitor loads Socia's models back after (about 15 s). A
# picture that shows someone twice is drawn again, up to `PICTURE_ATTEMPTS` times.

# %%
parts = {"load the text encoder": timer.seconds.get("load the text encoder", 0),
         "read": timer.seconds.get("read the instruction and the references", 0),
         "load the diffusion model": timer.seconds.get("load the diffusion model", 0),
         "load the VAE": timer.seconds.get("load the VAE", 0),
         "step 1 (and the references' latents)": result["steps"][0],
         f"steps 2–{len(result['steps'])}": round(sum(result["steps"][1:]), 2),
         "decode": result["decode"]}
total = sum(parts.values())
table([{"part": k, "seconds": v, "share": f"{v / total:.0%}"} for k, v in parts.items()], ["part", "seconds", "share"])
print(f"one picture as the service makes it: about {total:.0f} s, plus starting two Python processes and "
      f"emptying Ollama; up to {SociaConfig.PICTURE_ATTEMPTS} times when it draws someone twice")
figure, axis = plt.subplots(figsize=(9, 1.6))
left = 0.0
for name, seconds in parts.items():
    axis.barh(0, seconds, left=left, label=name)
    left += seconds
axis.set_yticks([])
axis.set_xlabel("seconds")
axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.6), ncol=4, fontsize=8)
plt.show()

# %% [markdown]
# ### Step 11 · Each person once? The check after drawing
#
# What `Conversation.drawn` does with the picture: face recognition names each face (her, you, or someone
# else) and counts the extra ones. **her score** is how sure it is the woman is her (`FACE_MATCH` and up).

# %%
def known() -> dict[str, list[Path]]:
    profile = config.profile_path(companion["id"])
    return {companion["name"]: [profile, *config.references(companion["id"])] if profile.exists() else [],
            "you": config.owner_faces()}


def check(image: Image.Image) -> dict:
    data = png(image)
    found, _ = faces.read(data)
    prints = {name: faces.prints_of(name, files) for name, files in known().items()}
    scores = [{name: float((p @ face.print).max()) if len(p) else 0.0 for name, p in prints.items()} for face in found]
    faces.unload()
    groups = repeated(found, prints)
    return {"faces": len(found), "extra": sum(len(g) - 1 for g in groups),
            "her score": round(max((s[companion["name"]] for s in scores), default=0.0), 2)}


print(check(result["image"]))

# %% [markdown]
# ## Part 3 · Faster, without drawing anyone twice (off until `SPEED = True`)
#
# Notebook 05 found that three references of her drew her two or three times; since Socia 3.2.5 she gets one.
# Fewer references are also fewer tokens at every step. The variants, each drawn with the same `SEEDS` so they
# can be compared (the three-reference ones add two more of her pictures to the one from step 2):
#
# | Variant | Her references | KV cache | Steps |
# |---|---|---|---|
# | three of her (before 3.2.5) | 3 | off | 8 |
# | today: one of her | 1 | off | 8 |
# | one of her + KV cache | 1 | on | 8 |
# | … references at half the pixels | 1, at half today's pixels | on | 8 |
# | … 6 steps | 1 | on | 6 (two of Turbo's noise levels left out: may lose detail) |
#
# Three of her with the KV cache is left out: its cache does not fit beside the model (14.7 GB on the 12 GB
# card), so the GPU spills into the computer's memory and one drawing took 8 minutes (18 December).
#
# All the variants are read first (the encoder alone on the GPU), then drawn (the diffusion model alone),
# as the service does. A variant that does not fit the GPU is noted and skipped. About a minute per drawing.

# %%
SPEED = False
SEEDS = [7, 8]
SIX_STEPS = [1.0, 0.95418, 0.89508, 0.845148, 0.704534, 0.414568]
TODAY = "today: one of her"
VARIANTS = {
    "three of her (before 3.2.5)": dict(lunas=3, share=SHARE, kv=False, sigmas=None),
    TODAY: dict(lunas=1, share=SHARE, kv=False, sigmas=None),
    "one of her + KV cache": dict(lunas=1, share=SHARE, kv=True, sigmas=None),
    "one of her + KV cache, references at half the pixels": dict(lunas=1, share="half", kv=True, sigmas=None),
    "one of her + KV cache, 6 steps": dict(lunas=1, share=SHARE, kv=True, sigmas=SIX_STEPS),
}


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name).strip("-")


def variant_job(name: str, count: int) -> dict:
    """The instruction and references for ``count`` pictures of her (step 2's first, then her others), the rest
    as in step 3, each person once (Faces.once_each)."""
    hers = (lunas + [p for p in pool if p not in lunas])[:count]
    text, kinds = image_prompt(DESCRIPTION, len(hers), photo is not None, bool(them))
    pools = {kind: iter([d for d, k in zip(cut, order) if k == kind]) for kind in set(order) if kind != "luna"}
    pools["luna"] = iter([faces.once_each(Path(p).read_bytes()) for p in hers])
    faces.unload()
    folder = OUT / "variants" / slug(name)
    folder.mkdir(parents=True, exist_ok=True)
    refs = []
    for n, kind in enumerate(kinds, start=1):
        refs.append(folder / f"image{n}.png")
        refs[-1].write_bytes(next(pools[kind]))
    return {"prompt": text, "refs": [str(r) for r in refs], "resolution": config.image_resolution}


trials = []
if SPEED and not lunas:
    print("She is not in this picture (step 2): the variants change her references. Pick another picture.")
elif SPEED:
    # Read every variant with the encoder alone on the GPU.
    del drawer, transformer
    free()
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(weights.TEXT_ENCODER, device_map="cuda")
    reader = QwenImage21Pipeline.from_pretrained(weights.PIPELINE, text_encoder=encoder, transformer=None, vae=None,
                                                 dtype=torch.bfloat16)
    read_ones = {}
    for name, v in VARIANTS.items():
        v_job = variant_job(name, v["lunas"])
        # "half": each reference at half the pixels it gets today.
        if v["share"] == "half":
            v["share"] = min(len(v_job["refs"]), SHARE) / 2
        started = time.monotonic()
        read_ones[name] = (v_job, read(v_job, v["share"]), round(time.monotonic() - started, 1))
    del reader, encoder
    free()
    # Then draw them with the diffusion model alone.
    transformer = QwenImage21Transformer2DModel.from_pretrained(weights.TRANSFORMER, dtype=torch.bfloat16,
                                                                use_safetensors=False)
    drawer = QwenImage21Pipeline.from_pretrained(weights.PIPELINE, text_encoder=None, transformer=transformer, vae=vae,
                                                 dtype=torch.bfloat16)
    drawer.to("cuda")
    for name, v in VARIANTS.items():
        v_job, (v_embeds, v_mask, v_pad), read_seconds = read_ones[name]
        v_rows, v_target = sizes(v_job, v["share"])
        tokens = v_embeds.shape[1] + sum(r["VAE tokens"] for r in v_rows) + v_target["tokens"]
        for seed in SEEDS:
            row = {"variant": name, "seed": seed, "references": len(v_job["refs"]), "tokens": tokens,
                   "read s": read_seconds}
            try:
                drawn = draw(v_job, v_embeds, v_mask, v_pad, seed, share=v["share"], use_kv_cache=v["kv"],
                             sigmas=v["sigmas"])
            except torch.OutOfMemoryError:
                free()
                trials.append({**row, "note": "out of GPU memory"})
                print(f"{name}, seed {seed}: out of GPU memory")
                continue
            (OUT / "variants" / f"{slug(name)}-{seed}.png").write_bytes(png(drawn["image"]))
            trials.append({**row, **check(drawn["image"]), "image": drawn["image"], "steps": len(drawn["steps"]),
                           "step 1 s": drawn["steps"][0],
                           "later steps s": round(sum(drawn["steps"][1:]) / max(len(drawn["steps"]) - 1, 1), 2),
                           "denoise s": drawn["denoise"], "decode s": drawn["decode"], "GPU GB": drawn["peak_gb"]})
            print(f"{name}, seed {seed}: {drawn['denoise'] + drawn['decode']:.0f} s, {trials[-1]['extra']} extra")
else:
    print("Set SPEED = True to draw the variants.")

# %% [markdown]
# ### Step 13 · Compare
#
# One row per drawing: the sequence's length, the time of step 1 and of each later step, and the faces.
# Denoising plus decoding is what each picture costs beyond loading the models.

# %%
if trials:
    table(trials, ["variant", "seed", "references", "tokens", "step 1 s", "later steps s", "denoise s", "decode s",
                   "GPU GB", "faces", "extra", "her score", "note"], 40)
    base = [t["denoise s"] + t["decode s"] for t in trials if t["variant"] == TODAY and "denoise s" in t]
    for name in VARIANTS:
        done = [t for t in trials if t["variant"] == name and "denoise s" in t]
        if not done:
            print(f"{name}: did not fit")
            continue
        seconds = sum(t["denoise s"] + t["decode s"] for t in done) / len(done)
        faster = f", {sum(base) / len(base) / seconds:.1f}× as fast as today" if base else ""
        once = sum(1 for t in done if not t["extra"])
        print(f"{name}: {seconds:.0f} s a drawing{faster}; {once} of {len(done)} with each person once; "
              f"her score {min(t['her score'] for t in done)}–{max(t['her score'] for t in done)}")
    for t in trials:
        if "image" in t:
            thumb(png(t["image"]), 300, label=f"{t['variant']} · seed {t['seed']}: {t['extra']} extra, "
                                              f"her {t['her score']}")

# %% [markdown]
# ### What to change, depending on what part 3 shows
#
# The first run (18 December, picture 219, her alone, one seed), denoising and decoding:
#
# | Variant | Seconds | GPU peak | Her score |
# |---|---|---|---|
# | three of her (before 3.2.5) | 36 | 9.8 GB | 0.83 |
# | today: one of her | 23 | 9.2 GB | 0.94 |
# | one of her + KV cache | 14 | 11.5 GB | 0.94 |
# | … references at half the pixels | 13 | 9.7 GB | 0.87 |
# | … 6 steps | 12 | 11.5 GB | 0.91 |
#
# Her once in all of them, and the pictures hard to tell apart. The KV cache makes each step after the first
# 1.4 s instead of 2.7 s, but holds 2.3 GB more: with a second reference (you) it may not fit the card. Loading
# the two models took 15 s more, and the service pays that for every picture.
#
# - **One reference of her** (today) with no extra faces and her still recognised: `PICTURE_ATTEMPTS` can come
#   down, since every retry is a whole picture.
# - **KV cache** faster and fitting: `use_kv_cache=True` in imagegen's `app/passes.py`. Its pictures differ
#   from the uncached ones for a seed but are as good (diffusers' note on the flag).
# - **Half the pixels** or **6 steps** still good: `REFERENCE_PICTURES` in `app/passes.py`, or `sigmas` in its
#   pipeline call.
# - **Loading** (step 10) is paid for every picture: keeping the diffusion model loaded between pictures
#   would save it, but holds 7 GB of the GPU that Socia's chat model needs.

# %% [markdown]
# ## Give the GPU back
#
# Run this when you are done, even after an error: it unloads everything here and lets Sentia's monitor
# load Socia's models again.

# %%
for name in ("drawer", "transformer", "vae", "reader", "encoder"):
    globals().pop(name, None)
hold.release()
print("the card:", gpu())
