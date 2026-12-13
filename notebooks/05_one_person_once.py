# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 05 · Each person once in her pictures
#
# Her pictures sometimes show the same person more than once: her two, three or four times, or you
# twice. On 7 December Sophia drew you twice, because the photo she stepped into was your split-screen
# selfie. That photo has you in it twice, and her instruction said "keep `<image1>`'s people as they
# are".
#
# Face recognition (InsightFace: SCRFD finds the faces, ArcFace turns each one into a 512-number
# print) tells whether two faces are one person. Socia now uses it twice for every picture (not
# released yet; see `Conversation.drawn` in `ui/app/chat.py`):
#
# | When | Code | What it does |
# |---|---|---|
# | before drawing | `Faces.once_each` | cuts a reference with someone in it twice down to their largest face, at the split-screen line if there is one |
# | after drawing | `Faces.repeats` | counts the extra faces; the picture is drawn again (new seed, `EACH_PERSON_ONCE` added) up to `PICTURE_ATTEMPTS` times, keeping the one with the fewest extra faces |
#
# This notebook measures that, one step at a time:
#
# 1. **Baseline:** every picture she has drawn, and which ones show someone more than once.
# 2. **One picture up close:** its faces, whose they are, and how alike they are.
# 3. **The threshold:** is `FACE_MATCH` in the right place?
# 4. **What went in:** the picture's references and instruction.
# 5. **The first pass:** each reference before and after `once_each`.
# 6. **Redraw, before and after** (off until `MAKE = True`): the old way, then Socia's guarded way.
# 6b. **Experiments** (off until `TRY = True`): one reference of her instead of several, and the
#    number of people said first.
# 6c. **Two passes** (off until `TWO_PASS = True`): the scene first without her, then her face put in.
# 7. **Compare**, and what to try next.
#
# Nothing is written to her database. Pictures and tables go to `results/05_one_person_once/`, which
# is never in git.

# %%
import csv
import io
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.chat import OWNER_REFERENCE, Conversation
from app.config import SociaConfig
from app.faces import Faces, repeated
from app.images import ImageService
from app.ollama import Ollama
from app.persona import EACH_PERSON_ONCE, image_prompt
from app.store import SociaStore
from lab import gpu, table, thumb, thumbs, watch

config = SociaConfig.from_env()
store = SociaStore(config.database_url)
faces = Faces(config)
images = ImageService(config)
OUT = Path("results/05_one_person_once")
OUT.mkdir(parents=True, exist_ok=True)
print("FACE_MATCH:", SociaConfig.FACE_MATCH, "| PICTURE_ATTEMPTS:", SociaConfig.PICTURE_ATTEMPTS,
      "| PICTURE_REFERENCES:", SociaConfig.PICTURE_REFERENCES)
print("image service:", config.imagegen_url, "| ready:", await images.available())
print("the card:", gpu())


# %% [markdown]
# ### Helpers
#
# `known(...)` lists the pictures each person is known by: hers (her profile picture and her other
# pictures) and yours (`/data/owner`), the same as Socia's `Conversation.known_people`. `look(...)`
# reads a picture's faces, names each one by the closest known person (or "someone else" below
# `FACE_MATCH`), and groups the ones that are one person seen more than once. `boxed(...)` draws the
# boxes: one colour for each person seen more than once, and white for faces seen once.

# %%
def known(companion_id: int, her: str) -> dict[str, list[Path]]:
    profile = config.profile_path(companion_id)
    return {her: [profile, *config.references(companion_id)] if profile.exists() else [],
            "you": config.owner_faces()}


def look(data: bytes, people: dict[str, list[Path]]):
    found, _ = faces.read(data)
    prints = {name: faces.prints_of(name, files) for name, files in people.items()}
    rows = []
    for i, face in enumerate(found):
        scores = {name: float((p @ face.print).max()) if len(p) else 0.0 for name, p in prints.items()}
        best = max(scores, key=scores.get)
        rows.append({"face": i, "who": best if scores[best] >= SociaConfig.FACE_MATCH else "someone else",
                     "score": round(scores[best], 2), **{name: round(s, 2) for name, s in scores.items()},
                     "box": tuple(round(v) for v in face.box)})
    return found, rows, repeated(found, prints)


COLOURS = ["#ff3b30", "#34c759", "#0a84ff", "#ff9f0a", "#bf5af2"]


def boxed(data: bytes, found, rows, groups) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(image)
    side = max(image.size)
    try:
        font = ImageFont.load_default(size=max(14, side // 40))
    except TypeError:
        font = ImageFont.load_default()
    group_of = {i: g for g, members in enumerate(groups) for i in members}
    for i, face in enumerate(found):
        colour = COLOURS[group_of[i] % len(COLOURS)] if i in group_of else "#ffffff"
        draw.rectangle(face.box, outline=colour, width=max(2, side // 250))
        draw.text((face.box[0] + 4, face.box[3] + 4), f"{i} {rows[i]['who']} {rows[i]['score']}", fill=colour,
                  font=font, stroke_width=2, stroke_fill="black")
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def reference_path(name: str, companion_id: int) -> Path:
    """A reference as picture_references names it: profile.png, one of hers, or owner/<file> for yours."""
    if name.startswith(OWNER_REFERENCE):
        return config.owner_photos_dir / name.removeprefix(OWNER_REFERENCE)
    if name == config.profile_path(companion_id).name:
        return config.profile_path(companion_id)
    return config.references_dir(companion_id) / name


# %% [markdown]
# ## Step 1 · Baseline: every picture she has drawn
#
# Every generated picture, read by face recognition. **extra** counts the faces too many: a person
# seen 3 times counts 2. **refs** is how many references Socia noted for it. Socia only started noting
# them in late November, so 0 often means "not noted" rather than "none".

# %%
with store.connect() as db:
    pictures = db.execute(
        "SELECT i.id, i.file, i.prompt, i.chat_id, i.created_at, c.companion_id, co.name AS her, "
        "(SELECT count(*) FROM picture_references r WHERE r.image_id = i.id) AS refs "
        "FROM images i JOIN chats c ON c.id = i.chat_id JOIN companions co ON co.id = c.companion_id "
        "WHERE i.kind = 'generated' ORDER BY i.id").fetchall()

scan = []
async with watch(config, f"reading the faces in {len(pictures)} pictures"):
    for picture in pictures:
        path = config.images_dir / picture["file"]
        if not path.exists():
            continue
        found, rows, groups = look(path.read_bytes(), known(picture["companion_id"], picture["her"]))
        scan.append({**picture, "found": found, "rows": rows, "groups": groups, "faces": len(found),
                     "twice": ", ".join(f"{rows[g[0]]['who']} ×{len(g)}" for g in groups),
                     "extra": sum(len(g) - 1 for g in groups)})
faces.unload()

flagged = [s for s in scan if s["extra"]]
print(f"{len(scan)} pictures; {len(flagged)} show someone more than once ({sum(s['extra'] for s in flagged)} extra faces)")
by_faces = Counter(s["faces"] for s in scan)
table([{"faces in it": n, "pictures": by_faces[n], "with someone twice": sum(1 for s in flagged if s["faces"] == n)}
       for n in sorted(by_faces)], ["faces in it", "pictures", "with someone twice"])
table(flagged, ["id", "her", "faces", "twice", "refs", "prompt"], 90)
thumbs([(config.images_dir / s["file"], f"{s['id']}: {s['twice']}") for s in flagged], 220)

with open(OUT / "baseline.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, ["id", "her", "faces", "twice", "extra", "refs", "created_at", "prompt"],
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(scan)

# %% [markdown]
# **Stop here and check:** are all of these really the same person twice? Note any that are not (a
# mirror, a twin by design), and any picture with copies that is missing from the list.

# %% [markdown]
# ## Step 2 · One picture up close
#
# `PICK` is the picture to look at; by default it is the newest flagged one. Each face's box shows
# whose it is and how sure face recognition is. The matrix shows how alike every pair of faces is
# (1.0 means the same print).

# %%
PICK = None
pick = next(s for s in scan if s["id"] == PICK) if PICK else flagged[-1]
data = (config.images_dir / pick["file"]).read_bytes()
thumb(boxed(data, pick["found"], pick["rows"], pick["groups"]), 640,
      label=f"picture {pick['id']} ({pick['her']}): {pick['twice']}")
table(pick["rows"], ["face", "who", "score", pick["her"], "you", "box"])
prints = np.array([face.print for face in pick["found"]])
print("How alike each pair of faces is:\n", np.round(prints @ prints.T, 2))
print("\nHer description:", pick["prompt"])

# %% [markdown]
# ## Step 3 · Is `FACE_MATCH` in the right place?
#
# Left: how alike each pair of faces in the same picture is. Pairs to the right of the line count as
# one person. Right: each face's score against the closest known person (her or you). Faces to the
# right of the line are named. A clear gap around the line means the threshold is safe.

# %%
same, different = [], []
for s in scan:
    in_group = {i: g for g, members in enumerate(s["groups"]) for i in members}
    for i in range(len(s["found"])):
        for j in range(i + 1, len(s["found"])):
            alike = float(s["found"][i].print @ s["found"][j].print)
            (same if in_group.get(i, -1) == in_group.get(j, -2) else different).append(alike)
best = [row["score"] for s in scan for row in s["rows"]]

figure, (left, right) = plt.subplots(1, 2, figsize=(12, 3.5))
bins = np.linspace(-0.2, 1, 49)
left.hist(different, bins, alpha=0.7, label=f"different people ({len(different)})")
left.hist(same, bins, alpha=0.7, label=f"one person twice ({len(same)})")
left.axvline(SociaConfig.FACE_MATCH, color="black", linestyle="--", label=f"FACE_MATCH {SociaConfig.FACE_MATCH}")
left.set_title("faces in the same picture, pair by pair")
left.legend()
right.hist(best, bins, color="grey")
right.axvline(SociaConfig.FACE_MATCH, color="black", linestyle="--")
right.set_title("each face against the closest known person")
plt.show()
print("closest pair of different people:", round(max(different, default=0), 2),
      "| least alike copies (by the pair, before the known-person rule):", round(min(same, default=0), 2))

# %% [markdown]
# ## Step 4 · What went into that picture
#
# The references Socia noted for it, and whether it stepped into a photo of yours. Photos are not
# noted as references, so `USE_THEIR_PHOTO = None` guesses: it is yes when the chat had a photo before
# the picture and none of your own pictures were used. Set it to `True` or `False` to choose.
# The instruction is rebuilt with today's `image_prompt`.

# %%
USE_THEIR_PHOTO = None
with store.connect() as db:
    noted = [row["reference"] for row in db.execute(
        "SELECT reference FROM picture_references WHERE image_id = %s ORDER BY used_at", (pick["id"],)).fetchall()]
    photo = db.execute("SELECT * FROM images WHERE chat_id = %s AND kind = 'photo' AND id < %s ORDER BY id DESC LIMIT 1",
                       (pick["chat_id"], pick["id"])).fetchone()
hers = [reference_path(name, pick["companion_id"]) for name in noted if not name.startswith(OWNER_REFERENCE)]
yours = [reference_path(name, pick["companion_id"]) for name in noted if name.startswith(OWNER_REFERENCE)]
with_photo = (photo is not None and not yours) if USE_THEIR_PHOTO is None else bool(USE_THEIR_PHOTO and photo)
if not hers:
    print("No references were noted for this picture: pick a newer one, or set them by hand.")
prompt, order = image_prompt(pick["prompt"], len(hers), with_photo, bool(yours))
sources = {"luna": iter(hers), "them": iter(yours), "photo": iter([config.images_dir / photo["file"]] if with_photo else [])}
references = [next(sources[kind]) for kind in order]
thumbs([(path, f"<image{n}> {kind}") for n, (path, kind) in enumerate(zip(references, order), start=1)], 220)
print(prompt)

# %% [markdown]
# ## Step 5 · The first pass: each reference with each person once
#
# Each reference before (boxes) and after `Faces.once_each`. A reference with no one in it twice
# comes back unchanged. Her own references should have her once each; if one has her twice, that
# one is cut too.

# %%
originals = [Path(path).read_bytes() for path in references]
cut = []
for n, (data, kind) in enumerate(zip(originals, order), start=1):
    people = known(pick["companion_id"], pick["her"])
    found, rows, groups = look(data, people)
    after = faces.once_each(data)
    cut.append(after)
    changed = "cut" if after is not data else "unchanged"
    thumbs([(boxed(data, found, rows, groups), f"<image{n}> {kind}: {len(found)} faces"),
            (after, f"after: {changed}")], 300)
faces.unload()

# %% [markdown]
# ## Step 6 · Redraw it, before and after (off until `MAKE = True`)
#
# - **before:** the way she drew it until now: the references as they are, and the old instruction
#   (today's without "each person once", wherever it says it), drawn `TIMES` times.
# - **after:** Socia's `Conversation.drawn` itself: the first pass, then draw, check, and draw again,
#   up to `PICTURE_ATTEMPTS` times. Every attempt is recorded, not only the one she keeps.
#
# Each drawing takes the GPU for about a minute, and she answers slowly right after.

# %%
MAKE = False
TIMES = 2
runs = []
if MAKE:
    stamp = OUT / time.strftime("%Y-%m-%d_%H%M%S")
    stamp.mkdir()
    people = known(pick["companion_id"], pick["her"])
    # "each person once" sits mid-sentence (her with you: "…their pictures, each person once, but not…")
    # or ends one (her in your photo: "…as they are, each person once."); the old instruction had neither.
    old_prompt = prompt.replace(", each person once,", ",").replace(", each person once.", ".")
    assert old_prompt != prompt, "the instruction no longer says 'each person once': update how step 6 removes it"
    for n in range(TIMES):
        started = time.monotonic()
        async with watch(config, f"before {n + 1} of {TIMES}"):
            image = await images.generate(old_prompt, originals)
        found, rows, groups = look(image, people)
        faces.unload()
        (stamp / f"before-{n + 1}.png").write_bytes(image)
        runs.append({"arm": "before", "run": n + 1, "attempt": 1, "extra": sum(len(g) - 1 for g in groups),
                     "seconds": round(time.monotonic() - started), "image": image, "found": found, "rows": rows,
                     "groups": groups, "prompt": old_prompt})

    conversation = Conversation(config, store, Ollama(config), images, None, faces)
    drawn = images.generate
    for n in range(TIMES):
        attempts = []

        async def recorded(text, data, attempts=attempts):
            started = time.monotonic()
            image = await drawn(text, data)
            attempts.append((text, image, time.monotonic() - started))
            return image

        images.generate = recorded
        try:
            async with watch(config, f"after {n + 1} of {TIMES}"):
                kept = await conversation.drawn(prompt, originals, people)
        finally:
            images.generate = drawn
        for a, (text, image, seconds) in enumerate(attempts, start=1):
            found, rows, groups = look(image, people)
            (stamp / f"after-{n + 1}-attempt-{a}{'-kept' if image is kept else ''}.png").write_bytes(image)
            runs.append({"arm": "after", "run": n + 1, "attempt": a, "kept": image is kept,
                         "extra": sum(len(g) - 1 for g in groups), "seconds": round(seconds), "image": image,
                         "found": found, "rows": rows, "groups": groups, "prompt": text})
        faces.unload()
    (stamp / "prompt.txt").write_text(f"before:\n{old_prompt}\n\nafter:\n{prompt}\n\nretry adds:\n{EACH_PERSON_ONCE}\n")
    for run in runs:
        label = f"{run['arm']} {run['run']}·{run['attempt']}: {run['extra']} extra" + (" (kept)" if run.get("kept") else "")
        thumb(boxed(run["image"], run["found"], run["rows"], run["groups"]), 360, label=label)

# %% [markdown]
# ## Step 6b · Experiments: fewer references, and the number of people first (off until `TRY = True`)
#
# Step 6 drew every attempt alike: a new seed and the retry line did not change the layout, so the
# copies come from what goes in. Each variant here is drawn `TRIES` times, one attempt each (no
# redraw), from the references after the first pass, the way Socia sends them:
#
# | Variant | Her references | Instruction |
# |---|---|---|
# | control | all of them | today's |
# | one reference | only the first (her profile picture, when it was noted first) | today's, for one picture of her |
# | head count | all of them | "There are exactly N people in the picture, each shown once." first |
# | both | only the first | the head count first |
#
# N is her, plus you when your picture is used, plus the faces in your photo when she steps into
# one. Remove variants from `VARIANTS` to save time: each drawing takes about a minute.

# %%
TRY = False
TRIES = 2
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def head_count(kinds: list[str], refs: list[bytes]) -> str:
    people = 1 + ("them" in kinds)
    if "photo" in kinds:
        people += len(faces.read(refs[kinds.index("photo")])[0])
    noun = "person" if people == 1 else "people"
    return f"There are exactly {NUMBERS.get(people, people)} {noun} in the picture, each shown once. "


def variant(luna_count: int, count_first: bool) -> tuple[str, list[bytes]]:
    """The instruction and the references for luna_count pictures of her, the head count first if asked."""
    text, kinds = image_prompt(pick["prompt"], luna_count, with_photo, bool(yours))
    pools = {kind: iter([data for data, k in zip(cut, order) if k == kind][:luna_count if kind == "luna" else None])
             for kind in set(order)}
    refs = [next(pools[kind]) for kind in kinds]
    if count_first:
        text = head_count(kinds, refs) + text
    return text, refs


VARIANTS = {"control": (len(hers), False), "one reference": (1, False),
            "head count": (len(hers), True), "both": (1, True)}
trials = []
if TRY and not hers:
    print("No references of her were noted for this picture (step 4): pick another one.")
elif TRY:
    trial_dir = OUT / f"{time.strftime('%Y-%m-%d_%H%M%S')}_6b"
    trial_dir.mkdir()
    people = known(pick["companion_id"], pick["her"])
    texts = {}
    for name, (count, first) in VARIANTS.items():
        text, refs = texts[name] = variant(count, first)
        for n in range(TRIES):
            started = time.monotonic()
            async with watch(config, f"{name} {n + 1} of {TRIES}"):
                image = await images.generate(text, refs)
            found, rows, groups = look(image, people)
            faces.unload()
            (trial_dir / f"{name.replace(' ', '-')}-{n + 1}.png").write_bytes(image)
            trials.append({"variant": name, "run": n + 1, "references": len(refs), "faces": len(found),
                           "extra": sum(len(g) - 1 for g in groups), "seconds": round(time.monotonic() - started),
                           "image": image, "found": found, "rows": rows, "groups": groups, "prompt": text})
    (trial_dir / "prompts.txt").write_text("\n\n".join(f"{name} ({len(refs)} references):\n{text}"
                                                       for name, (text, refs) in texts.items()) + "\n")
    with open(trial_dir / "trials.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, ["variant", "run", "references", "faces", "extra", "seconds", "prompt"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    for trial in trials:
        thumb(boxed(trial["image"], trial["found"], trial["rows"], trial["groups"]), 360,
              label=f"{trial['variant']} {trial['run']}: {trial['faces']} faces, {trial['extra']} extra")
    table(trials, ["variant", "run", "references", "faces", "extra", "seconds"])
    for name in VARIANTS:
        rows = [t for t in trials if t["variant"] == name]
        print(f"{name}: {sum(1 for t in rows if not t['extra'])} of {len(rows)} with each person once")
else:
    print("Set TRY = True to draw the experiments.")

# %% [markdown]
# ## Step 6c · Two passes: the scene first, then her face (off until `TWO_PASS = True`)
#
# Step 6b: one reference of her stops the copies (0 extra faces in 4), but she takes that picture's
# head tilt, smile and top every time; three references give her two or three times. Here her picture
# never reaches the drawing of the scene:
#
# 1. **The scene:** drawn from her description alone, with "a woman" (`HER_LOOK` says roughly how she
#    looks, so the face fits the hair and skin) and your picture or photo as usual. The image model
#    picks her pose, angle, expression and clothes itself.
# 2. **Her face:** an edit of that drawing, with her face (her first reference, cut to the face and
#    hair) as `<image1>` and the drawing as `<image2>`, last, so the picture keeps the drawing's shape.
#
# Each run is two drawings (about two minutes). For each run: the scene, the result, its extra faces,
# and whether face recognition knows her in it (**her score**, against `FACE_MATCH`).
# Her in your photo is harder: "the woman" in the edit is ambiguous when your photo has women in it.

# %%
TWO_PASS = False
TWO_PASS_RUNS = 3
HER_LOOK = "a young woman with long dark wavy hair"
FACE_MARGIN = 0.3  # how much wider than the face box the cut of her face is on each side (more above, for her hair)


def face_cut(data: bytes) -> bytes:
    """Her face and hair from a reference: the largest face's box, FACE_MARGIN larger on each side."""
    found, _ = faces.read(data)
    if not found:
        return data
    x1, y1, x2, y2 = max(found, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1])).box
    image = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = x2 - x1, y2 - y1
    # Her hair above and beside the face, but not her neck and top: those would be copied again.
    box = (max(0, x1 - FACE_MARGIN * w), max(0, y1 - 2 * FACE_MARGIN * h),
           min(image.width, x2 + FACE_MARGIN * w), min(image.height, y2 + 0.15 * h))
    out = io.BytesIO()
    image.crop(tuple(round(v) for v in box)).save(out, "PNG")
    return out.getvalue()


def scene_step() -> tuple[str, list[bytes]]:
    """The first pass: her description with no picture of her."""
    description = pick["prompt"].strip().rstrip(".")
    theirs = [data for data, kind in zip(cut, order) if kind in ("them", "photo")]
    if with_photo:
        return (f"Add {HER_LOOK} into <image1>: {description}. Keep <image1>'s scene and people as they are, "
                "each person once. Photorealistic, natural light.", theirs[:1])
    if yours:
        return (f"A new photorealistic photo of two people together, {HER_LOOK} and the person in <image1>: "
                f"{description}. Keep <image1>'s face and identity exactly, but not their clothes, pose or "
                "background unless asked. Each person once. Natural light.", theirs[:1])
    return f"A new photorealistic photo of {HER_LOOK}: {description}. Natural light.", []


FACE_STEP = ("Give the woman in <image2> the face and hair of the woman in <image1>, exactly as in <image1>. "
             "Keep everything else in <image2> as it is: her pose, the angle of her head, her expression, her "
             "clothes, the other people and the background. Each person once. Photorealistic.")

passes = []
if TWO_PASS and not hers:
    print("No references of her were noted for this picture (step 4): pick another one.")
elif TWO_PASS:
    two_dir = OUT / f"{time.strftime('%Y-%m-%d_%H%M%S')}_6c"
    two_dir.mkdir()
    people = known(pick["companion_id"], pick["her"])
    her_face = face_cut(next(data for data, kind in zip(cut, order) if kind == "luna"))
    faces.unload()
    (two_dir / "her-face.png").write_bytes(her_face)
    scene_text, scene_refs = scene_step()
    for n in range(TWO_PASS_RUNS):
        started = time.monotonic()
        async with watch(config, f"two passes {n + 1} of {TWO_PASS_RUNS}: the scene"):
            scene = await images.generate(scene_text, scene_refs)
        async with watch(config, f"two passes {n + 1} of {TWO_PASS_RUNS}: her face"):
            image = await images.generate(FACE_STEP, [her_face, scene])
        found, rows, groups = look(image, people)
        faces.unload()
        (two_dir / f"run-{n + 1}-scene.png").write_bytes(scene)
        (two_dir / f"run-{n + 1}.png").write_bytes(image)
        passes.append({"run": n + 1, "faces": len(found), "extra": sum(len(g) - 1 for g in groups),
                       "her score": max((r[pick["her"]] for r in rows), default=0.0),
                       "her": sum(1 for r in rows if r["who"] == pick["her"]),
                       "seconds": round(time.monotonic() - started),
                       "scene": scene, "image": image, "found": found, "rows": rows, "groups": groups})
    (two_dir / "prompts.txt").write_text(f"scene ({len(scene_refs)} references):\n{scene_text}\n\n"
                                         f"her face (her face, the scene):\n{FACE_STEP}\n")
    with open(two_dir / "passes.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, ["run", "faces", "extra", "her", "her score", "seconds"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(passes)
    thumbs([(her_face, "her face, as sent")], 200)
    for run in passes:
        thumbs([(run["scene"], f"run {run['run']}: the scene"),
                (boxed(run["image"], run["found"], run["rows"], run["groups"]),
                 f"with her face: {run['extra']} extra, her score {run['her score']}")], 360)
    table(passes, ["run", "faces", "extra", "her", "her score", "seconds"])
    print(f"{sum(1 for r in passes if not r['extra'] and r['her'] == 1)} of {len(passes)} with each person once "
          f"and her recognised (FACE_MATCH {SociaConfig.FACE_MATCH})")
else:
    print("Set TWO_PASS = True to draw the two passes.")

# %% [markdown]
# ## Step 7 · Compare
#
# One row per drawing. For **after**, the picture she would send is the `kept` one. Its extra faces,
# and how many attempts it took, are what count.

# %%
if runs:
    table(runs, ["arm", "run", "attempt", "kept", "extra", "seconds"])
    kept = [r for r in runs if r["arm"] == "before" or r.get("kept")]
    for arm in ("before", "after"):
        rows = [r for r in kept if r["arm"] == arm]
        tries = [r for r in runs if r["arm"] == arm]
        print(f"{arm}: {sum(1 for r in rows if not r['extra'])} of {len(rows)} sent with each person once; "
              f"{len(tries)} drawings, {sum(r['seconds'] for r in tries)} s")
    with open(stamp / "runs.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, ["arm", "run", "attempt", "kept", "extra", "seconds", "prompt"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
else:
    print("Set MAKE = True in step 6 to draw.")

# %% [markdown]
# ## What to try next
#
# Redrawing fixes a picture after the fact and costs a minute each time. These aim to stop the copies
# from being drawn at all. Try one, run step 6 again, and compare:
#
# - **Fewer of her references.** Each reference is a whole picture of her, and the model may draw each
#   one as its own woman. Several flagged pictures wear the outfit of one particular reference. Try
#   `references = references[:1]` with `image_prompt(pick["prompt"], 1, with_photo, bool(yours))`.
# - **Her face, not her whole picture.** Crop her references to the face and hair (the box from
#   `faces.read`, made larger), so there is no body or outfit to copy.
# - **Say how many people.** Put "Exactly one woman" or "exactly two people: her and you" first in the
#   instruction, rather than only "each person once" at the end.
# - **Remove the copy instead of redrawing.** When one copy comes out, cover its box and have the image
#   model fill it in with the background (an edit with the picture itself as `<image1>`).
