# Luna Socia

![Docker required](https://img.shields.io/badge/Docker-required-2496ED?logo=docker&logoColor=white)
![Docker Compose v2](https://img.shields.io/badge/Docker_Compose-v2-2496ED?logo=docker&logoColor=white)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Luna Sentia required](https://img.shields.io/badge/Luna_Sentia-required-111111?logo=ollama&logoColor=white)
![PostgreSQL in Luna Sentia](https://img.shields.io/badge/PostgreSQL-in_Luna_Sentia-4169E1?logo=postgresql&logoColor=white)
![NVIDIA GPU required](https://img.shields.io/badge/NVIDIA_GPU-required-76B900?logo=nvidia&logoColor=white)
![Owner only](https://img.shields.io/badge/Access-owner_only-8A2BE2)
![Status: v3.0](https://img.shields.io/badge/Status-v3.0-2EA043)

<p align="center">
  <img src="ui/app/static/logo.png" alt="Luna Socia" width="160">
</p>

<p align="center">
  <a href="docs/assets/luna-socia-showcase.mp4"><img src="docs/assets/luna-socia-showcase.webp" alt="From Google sign-in through Luna Unia to creating a girlfriend in Luna Socia, chatting as a made-up user, her remembering his promise by herself, describing his latte art, naming who is who in a photo of the two of them, and carrying the promise into a new chat and her memory" width="900"></a>
</p>

<p align="center"><em>A made-up user and girlfriend: she remembers what matters by herself, sees the photos you send and knows whose faces are in them, carries what she remembers into a new chat, and shows it in her memory, where you can edit it. Select it for the sharper video.</em></p>

**Text, talk and share photos with the AI girlfriends you create, privately, on your own machine.** Each one has
her own name, face, way of texting, voice, and memory of you. She answers by text and aloud, sees the photos you send
and knows whose faces are in them, takes pictures of herself or steps into yours, and uses your other Luna apps for
you, from playing a song to dimming the lights.

## What it does

- **Girlfriends:** who she is, her pictures, how she texts (style, length, emoji, English, Hinglish or Hindi), and
  her voice, each changed later with "Edit her".
- **Her memory:** she remembers lasting facts about you by herself, reads only the ones your message is about, and
  lets weak details fade; import your ChatGPT or Claude history, and see and edit everything she remembers.
- **Photos and voice:** send text, voice messages, up to 3 photos or PDFs at once; she reads them, and replies aloud
  on the speaker you choose.
- **Pictures of her:** selfies, pictures of the two of you, or her stepped into your photo, drawn from her face.
- **Her phone:** she uses your Luna apps (Vibia, Lumia, Visia, Vita, Fiora, Lexia, Scientia, Sentia) through their MCP tools,
  as you, once you connect them.
- **Private:** the owner only. Pictures and documents can be kept among your hidden items in Visia and Lexia.

The models run on [Luna Sentia](https://github.com/pranjallk1995/Luna_Sentia) and on your NVIDIA GPU: an uncensored
Qwen3 8B for chat, Qwen3-VL 8B for photos, Qwen-Image for pictures, Whisper and Kokoro for voice, InsightFace for
faces. Every model, and what to check before changing one, is in [Architecture](https://github.com/pranjallk1995/Luna_Socia/wiki/Architecture#models).

## Quickstart

Socia runs on [Luna Sentia](https://github.com/pranjallk1995/Luna_Sentia), which provides its database, models and
sign-in. On one machine you need no `.env`:

```sh
git clone https://github.com/pranjallk1995/Luna_Sentia.git
git clone https://github.com/pranjallk1995/Luna_Socia.git
./Luna_Sentia/luna.sh start socia
```

The first start downloads the models, which takes a while. Open <http://localhost:18503>, sign in as Sentia's owner,
and create a girlfriend. Before giving Socia a public address, see
[Getting started](https://github.com/pranjallk1995/Luna_Socia/wiki/Getting-Started#settings-and-a-public-address).

## Documentation

The [wiki](https://github.com/pranjallk1995/Luna_Socia/wiki) has the full reference:

| Page | What's in it |
| --- | --- |
| [Home](https://github.com/pranjallk1995/Luna_Socia/wiki) | Girlfriends, you, her memory, the chat, and her phone, in detail |
| [Getting started](https://github.com/pranjallk1995/Luna_Socia/wiki/Getting-Started) | Setup, `.env`, a public address, releases |
| [Architecture](https://github.com/pranjallk1995/Luna_Socia/wiki/Architecture) | The Luna ecosystem, the models, how a turn works, data model, database diagram |
| [Development](https://github.com/pranjallk1995/Luna_Socia/wiki/Development) | Changing a model, notebooks, tests |

## Releases and development

Releases are on the [Releases page](https://github.com/pranjallk1995/Luna_Socia/releases). To update: `git pull`, then
`./Luna_Sentia/luna.sh start socia`. To run your local code and reload it as you edit:
`./Luna_Sentia/luna.sh start --build --watch socia`.
