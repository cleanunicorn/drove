# Text-to-speech

[Docs](./README.md) / Text-to-speech

Drove integrates Cathy's local Kokoro, Qwen3-TTS, Chatterbox-Nano, and Fish
S1-mini engines, plus KittenTTS 2, behind the OpenAI speech API. Synthesis stays on your machine.
Download weights ahead of time with `drove models download`, just as for GGUF
and ONNX models. Engine dependencies are installed on first use.
Fish requires accepting its model license and authenticating Hugging Face
downloads, as in Cathy.

[Quick start](#quick-start) · [Examples](#examples) · [Lifecycle](#registration-and-lifecycle) ·
[API fields](#api-contract) · [Voices](#voices) · [KittenTTS 2](#kittentts-2)

## Quick start

[Install drove](./getting-started.md#1-install) and run `drove init` if you have
not already. Text-to-speech does not require llama-server or the ASR extra.

Install `uv` (it must be on `PATH` for the server) and `espeak-ng`, plus `ffmpeg`
for compressed audio and speed conversion. Qwen also requires the `sox` system
package. No drove extra is needed — engine dependencies live in their own
environments.

```bash
# First start installs the engine environment; give it time (see below)
drove config startup_timeout_seconds 1800
drove models download hexgrad/Kokoro-82M --name kokoro
drove serve --host 127.0.0.1
```

Leave the server running. In another terminal:

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello from Drove.","voice":"alloy","response_format":"wav"}' \
  --output speech.wav
```

Install `openai` in your client environment. The official client uses the same
base URL as chat and transcription:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
with client.audio.speech.with_streaming_response.create(
    model="kokoro",
    input="Hello from Drove.",
    voice="alloy",
    response_format="mp3",
) as response:
    response.stream_to_file("speech.mp3")
```

Synthesis completes before audio is sent. Streaming clients can consume that
binary response; incremental synthesis and SSE events are not implemented.

## Examples

All examples assume `drove serve` on the default port and the models
downloaded in [Registration and lifecycle](#registration-and-lifecycle).

### Pick a voice and speed

```bash
# Kokoro preset, 20% faster (Kokoro changes speed natively, no ffmpeg needed)
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Faster, please.","voice":"bm_george","speed":1.2,"response_format":"wav"}' \
  --output george.wav

# Kokoro weighted blend of two voices
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Two voices, one speaker.","voice":"af_heart:2,af_bella:1","response_format":"wav"}' \
  --output blend.wav

# Qwen3-TTS named speaker
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-tts","input":"Hello, I am Vivian.","voice":"Vivian","response_format":"flac"}' \
  --output vivian.flac
```

### Play audio without saving a file

Raw PCM is mono, signed 16-bit little-endian at 24 kHz:

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Straight to the speakers.","voice":"female","response_format":"pcm"}' \
  | aplay -q -f S16_LE -r 24000 -c 1        # or: ffplay -nodisp -autoexit -f s16le -ar 24000 -ch_layout mono -
```

### Python, without streaming

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="drove")

audio = client.audio.speech.create(
    model="kokoro",
    input="Read the whole thing, then hand it back.",
    voice="af_heart",
    response_format="wav",
)
Path("speech.wav").write_bytes(audio.content)
```

### JavaScript / TypeScript

```js
import fs from "node:fs";
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "drove" });

const audio = await client.audio.speech.create({
  model: "kokoro",
  input: "Hello from Node.",
  voice: "am_michael",
  response_format: "mp3",
});
fs.writeFileSync("node.mp3", Buffer.from(await audio.arrayBuffer()));
```

### Clone a voice with Chatterbox or Fish

Cloning engines speak with the reference voice chosen at registration. Clients
then send `voice: "alloy"` (the registered default):

```bash
drove models add-tts narrator --engine chatterbox --voice /home/me/voices/narrator.wav

# Fish also needs the transcript of the clip next to it: narrator.txt
drove models add-tts narrator-fish --engine fish --voice /home/me/voices/narrator.wav
```

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"narrator","input":"Chapter one.","voice":"alloy","response_format":"mp3"}' \
  --output chapter1.mp3
```

For a downloaded model, set the reference with
`drove models config chatterbox tts_voice /home/me/voices/narrator.wav`.

### Errors

Invalid requests return OpenAI-style JSON with HTTP 400:

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hi","voice":"alloy","stream_format":"sse"}'
```

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": null}}
```

## Registration and lifecycle

The regular download command recognizes these repositories automatically:

```bash
drove models download hexgrad/Kokoro-82M --name kokoro
drove models download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --name qwen-tts
drove models download ResembleAI/chatterbox-nano --name chatterbox
drove models download fishaudio/s1-mini --name fish
drove models download KittenML/kitten-tts-2 --name kitten
```

The standard confirmation, progress display, resume behavior, and `--yes`
option apply. Complete files are skipped on subsequent runs. TTS quantization
tags are not supported; use `--tts-engine kokoro|qwen|chatterbox|fish|kitten` for an
otherwise compatible repository that is not in the automatic detection table.

Downloads keep the repository's directory structure, including voice packs and
nested tokenizer files. A `model.tts` entry and a normal `model.toml` sidecar
configure the engine and `tts_model_dir = "."`. Workers load the downloaded
checkpoints and Kokoro voices directly from this directory. `models list`,
`info`, `config`, `delete`, repository aliases, and `/v1/models` work normally.
Deleting a downloaded model removes its managed files. Speech models are
excluded from chat-agent integrations.

You can also use `drove models add-tts NAME --engine ENGINE` to register an
engine whose weights download automatically into the shared Hugging Face
cache on first use. Deleting such a registration preserves the shared caches.
`--voice` and `--device` set its startup defaults. For downloaded models, use
`drove models config NAME tts_voice female` and
`drove models config NAME tts_device cpu` (or `auto`, `cuda`, `mps`). `auto`
uses CUDA when available, otherwise CPU.

Omitting `--voice` or `--device` preserves inheritance from global model settings;
without a global setting, the worker defaults to `female` and `auto`. Explicit
registration options are saved as per-model overrides.

Chatterbox and Fish's generated male/female reference clips use a separate
Kokoro model and may download those auxiliary weights on first use. Configure
a local reference WAV with `tts_voice /absolute/path/to/reference.wav` to avoid
that step. Dependency installation and auxiliary engine assets are separate
from downloading the primary model weights.

Drove starts the worker on the first request and applies its existing health
checks, concurrent request claims, idle shutdown, model-count limit, and LRU
eviction. Prompt/KV caches do not apply to speech models. Memory budgeting uses
estimated reservations for loaded engines: 3 GiB for Kokoro, 4 GiB for
Qwen/Chatterbox, 6 GiB for Kitten, and 8 GiB for Fish. Set `tts_memory_mb` for your hardware;
these are estimates rather than hard allocation limits.

Cathy's PyTorch cap requires Python 3.12; Drove continues to use Python 3.14.
`uv` builds separate cached environments from the bundled engine requirement
files, retaining Cathy's PyTorch caps and optional-engine git pins. No
separate Cathy installation is needed. First-use dependency and model downloads
can exceed Drove's default 300-second startup timeout. Increase
`startup_timeout_seconds` in global configuration before first use, for example
to `1800`. Later starts reuse the caches.

Speech responses are buffered until synthesis finishes. The proxy allows
`600` seconds for speech synthesis by default, separately from worker startup.
For longer CPU jobs, increase it with `drove config speech_timeout_seconds 3600`
and increase your client's request timeout as needed. Internal text chunking
does not send partial responses or reset this wait.

## API contract

`POST /v1/audio/speech` accepts JSON:

| Field | Behavior |
| --- | --- |
| `model` | Required registration name from `/v1/models`. |
| `input` | Required nonblank text, up to 4096 characters. |
| `voice` | Required engine voice, alias, or `alloy` for the registered default. |
| `response_format` | `mp3` (default), `opus`, `aac`, `flac`, `wav`, or `pcm`. |
| `speed` | 0.25–4.0, default 1.0. Native for Kokoro; ffmpeg conversion for other engines. |
| `instructions` | Nonempty instructions return 400 because the engines do not implement them. |
| `stream_format` | `audio` (default); SSE returns 400. |

Responses are binary audio with the matching content type. PCM is mono,
signed 16-bit little-endian at 24 kHz; WAV keeps the engine sample rate.
WAV at normal speed needs no ffmpeg; Kokoro's native speed also works without
it. Invalid requests and synthesis failures return OpenAI-style JSON errors.

## Voices

Kokoro presets include `af_heart`, `af_bella`, `af_nicole`, `am_michael`,
`am_fenrir`, `bf_emma`, `bm_george`, and `bm_fable`, plus Cathy's international
presets. Aliases include `male`, `female`, `british-male`, and `british-female`.
Weighted blends work, e.g. `af_heart:2,af_bella:1`. A Kokoro worker uses the
language of its default voice. Register a separate model for another language
or prefix:

```bash
drove models add-tts kokoro-british --engine kokoro --voice british-male
drove models add-tts kokoro-french --engine kokoro --voice ff_siwis
```

Qwen supports `Ryan`, `Aiden`, `Eric`, `Dylan`, `Uncle_Fu`, `Vivian`, `Serena`,
`Ono_Anna`, and `Sohee`. `male` and `female` select Ryan and Vivian.
OpenAI voice names such as `alloy`, `onyx`, and `nova` are aliases for local
voices; they do not reproduce OpenAI's voices.

Chatterbox/Fish use the registered reference voice. Use a trusted absolute WAV
path with `--voice /path/to/reference.wav`, or Cathy's male/female presets,
then send `voice="alloy"`. API callers cannot select arbitrary reference files
on the server.

For Fish, a custom reference WAV also requires a UTF-8 transcript alongside it
with the same stem, such as `reference.wav` and `reference.txt`. The text must
match the words spoken in the recording; missing or empty transcripts prevent
startup. Generated preset references supply their transcript automatically.

Kokoro accepts voices available in the downloaded model's `voices/` directory
or its Hugging Face repository, including presets beyond the curated list above.
Global model settings in `_global.toml` apply to TTS, with per-model sidecars
taking precedence, including device selection and memory reservations.

Sidecar example:

```toml
backend = "tts"
tts_engine = "kokoro"
tts_model_dir = "."  # set automatically by models download
tts_voice = "female"
tts_device = "auto"
# tts_language = "English"      # Qwen language
# tts_max_chunk_chars = 400     # >= 150, with Cathy's CUDA OOM recovery
# tts_memory_mb = 3072
```

Cathy's ebook parsing, chapter/checkpoint handling, and audiobook CLI remain
separate. The integrated engine source retains its MIT license in
`src/drove/workers/tts_runtime/CATHY-LICENSE`.

## KittenTTS 2

Powered by KittenML. Drove uses the `kittenml==0.9.6` Python/PyTorch backend
in an isolated Python 3.12 environment. A dedicated GPU is optional:

```bash
drove config startup_timeout_seconds 1800
drove models download KittenML/kitten-tts-2 --name kitten
drove models config kitten tts_device cpu
drove serve
```

```bash
curl http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten","input":"[joyful] We won <laugh> I can (((hardly))) believe it!","voice":"Kiki","response_format":"wav"}' \
  --output kitten.wav
```

`alloy` selects the configured default (`female` → `Bella`); `male` selects
`Bruno`. Built-in names such as `Luna`, `WeatherPresenterCheerful`, `German`,
`SpanishAbuela`, and `JapaneseTrainConductor` select voices directly. The
current model's `voices/voices.json` lists available names and transcripts;
voices determine the accent/language, rather than `tts_language` (Qwen only).
The model card currently lists named voices in 16 languages. Drove passes
Unicode text unchanged and defaults `tts_normalize` to false so the upstream
English normalizer cannot rewrite non-English dates and numbers. For English
number/currency expansion, set `drove models config kitten tts_normalize true`.

Expression markup in `input` reaches the model unchanged: one leading emotion
(`[angry]`, `[contemplative]`, `[excited]`, `[joyful]`, `[mundane]`, `[nervous]`,
`[sad]`, `[stern]`, `[surprised]`, `[tender]`), inline events (`<gasp>`,
`<giggle>`, `<growl>`, `<gulp>`, `<laugh>`, `<pause>`, `<scoff>`, `<sigh>`,
`<sob>`, `<um>`), and `(((emphasis)))`. These controls are beta and do not
promise a particular delivery. Set `tts_preset` to `expressive` for more
variation or `stable` (default) for stability. Unrecognized tags may be spoken.
Free-form API `instructions` remain unsupported. Kitten handles sentence
chunking internally; `tts_max_chunk_chars` overrides its native chunk target.
Responses are buffered and speeds other than 1 require ffmpeg.

For cloning, choose a trusted local WAV (5–30 seconds of one speaker) in the
sidecar and supply a UTF-8 transcript with the same stem, e.g. `speaker.txt`:

```bash
drove models config kitten tts_voice /home/me/voices/speaker.wav
# speaker.txt contains the words actually spoken in speaker.wav
```

Clients then send `voice: "alloy"`. Drove requires the transcript rather than
implicitly downloading/running Whisper; missing or empty transcripts prevent
startup. Requests cannot choose arbitrary reference paths or switch to a
built-in voice while a cloned reference is configured. Register a separate
model to use built-in voices at the same time.

### CPU, memory, and downloads

The Python backend works on CPU, but upstream's real-time CPU claim concerns
its separate optimized C++ runtime. Drove does not integrate that runtime or
the MLX/vLLM backends, and does not promise real-time CPU synthesis. Latency
depends on processor, thread count, text length, and reference voice; initial
startup includes dependency downloads, unpacking weights, and codec loading.
Plan for at least about **6 GiB of available RAM** per worker (upstream
Python guidance), with additional headroom for startup and concurrent system
work. Packed storage is unpacked to bf16 in memory. Drove reserves 6144 MiB
for eviction decisions; `tts_memory_mb` adjusts this estimate and is not a
hard memory limit.

A CPU smoke run on 2026-10-24 used Linux x86_64 on an AMD EPYC 9V74
virtual machine (5 visible vCPUs), four PyTorch threads, PyTorch 2.8.0+cpu,
`kittenml` 0.9.6, packed weights, and the default decoder:

| Request | Generated audio | Synthesis time | Wall time / audio time |
| --- | --- | --- | --- |
| English, Bella: “Hello from Drove.” | 2.08 s | 17.23 s | 8.29× |
| German: “Guten Morgen.” | 1.32 s | 11.54 s | 8.75× |
| Kiki with emotion/event/emphasis markup | 2.44 s | 18.35 s | 7.52× |

Peak process RSS was **5865 MiB (5.73 GiB)** across these requests and a
cloning request using a built-in recording plus its transcript. Model loading
took 33.73 seconds, including first-use codec setup; these timings exclude
primary model and Python dependency downloads. These are short smoke samples,
not a throughput or speech-quality guarantee; longer inputs and other CPUs may
need more memory or time. All four flows returned valid 24 kHz WAV through
the speech worker API without a GPU. A separate run through the Drove proxy
confirmed lazy worker startup, a successful speech response, and automatic
worker shutdown after the configured idle timeout.

The model download keeps the default packed language model (about 954 MB),
speaker weights, tokenizer files, built-in WAV/NPZ references, and license
files. It excludes full/emb4 weights, optional decoders, and C++ bundles.
The pinned runtime also downloads ResembleAI's Chatterbox S3 codec weights
into the shared Hugging Face cache on first startup. Downloading the primary
model alone does not make the first startup offline-ready. Dependency and
auxiliary codec caches remain after deleting the registered model.

### License

The **weights** use the
[Stellon Labs Community License](https://huggingface.co/KittenML/kitten-tts-2/blob/main/LICENSE.md),
not the Python package's Apache 2.0 license. Research and non-commercial use
are allowed under its terms. Commercial use requires registration with
Stellon Labs; the commercial grant terminates above USD $1 million annual
revenue or total cumulative funding, including affiliates, and requires a
separate license. Distribution or products/services using the model require
providing the agreement, retaining its prescribed Notice text, and displaying
“Powered by KittenML”; consult the full agreement for all restrictions.
Drove preserves the model's `LICENSE.md` and `speaker/LICENSE` on download.
The speaker embedding model has separate MIT terms, and auxiliary codec
assets have their own upstream terms. The code license does not grant rights
to all model weights.

## Engine dependencies

TTS workers run under Python 3.12 using `uv run --no-project
--with-requirements <engine>.txt`. These environments are independent of
drove's `uv.lock`. Requirements include ranges, exact versions, wheel URLs,
and git commits; they are not complete per-engine locks. On a cold cache, uv
resolves the ranges again, so installed versions may differ over time.

Complete engine locks need validation with the corresponding engine and its
PyTorch/device combination. Until those environments are validated, the
requirements retain their existing compatibility ranges and upstream pins.

[Docs](./README.md) · [CLI](./cli.md) · [Configuration](./configuration.md) · [Troubleshooting](./troubleshooting.md)
