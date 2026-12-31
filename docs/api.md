# HTTP API

[Docs](./README.md) / HTTP API

The client base URL is `http://127.0.0.1:8080/v1` for a local proxy on its
default port. SDKs expect the `/v1` suffix; health and status routes live at the
server root. drove does not authenticate API keys. SDKs that require a key can
use any non-empty string, such as `drove`.

## Routes

| Method | Path | Purpose | Request |
| --- | --- | --- | --- |
| `GET` | `/health` | Check the proxy is responding | No body |
| `GET` | `/status` | Read server, process, model, request, token, and audio metrics | No body |
| `POST` | `/unload` | Unload one model or all loaded models from memory | Optional JSON with `model` and/or `force` |
| `GET` | `/v1/models` | List locally installed model IDs | No body |
| `POST` | `/v1/chat/completions` | Generate text, use tools, or send images via llama-server | JSON with `model` and `messages` |
| `POST` | `/v1/systemone` | Score [Clef-2 decisions](./clef.md) | JSON with `model`, `state` and `questions` |
| `POST` | `/v1/audio/transcriptions` | Transcribe an audio file | Multipart form with `model` and `file` |
| `POST` | `/v1/audio/speech` | Synthesize audio with a TTS engine | JSON with `model`, `input`, and optional speech fields |

Health, status, unloading, and model listing are handled by drove without
starting a backend. `POST /unload` accepts an empty body or a JSON object with
optional `model` (string) and `force` (boolean) fields, and returns
`{"unloaded": [...], "busy": [...], "not_loaded": [...]}` (HTTP `409` if any
target model is busy and `force` is not `true`). Other routes are proxied to
the selected backend; support depends on that backend's API. The table lists
the primary workflows, not every possible llama-server route.

## Model IDs and lifecycle

Use the exact name from `drove models list` or `GET /v1/models`:

```bash
curl --fail http://127.0.0.1:8080/v1/models
```

A model downloaded with `--name qwen` appears with `"id":"qwen"`. The inventory
includes unloaded models. A request naming one starts it if necessary, waits
for backend health, and then forwards the request. The first request may take
longer than later requests. See [Managing models](./models.md) for naming and
[Architecture](./architecture.md) for the lifecycle.

Each model-list entry retains the standard `id`, `object`, `created` and
`owned_by` fields and adds a `drove` object:

| Field | Meaning |
| --- | --- |
| `chat` | Whether the effective backend supports chat; `null` if its configuration could not be read |
| `loaded` | Whether this model is currently loaded |
| `size_bytes` | Total size on disk |
| `capabilities` | Inferred capability labels (`text`, `vision`, `tools`, `reasoning`), an empty list for non-chat models, or `null` when unavailable |
| `context_length` | Tokens one request can use. For a loaded GGUF on the current configuration, drove prefers the per-slot window reported by llama-server. Otherwise it uses `ctx_size` (or `-c` in `extra_args`) or the training context, accounting for parallel slots. Unknown sizes are `null`. |

When llama-server reports a window, drove includes it in the
`X-Drove-Context-Length` response header on `/v1/chat/completions`. This is the
limit for the backend serving that request, even if a configuration change is
pending a restart.

The inventory still includes speech models; the chat picker filters them using
this metadata. Listing does not start any backend. Older drove servers and
third-party endpoints may omit the `drove` object.

An explicit `model` takes precedence. For multipart requests, send it as a
text field. A file upload, even one with an empty filename, returns HTTP 400.
The model must be a string that follows the
[model naming rule](./models.md#download-and-name-a-model); any other value,
including an empty string, is rejected with HTTP 400 before drove looks for the
model; that includes JSON `null`. When the field is omitted, drove lazily starts the
configured `default_model`, if set; a missing configured model returns HTTP 404.
Without a default, drove falls back to a loaded model, or returns HTTP 400 if
none is loaded. See [Default model](./configuration.md#default-model), including
the speech JSON forwarding behavior.

## Request examples

- [First chat request with curl and Python](./getting-started.md#5-send-your-first-request).
- [Streaming text and image input](./text-and-vision.md).
- [Transcription with multipart uploads](./speech-to-text.md#transcribe).
- [Speech fields, voices, formats, and SDK examples](./text-to-speech.md#api-contract).

Chat streaming is passed through from llama-server. TTS workers finish
synthesis before returning audio; a streaming SDK response does not imply
incremental synthesis or speech SSE support.

## Timeouts

| Stage | Setting | Default |
| --- | --- | --- |
| Waiting for a backend to become healthy | `startup_timeout_seconds` | 300 seconds |
| Waiting for speech synthesis response headers | `speech_timeout_seconds` | 600 seconds |
| Waiting for other backend response headers | Proxy header timeout | 300 seconds |

After the backend sends headers, the proxy sets no deadline for reading
the response body. Set a client timeout that allows time for both a cold
start and inference. See
[Speech request timeout](./configuration.md#speech-request-timeout).

## Errors

| Status | Typical cause | Next check |
| --- | --- | --- |
| `400` | Invalid `model` value, no model specified with no default configured and none loaded, or invalid backend input | Send a model ID from `/v1/models` and validate the request fields |
| `404` | Requested model is not installed | Compare with `/v1/models` |
| `409` | `POST /unload` skipped one or more busy models | Wait for active requests to finish or retry with `{"force": true}` |
| `413` | Request body exceeds the proxy's 256 MiB limit or a lower backend limit | Reduce the request size and check the backend's upload limit |
| `500` | Invalid model config (`invalid model config for '<name>'`) or an unexpected startup error | Fix the model's `.toml` sidecar; details are in the server log |
| `502` | Proxy could not complete the backend connection or request | Inspect server logs and timeouts |
| `503` | Backend missing or not launchable, or it failed to start or become healthy (`Model '<name>' failed to start: <cause>. <next step>`) | Follow the next step in the message; unrecognized causes point to `drove doctor` and the server log |

Startup errors carry a short message naming the cause, when drove recognizes it,
and the next step. Backend output and exception details are written to the server
log only.

Backend error responses are also forwarded, so inspect the response body along
with the status. See [Troubleshooting](./troubleshooting.md) for concrete steps.

[Docs](./README.md) · [CLI](./cli.md) · [Configuration](./configuration.md)
