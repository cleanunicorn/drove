# Clef-2 decisions

[Docs](./README.md) / Clef-2

Use `POST /v1/systemone` to score typed questions about text or JSON. Clef-2
returns probabilities for the allowed answers. It appears in `drove models list`
as a decision model and is excluded from chat and coding-agent integrations.

## Install the runtime

The [NetProjects GGUF release](https://huggingface.co/netprojects/Clef-2-GGUF)
uses two programs. A patched llama-server produces token vectors and
`clef2` applies the joint classification head. Install these once on the
machine running Drove with Git, CMake, a C/C++ toolchain, Make or Ninja and uv.

```bash
drove runtime install clef --with-head --backend cpu
drove runtime doctor
```

For GPU compilation select a [supported backend](./runtimes.md). The managed
build uses llama.cpp b12974 with the NetProjects embedding patch. Drove sets
`CLEF2_EMBD_OUT_BASE=1` for the backbone. A stock binary may load the model
and then fail during inference with a tensor read error.

`--with-head` installs third-party Python code from NetProjects revision
`76d7a1c63a26bfe78631af11d55709f0b022d50d` and resolves its dependencies
with uv in a private package directory. The NumPy head imports MLX helpers,
so this includes CPU MLX on Linux. Run the install again when the head
revision or Python ABI changes. Runtime rollback switches the backbone only.

For a manual setup, put `clef2` on PATH and set `DROVE_CLEF_LLAMA_SERVER_BIN`
to a patched llama-server in the environment of the Drove service. In
`auto` mode this override takes precedence over the managed backbone. The
managed Python head takes precedence over PATH when present.

## Download and serve

```bash
drove models download netprojects/Clef-2-GGUF:Q4_K_XL --name clef-2
drove serve --host 127.0.0.1
```

This quantization needs about 39 GB of disk space. Leave additional memory
for inference. Drove downloads the selected GGUF, `joint_head.safetensors`,
`joint_head_config.json` and `tokenizer.json` and sets `backend = "clef"`.
For a compatible mirror use `--backend clef`. For an existing local GGUF,
place the three companion files beside it and run
`drove models config clef-2 backend clef` using its local model name.

From another terminal, try a decision request.

```bash
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "clef-2",
    "state": {"message": "I was charged twice for my order."},
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "What does the customer need?",
        "criteria": {"billing": "A payment fix", "shipping": "A delivery update"}
      }
    }
  }'
```

Look for probabilities for both billing and shipping. The runtime also
supports `noul` (yes/no) and `score` questions. Drove forwards the JSON and
the runtime's response unchanged. On the first request Drove waits for the
backbone and then the decision server. Both processes unload together on idle,
eviction or shutdown. If either exits, the next request after cleanup starts
a fresh pair.

## Tune GPU and CPU placement

After installing the runtime and model, preview the plan and then apply it.

```bash
drove tune clef-2
drove tune clef-2 --apply
```

`drove tune --all --apply` includes Clef. Host-wide `drove tune --apply`
alone does not tune individual models. Drove probes the selected Clef
backbone, so a CPU build on a GPU host still gets CPU settings. Select a
CUDA build first if you want to use an NVIDIA GPU.

```bash
drove runtime install clef --with-head --backend cuda
drove tune clef-2 --apply
```

With a visible GPU, applying the plan replaces a fixed sidecar layer count
with `fit = "on"`. The patched server chooses how many layers to offload
at each launch using the memory available then. The default `fit_target`
is 1536 MiB per device. Adjust it with
`drove models config clef-2 fit_target 2048`. The preview estimates the
weight split using current free memory minus the target. Context buffers,
the Python decision head and other allocations affect actual usage.
The target is a preference, not a hard cap. If the backbone exits with a
GPU allocation error before the decision head starts, Drove retries once
with zero GPU layers within the same startup timeout.

For manual placement, set `drove models config clef-2 n_gpu_layers 12`
or use `0` for CPU. A fixed layer count takes precedence over fitting.
The tuner respects a fixed count in `_global.toml`. Preview before applying
to see which per-model settings will change.

The Clef backend uses `ctx_size` (default 8192) and `n_gpu_layers` from the
model sidecar or `_global.toml`. Size the context for the entire encoded
request. Drove sets both batch sizes and the head's maximum length to this
value because the head needs all tokens in one batch. A large context can
increase memory use substantially. Chat tuning, prompt caching and
`extra_args` do not apply. If loading exceeds the startup deadline, adjust
`startup_timeout_seconds` in [configuration](./configuration.md).
