# Local LLM — Qwen3.8-Flash-Next on AMD Strix Halo

Self-hosted inference for this workstation. The primary path is
**[Halogen Flash Server](https://github.com/peonist-ai/halogen-flash-server)**
running **Qwen3.8-Flash-Next**, an engine whose kernels are written for this
exact GPU and this one model family. A Vulkan **llama.cpp** build is kept
beside it for arbitrary GGUF models.

## Hardware

| Component | Detail |
|-----------|--------|
| CPU | AMD Ryzen AI MAX+ 395 (Strix Halo), 16 cores / 32 threads |
| GPU | Radeon 8060S iGPU, **gfx1151**, RDNA 3.5 |
| Memory | **128 GB** unified LPDDR5-8533, 8 channels (~256 GB/s) |
| NPU | AMD XDNA2 (`amdxdna` loaded, `/dev/accel/accel0`) |
| OS | Fedora 45 Workstation, kernel 7.2.11, SELinux enforcing |
| GPU firmware | MEC `0x24` (the 2026 `linux-firmware`; needed, see below) |

This machine is **unified memory, not discrete VRAM**. There is no dedicated
graphics card: the GPU and the CPU share the same LPDDR5. That inverts the
usual tuning advice, and it is the single most important thing about this box.

> **Previous hardware.** This repo used to target a discrete Radeon AI Pro
> R9700 (32 GB, gfx1201). The `run_qwen27b_*.sh` and `run_server.sh` scripts
> and `systemd/llama-server-qwen27b.service` are from that machine: they
> hardcode `/home/ugur/localllm` and a 32 GB VRAM budget, and they are **not
> correct here**. Kept for reference only.

## Current state — this box (Strix Halo)

Verified 2026-12-05. Everything below is on the Halo, not the old R9700.

- **Halogen Flash Server is running**: `halogen-flash-server.service`
  (user systemd, enabled, no restarts since 2026-12-04), podman container
  `halogen-flash`, image `0.21.0`. `/v1/models` on **:8731** returns exactly
  one model: `halogen-qwen3.8-flash-next` — 262,144 ctx, 65,536 max output
  tokens, text + image input.
- **GGUF models for llama.cpp** live in `/home/ugur/localllm/models` on this
  box (the path is reused from the old scripts; the files below are Halo
  downloads):
  | File | Size | Source |
  |------|------|--------|
  | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | 33.7 GiB | `unsloth/Qwen4-35B-A3B-GGUF` |
  | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 1.9 GiB | draft head, shared across quants |
- With Halogen loaded (~90 GiB resident), ~82 GiB of the 124 GiB stays free,
  so the 33.7 GiB Q4_K_XL GGUF can run in llama.cpp alongside it with modest
  context.
- Vulkan `llama-server` is built at `llama.cpp/build_vulkan/bin/llama-server`.

## ⚠ BIOS: set the UMA frame buffer to its minimum

**Do this first; nothing else works without it.**

Most engines on AMD hardware want as much dedicated VRAM as the firmware will
give. Halogen wants the opposite — it wants host RAM, and reaches the memory
through GTT.

On this board the carve-out defaults to a value that reserves **64.77 GiB** for
the GPU, which the firmware memory map marks `device reserved` rather than
System RAM. The OS then sees only 62 GiB of the installed 128 GB, and the
62 GiB checkpoint cannot load.

```
Advanced / AMD CBS → NBIO → GFX → UMA Frame Buffer Size
  (may be called "Dedicated Graphics Memory" or "VRAM")
    → set to the MINIMUM explicit value (e.g. 512 MB), NOT Auto
```

Reboot, then confirm the OS can see the whole machine:

```bash
grep MemTotal /proc/meminfo     # want ~125 GiB, not ~62 GiB
```

`run_halogen_flash.sh` refuses to start while the carve-out is in the way and
prints these instructions, so it is safe to just run it and see.

## Quick Start

```bash
# 1. fetch the weights (~112 GiB, resumable)
hf download peonist-ai/halogen-qwen3.8-flash-next \
  qwen38-flash-next-v2.hgn qwen38-flash-next-ngram.hgn \
  qwen38-flash-next-drafter-r2-ht4.hgn qwen38-flash-next-vision.hgn tokenizer/ \
  --local-dir ~/halogen-models

# Name the files positionally, as above. Do NOT reach for `--include` with a
# list of names: it takes ONE pattern per occurrence, so the extra names
# become positional filenames, `--include` is then ignored with only a
# warning, and the file named right after it is the one silently skipped.
# Verify any change with --dry-run first; the set should be 10 files / 120 GB.

# 2. pull the engine
podman pull ghcr.io/peonist-ai/halogen-flash-server:0.21.0

# 3. preflight without starting anything
./run_halogen_flash.sh --dry-run

# 4. serve
./run_halogen_flash.sh
```

The server listens on **:8731** and speaks both the OpenAI and the Anthropic
Messages APIs on that one port.

## The weights

`.hgn` is Halogen's own format. **These files will not load in llama.cpp,
vLLM or transformers**, and llama.cpp GGUFs do not load in Halogen either
(except via its own "bring your own GGUF" path).

| File | Size | Needed? |
|------|------|---------|
| `qwen38-flash-next-v2.hgn` | 62.1 GiB | yes — the checkpoint, ~62 GiB resident |
| `qwen38-flash-next-ngram.hgn` | 47.7 GiB | yes — its lookup table, memory-mapped |
| `qwen38-flash-next-drafter-r2-ht4.hgn` | 1.39 GiB | for 0.20.7+; drafting is a pure speed win |
| `qwen38-flash-next-vision.hgn` | 0.84 GiB | yes here — image input is on (see below) |
| `tokenizer/` | small | yes |

The upstream repo also holds `w4b` (0.14's 115 GiB checkpoint), `ht43` (a
smaller opt-in checkpoint) and `mtp`, totalling **289 GiB**. Do not clone it
wholesale — use `--include` as above.

Model is 179.55B parameters at 4.16 bpw across trunk, experts and draft head
(5.25 bpw counting the FP8 n-gram table).

## Performance

Measured on this machine, image 0.21.0 via `run_halogen_flash.sh` defaults
(`KV_SLOTS=16`), greedy at temperature 0, over HTTP. Upstream's own figures
are from 0.20.7 at its defaults on a 128 GB box, for comparison.

| | measured here | upstream |
|---|---|---|
| decode, writing code | **88.4 tok/s** (1,200 tokens) | 100 tok/s |
| prefill, 30,436-token prompt | **1,882 tok/s** | 1,876 @ 32,768 |
| prefill, 121,547-token prompt | **2,191 tok/s** | 1,796 @ 131,072 |
| cold start to listening | **24 s** | — |

Prefill does not decay with depth here — 121k ran *faster* per token than
30k, as fixed overhead amortises. Prefill was measured with unique
pseudo-random prompts so the prompt cache could not serve them.

Decode came in below upstream's 100 tok/s. The likely cause is this repo's
`HALOGEN_KV_SLOTS=16` rather than the image's default of 4: upstream tunes
concurrency mode for total throughput across streams, which is not the same
as single-stream latency. If this box is mostly one agent at a time, try
`HALOGEN_KV_SLOTS=4` and re-measure.

### Memory footprint when loaded

The engine reports its own arithmetic at startup:

```
62.9 GiB  weights locked in RAM (0.8 of it the vision tower)
14.4 GiB  KV pool, 524,288 positions
13.1 GiB  working memory
--------
90.4 GiB  total, leaving 29.7 GiB for everything else
```

Note that `free -h` and `MemAvailable` will overstate what is available by
about 62 GiB: the kernel counts the server's locked weights as reclaimable
file cache, and they cannot be reclaimed. GTT use sits at ~28 GiB, VRAM at
~1 GiB — the carve-out is minimal and the pool lives in GTT, as intended.

Prefill barely decays with depth: 131k runs at 96% of the 32k rate. At
temperature 0 the output is byte-identical to serial greedy decode —
speculation here is a speed optimisation, not a quality trade.

## Tuning

`run_halogen_flash.sh` spells out the image's defaults as overridable
variables. The memory knob is the **KV pool**, not the slot count.

| Variable | Default here | Effect |
|----------|--------------|--------|
| `HALOGEN_KV_POOL_POSITIONS` | 524288 | **the memory knob** — 14.4 GiB at this value, measured here |
| `HALOGEN_KV_SLOTS` | 16 | conversations generating at once; ~60 MB each |
| `HALOGEN_CTX` | 262144 | ceiling on a single request |
| `HALOGEN_MAX_TOK` | 32768 | prefill call size; halving gives back ~4.4 GiB for ~8% prefill |
| `HALOGEN_VISION_TOWER` | 1 | image input; needs the vision file, costs 0.84 GiB |
| `HALOGEN_PROMPT_CACHE` | 2 | session prefix reuse |

If a start dies with `dmalloc: FAILED requesting ... (out of memory)`, lower
`HALOGEN_KV_POOL_POSITIONS` to `262144` (~20 GiB) first — raising or lowering
`HALOGEN_KV_SLOTS` will not fix it.

## Image input (vision)

**On and verified on this box, 2026-12-08.** The tower is part of the default
start: `run_halogen_flash.sh` passes `HALOGEN_VISION_TOWER=1` whenever
`qwen38-flash-next-vision.hgn` is present, and prints `vision` in its plan.
Confirm against the running server rather than the flag:

```bash
curl -s localhost:8731/health | python3 -m json.tool | grep -A8 '"vision"'
```

```json
"vision": {
    "enabled": true,
    "endpoints": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
    "input": "data: URL or bare base64 in an image content part; http(s) URLs are refused",
    "max_pixels": 3686400,
    "size_multiple": 32
}
```

`/v1/models` advertises it too, as
`architecture.input_modalities: ["text", "image"]` — which is what lets a
client auto-detect the capability.

### What holds in practice

Measured here with 0.21.0, sending PNGs as base64:

| | |
|---|---|
| both API shapes work | Anthropic `image` + `source.base64`, OpenAI `image_url` with a `data:` URL |
| a 1920×1080 screenshot | **2,106 input tokens** including the prompt; prefill 1,714 tok/s, decode 51 tok/s |
| small OCR task | text in a dark-theme terminal screenshot transcribed verbatim |
| over the pixel cap | 2400×2000 (4.8 MP, above the 3.69 MP cap) is **accepted and downscaled**, not refused |
| `http(s)://` image URLs | refused — fetch the bytes yourself and inline them |
| `count_tokens` | prices images correctly before you send them |

An image costs roughly 1 token per 1,000 pixels, so a full-screen grab is
~2k tokens: cheap against a 262k window, but a long thread of screenshots
adds up faster than text does.

### Sending one by hand

```bash
B64=$(base64 -w0 shot.png)
python3 -c "
import json,sys
json.dump({'model':'halogen-qwen3.8-flash-next','max_tokens':300,'temperature':0,
  'messages':[{'role':'user','content':[
    {'type':'image','source':{'type':'base64','media_type':'image/png','data':sys.argv[1]}},
    {'type':'text','text':'What is in this image?'}]}]}, open('req.json','w'))" "$B64"

curl -s localhost:8731/v1/messages -H 'content-type: application/json' \
  -H 'x-api-key: local' -H 'anthropic-version: 2023-06-01' --data-binary @req.json
```

### Clients

- **Claude Code** (`claude-local`) needs no configuration — it sends pasted
  and dragged-in images as base64 `image` blocks on `/v1/messages`, which is
  exactly what the server accepts. Verified end to end here.
- **Kilo / OpenCode** will not offer image attachment unless the model entry
  declares it; a manually-declared provider gets no capability
  auto-detection. See the snippet under "Client integration" below.

## Fedora notes

- **SELinux.** Fedora does not let a container map `/dev/kfd` unless
  `container_use_devices` is on. The run script passes `--ipc=host`, which
  makes Podman run the container as `spc_t` rather than `container_t`, so the
  boolean can stay off. If you remove `--ipc=host`, run
  `sudo setsebool -P container_use_devices true` instead.
- **GPU firmware.** Pre-2026 firmware fails with
  `HSA_STATUS_ERROR_INVALID_DISPATCH_PARAMETERS` on short prompts and images.
  This box reports MEC `0x24`, which is fixed. Check with
  `cat /sys/class/drm/card*/device/fw_version/mec_fw_version`.
- **Stuck at `reserving the KV pool`.** GTT left allocated by a dead GPU
  process. Reboot; removing containers does not clear it. Verify with
  `fuser -v /dev/kfd` and `cat /sys/class/drm/card*/device/mem_info_gtt_used`.

## Systemd

```bash
install -Dm644 systemd/halogen-flash-server.service \
  ~/.config/systemd/user/halogen-flash-server.service
systemctl --user daemon-reload
systemctl --user enable --now halogen-flash-server

# so it starts without an active login session
sudo loginctl enable-linger ugur

journalctl --user -u halogen-flash-server -f
```

## Client integration

### Claude Code

Halogen serves the Anthropic Messages API at `/v1/messages`, so Claude Code
talks to it directly — no proxy or shim.

Use the `claude-local` wrapper in this repo, symlinked into `~/.local/bin`:

```bash
claude-local              # interactive session on the local model
claude-local -p "..."     # one-shot prompt
claude-local --health     # check the server, print /health, exit
```

**Plain `claude` is deliberately left alone** and still goes to the Anthropic
API, so the two sit side by side and there is no global state to undo. The
wrapper checks the server first and, if nothing answers on :8731, says how to
start it rather than failing inside the client.

Equivalent by hand:

```bash
export ANTHROPIC_BASE_URL=http://localhost:8731
export ANTHROPIC_API_KEY=local             # any value; the server ignores it
                                           # unless started with HALOGEN_API_KEY
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=32000 # keep under the 65536 cap
claude
```

Expect one warning on every start: `claude.ai connectors are disabled because
ANTHROPIC_API_KEY ... takes precedence over your claude.ai login`. That is
inherent to pointing the client at a non-Anthropic base URL, and is harmless
here.

Anthropic's server-side tools (web search, code execution) are dropped with a
log line; your own tools work. PDF document blocks return 400.

Verified on this box: streamed replies carry the correct event sequence
(`message_start` → `content_block_start` → `content_block_delta` →
`content_block_stop` → `message_delta` → `message_stop`), a tool call comes
back as a proper `tool_use` block with `stop_reason: "tool_use"`, and
`/v1/messages/count_tokens` answers. First token in 0.43 s on a short
prompt.

### Kilo / OpenCode

`~/.config/kilo/kilo.jsonc` and `~/.config/opencode/opencode.json` use the
OpenAI-compatible endpoint:

```jsonc
{
  "model": "local-halogen/halogen-qwen3.8-flash-next",
  "provider": {
    "local-halogen": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Halogen Flash (Qwen3.8-Flash-Next)",
      "options": { "baseURL": "http://localhost:8731/v1" },
      "models": {
        "halogen-qwen3.8-flash-next": {
          "name": "Qwen3.8-Flash-Next (local, Strix Halo)",
          "tool_call": true,
          "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 262144, "output": 32000 }
        }
      }
    }
  }
}
```

Two of those keys matter and are easy to get wrong:

- **`attachment: true`** is what enables image attachment in the client. A
  provider declared by hand gets no capability probe, so without this the
  server accepts images the client will never offer to send. `modalities`
  records the same thing in the form the config schema uses for auto-detected
  providers.
- **`tool_call`**, not `tools`. The model object is `additionalProperties:
  false` in `https://opencode.ai/config.json`, so a stray `tools: true` is
  not a tool-calling switch — it is an unknown key.

## llama.cpp (secondary, for GGUF models)

Kept for models Halogen does not serve. Built against upstream master with
the Vulkan backend — on gfx1151, RADV is the stable choice and holds up far
better than ROCm at long context. Current GGUF weights for it are listed
under "Current state" above.

```bash
bash build_vulkan.sh                        # -> llama.cpp/build_vulkan/bin/llama-server
llama.cpp/build_vulkan/bin/llama-bench -m <model.gguf>
```

Vulkan exposes the iGPU as device 0 and a `llvmpipe` software device as 1, so
pin it:

```bash
export GGML_VK_DEVICE=0
export AMD_VULKAN_ICD=RADV
```

Build dependencies on Fedora (the SPIR-V ones are easy to miss — cmake fails
at configure time without them):

```bash
sudo dnf install gcc gcc-c++ cmake ninja-build libcurl-devel \
  vulkan-tools vulkan-headers vulkan-loader-devel \
  glslc glslang spirv-headers-devel spirv-tools-devel
```

Note that the two memory settings pull against each other: the minimum
carve-out that Halogen needs leaves llama.cpp reaching memory through GTT
rather than a large device-local heap. For big GGUFs, raise it with
`amdgpu.gttsize=<MB>` on the kernel command line.

## Submodules

| Submodule | Purpose |
|-----------|---------|
| `llama.cpp` | upstream llama.cpp — the Vulkan build above |
| `llama-cpp-turboquant` | TurboQuant fork (from the old box; not initialised) |
| `turboquant_plus` | benchmark profiles and quantisation tools (not initialised) |

## License

This repository contains configuration and scripts only. Halogen Flash Server
is proprietary (its EULA permits free use, including commercially); the
Qwen3.8-Flash-Next weights are Apache-2.0 as repackaged by peonist-ai, with
the base model under the Qwen licence; llama.cpp is MIT.
