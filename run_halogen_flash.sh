#!/bin/bash
# Halogen Flash Server — Qwen3.8-Flash-Next on AMD Strix Halo (gfx1151)
#
# Target: AMD Ryzen AI MAX+ 395 / Radeon 8060S, 128 GB unified LPDDR5-8533
# Serves OpenAI (/v1/chat/completions) + Anthropic Messages (/v1/messages) on one port.
#
# Usage:
#   ./run_halogen_flash.sh              # start in the foreground
#   ./run_halogen_flash.sh --dry-run    # preflight only, print the plan
#   ./run_halogen_flash.sh --pull       # update the image first
#
# IMPORTANT — BIOS: set the UMA frame buffer / "dedicated graphics memory"
# to its MINIMUM explicit value, not Auto. This engine wants host RAM, not a
# VRAM carve-out. On this board Auto reserves 64 GiB and hides half the
# machine from the OS, and the 62 GiB checkpoint then cannot load. The
# preflight below refuses to start in that state and says so.

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
IMAGE="${HALOGEN_IMAGE:-ghcr.io/peonist-ai/halogen-flash-server:0.21.0}"
MODELS_DIR="${HALOGEN_MODELS_DIR:-$HOME/halogen-models}"
CACHE_DIR="${HALOGEN_CACHE_HOST_DIR:-$HOME/halogen-cache}"
PORT="${HALOGEN_API_PORT:-8731}"
CHECKPOINT="${HALOGEN_CHECKPOINT:-/models/qwen38-flash-next-v2.hgn}"

# Engine tuning. Defaults here are the image's own defaults, spelled out so
# they are visible and easy to trade. See docs/configuration.md upstream.
CTX="${HALOGEN_CTX:-262144}"                        # max tokens one request may use
KV_POOL="${HALOGEN_KV_POOL_POSITIONS:-524288}"      # THE memory knob (~27 GiB)
KV_SLOTS="${HALOGEN_KV_SLOTS:-16}"                  # concurrent conversations
MAX_TOK="${HALOGEN_MAX_TOK:-32768}"                 # prefill call size
PROMPT_CACHE="${HALOGEN_PROMPT_CACHE:-2}"           # 2 = session prefix reuse
VISION="${HALOGEN_VISION_TOWER:-1}"                 # 1 = accept images
DISK_CACHE="${HALOGEN_DISK_CACHE:-1}"               # 1 = survive a restart

# Minimum host RAM the flagship needs visible to the OS, in GiB.
MIN_MEMTOTAL_GIB="${MIN_MEMTOTAL_GIB:-100}"

DRY_RUN=0
DO_PULL=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --pull)    DO_PULL=1 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
ok()  { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn(){ printf '  \033[33m!\033[0m %s\n' "$*"; }

echo "==> Halogen Flash Server preflight"

# ── 1. Container runtime ─────────────────────────────────────────────────────
command -v podman >/dev/null 2>&1 || die "podman not found (dnf install podman)"
ok "podman $(podman --version | awk '{print $3}')"

# ── 2. GPU devices ───────────────────────────────────────────────────────────
[ -e /dev/kfd ] || die "/dev/kfd missing — amdkfd not loaded"
[ -d /dev/dri ] || die "/dev/dri missing"
DRM_DEV=""
for d in /sys/class/drm/card*/device; do
    drv="$(basename "$(readlink -f "$d/driver" 2>/dev/null || echo none)")"
    if [ "$drv" = "amdgpu" ]; then DRM_DEV="$d"; break; fi
done
[ -n "$DRM_DEV" ] || die "no amdgpu DRM device found under /sys/class/drm"
GPU_NAME="$(cat "$DRM_DEV/product_name" 2>/dev/null | head -1 || true)"
ok "GPU devices present${GPU_NAME:+ ($GPU_NAME)}"

# gfx1151 is the only architecture this engine builds for.
if command -v vulkaninfo >/dev/null 2>&1; then
    if vulkaninfo --summary 2>/dev/null | grep -q "STRIX_HALO"; then
        ok "Strix Halo GPU detected"
    else
        warn "could not confirm Strix Halo via vulkaninfo — the engine only serves gfx1151"
    fi
fi

# ── 3. The BIOS carve-out check ──────────────────────────────────────────────
# A VRAM carve-out shows up as System RAM well below the installed total:
# the carved region is "device reserved" in the firmware map, not RAM.
MEMTOTAL_KIB="$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
MEMTOTAL_GIB=$(( MEMTOTAL_KIB / 1048576 ))
VRAM_GIB="n/a"
if [ -r "$DRM_DEV/mem_info_vram_total" ]; then
    VRAM_GIB=$(( $(cat "$DRM_DEV/mem_info_vram_total") / 1073741824 ))
fi

if [ "$MEMTOTAL_GIB" -lt "$MIN_MEMTOTAL_GIB" ]; then
    cat >&2 <<MSG

ERROR: the OS can only see ${MEMTOTAL_GIB} GiB of RAM, and the Qwen3.8-Flash-Next
       checkpoint needs about 62 GiB resident plus a memory-mapped 47.7 GiB
       lookup table. ${MIN_MEMTOTAL_GIB} GiB is the floor this script enforces.

       This is almost certainly the BIOS VRAM carve-out. amdgpu reports
       ${VRAM_GIB} GiB of "VRAM" on this box; that memory is taken from the
       same LPDDR5 the OS would otherwise use, and the firmware map marks it
       "device reserved" rather than System RAM.

       Fix it in the BIOS, not in software:
         Advanced / AMD CBS -> NBIO -> GFX -> UMA Frame Buffer Size
         (also called "Dedicated Graphics Memory" or "VRAM")
            set it to its MINIMUM explicit value (e.g. 512 MB), NOT Auto
       then reboot. The OS should then report ~125 GiB in /proc/meminfo, and
       the GPU still reaches all of it through GTT, which is what this
       engine uses.

       Check afterwards with:
         grep MemTotal /proc/meminfo

MSG
    exit 1
fi
ok "host RAM visible to the OS: ${MEMTOTAL_GIB} GiB (carve-out is out of the way)"

# ── 4. Weights ───────────────────────────────────────────────────────────────
[ -d "$MODELS_DIR" ] || die "models dir $MODELS_DIR does not exist"
CKPT_HOST="$MODELS_DIR/$(basename "$CHECKPOINT")"
[ -f "$CKPT_HOST" ] || die "checkpoint missing: $CKPT_HOST
       Fetch it with (names are positional; --include takes one pattern
       per occurrence and silently skips the rest):
         hf download peonist-ai/halogen-qwen3.8-flash-next \\
           qwen38-flash-next-v2.hgn qwen38-flash-next-ngram.hgn \\
           qwen38-flash-next-drafter-r2-ht4.hgn tokenizer/ \\
           --local-dir $MODELS_DIR"
ok "checkpoint $(basename "$CKPT_HOST") ($(du -h "$CKPT_HOST" | cut -f1))"

NGRAM="$MODELS_DIR/qwen38-flash-next-ngram.hgn"
[ -f "$NGRAM" ] || die "lookup table missing: $NGRAM (v2 requires it)"
ok "lookup table ($(du -h "$NGRAM" | cut -f1))"

DRAFTER="$MODELS_DIR/qwen38-flash-next-drafter-r2-ht4.hgn"
if [ -f "$DRAFTER" ]; then
    ok "draft head drafter-r2-ht4 ($(du -h "$DRAFTER" | cut -f1))"
else
    warn "no drafter-r2-ht4.hgn — the checkpoint's own head will draft (slower)"
fi

[ -f "$MODELS_DIR/tokenizer/tokenizer.json" ] || die "tokenizer/ missing in $MODELS_DIR"
ok "tokenizer"

# The image ships no HALOGEN_VISION_TOWER default, so the setting is always
# passed explicitly below: leaving it unset would make "off" depend on an
# engine default rather than on this script.
VISION_STATE="off (text only)"
if [ "$VISION" = "1" ]; then
    if [ -f "$MODELS_DIR/qwen38-flash-next-vision.hgn" ]; then
        VISION_STATE="on ($(du -h "$MODELS_DIR/qwen38-flash-next-vision.hgn" | cut -f1) tower, locked in RAM with the weights)"
        ok "vision tower (image input enabled)"
    else
        VISION=0
        warn "HALOGEN_VISION_TOWER=1 but qwen38-flash-next-vision.hgn is absent — starting text only.
    Fetch it with:
      hf download peonist-ai/halogen-qwen3.8-flash-next \\
        qwen38-flash-next-vision.hgn --local-dir $MODELS_DIR"
    fi
else
    ok "vision tower off by request (HALOGEN_VISION_TOWER=$VISION)"
fi
VISION_ARGS=(-e HALOGEN_VISION_TOWER="$VISION")

# ── 5. Image ─────────────────────────────────────────────────────────────────
if [ "$DO_PULL" = "1" ]; then
    echo "==> pulling $IMAGE"
    podman pull "$IMAGE"
fi
podman image exists "$IMAGE" || die "image not present: $IMAGE (run with --pull)"
ok "image $IMAGE"

# ── 6. Disk prompt cache ─────────────────────────────────────────────────────
CACHE_ARGS=()
if [ "$DISK_CACHE" = "1" ]; then
    mkdir -p "$CACHE_DIR"
    CACHE_ARGS=(-v "$CACHE_DIR:/cache" -e HALOGEN_CACHE_DIR=/cache)
    ok "disk prompt cache at $CACHE_DIR"
fi

# ── 7. Plan ──────────────────────────────────────────────────────────────────
cat <<PLAN

==> Plan
    image        $IMAGE
    checkpoint   $CHECKPOINT
    models dir   $MODELS_DIR  (read-only mount)
    API port     $PORT   -> OpenAI /v1/chat/completions + Anthropic /v1/messages
    context      $CTX tokens per request
    KV pool      $KV_POOL positions (the memory knob; 524288 measured
                 at 14.4 GiB here — the engine prints the real figure at
                 startup, trust that over any estimate)
    KV slots     $KV_SLOTS concurrent conversations
    prefill call $MAX_TOK tokens
    vision       $VISION_STATE
    host RAM     ${MEMTOTAL_GIB} GiB visible

    Point Claude Code at it with:
      export ANTHROPIC_BASE_URL=http://localhost:$PORT
      export ANTHROPIC_API_KEY=anything
      export CLAUDE_CODE_MAX_OUTPUT_TOKENS=32000

PLAN

if [ "$DRY_RUN" = "1" ]; then
    echo "==> --dry-run: preflight passed, server not started."
    exit 0
fi

# ── 8. Run ───────────────────────────────────────────────────────────────────
# --ipc=host is not only for shared memory: Podman runs such a container as
# spc_t rather than container_t, which is what lets it map /dev/kfd while
# Fedora's container_use_devices boolean stays off.
echo "==> starting Halogen (Ctrl-C to stop)"
exec podman run --rm --name halogen-flash \
    -p "${PORT}:${PORT}" \
    --device /dev/kfd --device /dev/dri --group-add keep-groups \
    --ipc=host --ulimit memlock=-1:-1 \
    -v "$MODELS_DIR:/models:ro" \
    "${CACHE_ARGS[@]}" \
    "${VISION_ARGS[@]}" \
    -e HALOGEN_CHECKPOINT="$CHECKPOINT" \
    -e HALOGEN_API_PORT="$PORT" \
    -e HALOGEN_CTX="$CTX" \
    -e HALOGEN_KV_POOL_POSITIONS="$KV_POOL" \
    -e HALOGEN_KV_SLOTS="$KV_SLOTS" \
    -e HALOGEN_MAX_TOK="$MAX_TOK" \
    -e HALOGEN_PROMPT_CACHE="$PROMPT_CACHE" \
    "$IMAGE"
