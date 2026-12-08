#!/bin/bash
# Build upstream llama.cpp with the Vulkan backend.
# Target: AMD Radeon 8060S iGPU (gfx1151 / Strix Halo) via RADV.
#
# Secondary path on this box — the primary engine is Halogen Flash Server
# (see run_halogen_flash.sh). This build is for arbitrary GGUF models.
#
# Produces: llama.cpp/build_vulkan/bin/llama-server

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$REPO_DIR/llama.cpp"
BUILD_DIR="$PROJECT_DIR/build_vulkan"

echo "==> Building llama.cpp (upstream) with Vulkan"
echo "    Project : $PROJECT_DIR"
echo "    Build   : $BUILD_DIR"

if [ ! -f "$PROJECT_DIR/CMakeLists.txt" ]; then
    echo "ERROR: $PROJECT_DIR is empty — initialise the submodule first:"
    echo "  git submodule update --init --depth 1 llama.cpp"
    exit 1
fi

# Fedora build deps. The SPIR-V packages are easy to miss: without them
# cmake fails at configure time with 'Could not find SPIRV-Headers'.
HAVE_SPIRV=""
for hdr in /usr/include/spirv/unified1/spirv.h /usr/include/spirv/1.2/spirv.h; do
    if [ -f "$hdr" ]; then HAVE_SPIRV=1; fi
done
if [ -z "$HAVE_SPIRV" ]; then
    echo "WARNING: SPIR-V headers not found. If configure fails, install:"
    echo "  sudo dnf install gcc gcc-c++ cmake ninja-build libcurl-devel \\"
    echo "    vulkan-tools vulkan-headers vulkan-loader-devel \\"
    echo "    glslc glslang spirv-headers-devel spirv-tools-devel"
fi

GENERATOR=()
if command -v ninja >/dev/null 2>&1; then GENERATOR=(-G Ninja); fi

cmake -S "$PROJECT_DIR" -B "$BUILD_DIR" "${GENERATOR[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_CURL=ON

echo "==> Compiling (using $(nproc) cores)..."
cmake --build "$BUILD_DIR" --target llama-server llama-bench llama-cli -j "$(nproc)"

echo ""
echo "==> Build complete."
echo "    Binaries : $BUILD_DIR/bin/"
echo ""
echo "    Pin the iGPU (device 1 is llvmpipe, a software rasteriser):"
echo "      export GGML_VK_DEVICE=0"
echo "      export AMD_VULKAN_ICD=RADV"
