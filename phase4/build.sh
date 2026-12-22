#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d include ] && [ -d ../proof_of_concept2/include ]; then
    cp -rL ../proof_of_concept2/include ./include
fi

mkdir -p build

glslangValidator -V shaders/stft_preprocess.comp  -o build/stft_preprocess.spv
glslangValidator -V shaders/stft_postprocess.comp -o build/stft_postprocess.spv
glslangValidator -V shaders/stft_fft_gpu.comp     -o build/stft_fft_gpu.spv

gcc -O2 -Wall -Wextra -Werror -pthread -Iinclude \
    src/zp_arena.c \
    src/zp_gpu.c \
    src/zp_npu.c \
    src/zp_wav.c \
    src/zp_ref.c \
    src/zp_sched.c \
    src/main.c \
    -lcdsprpc -lvulkan -lm -lpthread \
    -o build/zeropool_spec

echo "Built build/zeropool_spec"
