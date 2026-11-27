#!/usr/bin/env bash
set -euo pipefail
mkdir -p build
glslangValidator -V shaders/gpu_transform.comp -o build/gpu_transform.spv
gcc -O2 -Iinclude src/zeropool_tri_compute.c -lcdsprpc -lvulkan -o build/zeropool_tri_compute
echo "Built build/zeropool_tri_compute"
if [ "${1:-}" = "--run" ]; then
sudo ./build/zeropool_tri_compute
fi
