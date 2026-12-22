# Build (requires Hexagon SDK installed; adjust paths for your version)

export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.x
source $HEXAGON_SDK_ROOT/setup_sdk_env.sh

# 1. Generate stub (host) + skeleton (DSP) from the IDL
$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/qaic calc.idl -o gen/

# 2. Build the DSP-side skel (unsigned, no signer.py step)
hexagon-clang -shared -fpic \
  -I gen -I $HEXAGON_SDK_ROOT/incs -I $HEXAGON_SDK_ROOT/incs/stddef \
  gen/calc_skel.c calc_impl.c \
  -o libcalc_skel.so

# 3. Build the host binary (Android example; swap for your Linux target triple)
aarch64-linux-android29-clang \
  -I gen -I $HEXAGON_SDK_ROOT/incs \
  gen/calc_stub.c host_main.c \
  -L $HEXAGON_SDK_ROOT/libs/android_aarch64 -lcdsprpc \
  -o host_demo

# 4. Push to device
adb push libcalc_skel.so /data/local/tmp/
adb push host_demo /data/local/tmp/
adb shell chmod +x /data/local/tmp/host_demo

# 5. Run — ADSP_LIBRARY_PATH must include wherever libcalc_skel.so landed
adb shell "cd /data/local/tmp && ADSP_LIBRARY_PATH=/data/local/tmp ./host_demo"
