#!/usr/bin/env bash
# Boot Android 15 in a container (Redroid) with its software GPU, and look at what it draws:
#
#   simee/android-boot.sh OUT [DRIVER]
#
# With DRIVER, a vulkan.lvp.so from android.sh, that is the Vulkan driver; without, the SwiftShader in
# the image. Fails unless Android boots, names the driver and draws its home screen and Settings.
# OUT gets the screenshots, logs and frame times. The times compare two runs on one machine, nothing more.
#
# Needs Linux with binder, Docker, adb and python3, and root's trust: the container is privileged.
set -euo pipefail

out=${1:?an output directory} driver=${2:-}
image=redroid/redroid:15.0.0_64only-250627@sha256:b51bde9cef80f7bd7581148192f2b2f4d41f23c6344cfe88eceeb8ddd67490ee
name=simee-android-boot port=5571
serial=127.0.0.1:$port
mkdir -p "$out"
say() { echo "android-boot: $*" | tee -a "$out/summary.txt" >&2; }
on() { timeout 60 adb -s "$serial" "$@"; }

mounts=() want=SwiftShader
if [[ -n $driver ]]; then
  # The image picks its driver by name (ro.hardware.vulkan=pastel).
  mounts=(-v "$(realpath "$driver"):/vendor/lib64/hw/vulkan.pastel.so:ro") want=llvmpipe
fi

# Where each process that draws is: `addr2line` with the driver's symbols names the frames in it.
stacks() {
  local p pid
  for p in surfaceflinger com.android.systemui system_server android.hardware.graphics.composer@2.1-service; do
    pid=$(docker exec "$name" /system/bin/pidof "$p" 2>/dev/null | awk '{ print $1 }') || true
    [[ -z $pid ]] || timeout 60 docker exec "$name" /system/bin/debuggerd -b "$pid" >"$out/stack-${p##*.}.txt" 2>&1 || true
  done
}

finish() {
  docker cp "$name:/data/anr" "$out/anr" >/dev/null 2>&1 || true
  on logcat -d -b all >"$out/logcat.txt" 2>&1 || true
  docker cp "$name:/data/tombstones" "$out/tombstones" >/dev/null 2>&1 || true
  docker rm -f "$name" >/dev/null 2>&1 || true
}
trap finish EXIT
docker run -d --name "$name" --privileged -p "$serial:5555" "${mounts[@]}" "$image" \
  androidboot.redroid_width=720 androidboot.redroid_height=1280 androidboot.redroid_dpi=320 \
  androidboot.redroid_fps=60 androidboot.redroid_gpu_mode=guest androidboot.use_memfd=true >/dev/null
SECONDS=0
until [[ $(adb connect "$serial" >/dev/null 2>&1; timeout 5 adb -s "$serial" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r') == 1 ]]; do
  ((SECONDS < 90)) || { say "$want: Android didn't boot in 90 s"; stacks; exit 1; }
  sleep 0.5
done
say "$want: booted in $SECONDS s"
sleep 20

on shell dumpsys SurfaceFlinger >"$out/surfaceflinger.txt"
gles=$(grep -m1 '^GLES:' "$out/surfaceflinger.txt" || true)
say "$gles"
status=0
[[ $gles == *"$want"* ]] || { say "SurfaceFlinger doesn't draw with $want"; status=1; }
# gpuservice asks the driver everything Android's own code asks.
on shell cmd gpu vkjson >"$out/vkjson.txt" || true
grep -q '"deviceName"' "$out/vkjson.txt" || { say "cmd gpu vkjson has no device"; status=1; }
on exec-out screencap -p >"$out/home.png"
on shell am start -W -a android.settings.SETTINGS >"$out/settings.txt"
sleep 5
on shell dumpsys gfxinfo com.android.settings reset >/dev/null
for _ in $(seq 10); do
  on shell input swipe 360 1000 360 300 300
  on shell input swipe 360 300 360 1000 300
done
on shell dumpsys gfxinfo com.android.settings >"$out/gfxinfo.txt"
grep -E 'Total frames|Janky frames:|percentile' "$out/gfxinfo.txt" | head -8 | tee -a "$out/summary.txt" || true
on exec-out screencap -p >"$out/settings.png"
on shell dumpsys meminfo surfaceflinger >"$out/meminfo.txt"
say "$want: SurfaceFlinger takes $(awk '/TOTAL PSS:/ { print $3; exit }' "$out/meminfo.txt") KB"

# A blank or single-colored screen compresses to almost nothing.
for shot in home settings; do
  bytes=$(stat -c %s "$out/$shot.png")
  say "$shot.png: $bytes bytes"
  ((bytes > 15000)) || { say "the $shot screen is blank"; status=1; }
done
exit "$status"
