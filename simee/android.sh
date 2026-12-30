#!/usr/bin/env bash
# Build lavapipe, Mesa's Vulkan driver for the CPU, for Android itself (auto-mobile-oss/simee#210):
# what an Android userspace in a container draws with, instead of the SwiftShader in its image.
# simee/build.sh builds the driver for a Linux host; the pins are the same.
#
#   simee/android.sh --arch x86_64|arm64 [--work DIR] [--jobs N] [all|llvm|build|verify|package]
#
#   all      llvm, build, then verify (the default)
#   llvm     LLVM's static libraries for Android, in DIR/llvm; kept if they are there
#   build    the driver, in DIR/out/vulkan.lvp.so: a Vulkan HAL module (/vendor/lib64/hw)
#   verify   its entry point and the libraries it needs
#   package  DIR/dist: a tarball with the driver, licenses and BUILD-INFO.json, one with its symbols, and
#            their hashes. LAVAPIPE_VERSION names them (android-lavapipe-dev without it)
#
# Runs on Linux x86_64, whatever --arch is. DIR defaults to simee/out-android-<arch>.
# Needs: ANDROID_NDK_ROOT (r27 or later), a C++ compiler for this machine, cmake, ninja, pkg-config,
# bison, flex, curl, and python3 (3.10 or later) with mako, yaml and packaging.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/.." && pwd)
# shellcheck source=pins.env
. "$here/pins.env"

arch='' work='' jobs=$(nproc) stage=all
while [[ $# -gt 0 ]]; do
  case $1 in
    --arch) arch=${2:?--arch needs a value} && shift 2 ;;
    --work) work=${2:?--work needs a directory} && shift 2 ;;
    --jobs) jobs=${2:?--jobs needs a number} && shift 2 ;;
    all | llvm | build | verify | package) stage=$1 && shift ;;
    *)
      sed -n '2,/^set -/p' "$0" | sed '$d;s/^# \{0,1\}//' >&2
      exit 2
      ;;
  esac
done

say() { echo "lavapipe for android: $*" >&2; }
die() {
  say "$*"
  exit 1
}

case $arch in
  x86_64) abi=x86_64 cpu=x86_64 llvm_target=X86 component=x86 ;;
  arm64) abi=arm64-v8a cpu=aarch64 llvm_target=AArch64 component=aarch64 ;;
  *) die "--arch x86_64 or arm64" ;;
esac
[[ $(uname -s)-$(uname -m) == Linux-x86_64 ]] || die "runs on Linux x86_64 (the NDK's host)"
api=34
triple=$cpu-linux-android$api
ndk=${ANDROID_NDK_ROOT:?set it to an Android NDK}
bin=$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin
[[ -x $bin/$triple-clang ]] || die "no $triple-clang in $bin"

work=${work:-$here/out-android-$arch}
mkdir -p "$work/src"
work=$(cd "$work" && pwd)
lib=$work/out/vulkan.lvp.so
export SOURCE_DATE_EPOCH
SOURCE_DATE_EPOCH=$(git -C "$src" log -1 --format=%ct)
prefix_map="-ffile-prefix-map=$work=. -ffile-prefix-map=$src=mesa"

fetch() { # URL SHA256 FILE
  [[ -f $3 ]] || curl --fail --silent --show-error --location --retry 3 --output "$3.part" "$1"
  [[ -f $3 ]] || mv "$3.part" "$3"
  echo "$2  $3" | sha256sum --check --quiet || die "$3 does not match its pinned SHA-256"
}

llvm() {
  if [[ -f $work/llvm/BUILT && $(cat "$work/llvm/BUILT") == "$LLVM_SHA256" ]]; then
    say "LLVM $LLVM_VERSION is built"
    return
  fi
  fetch "$LLVM_URL" "$LLVM_SHA256" "$work/src/llvm.tar.xz"
  rm -rf "$work/src/llvm" "$work/llvm-build" "$work/llvm"
  mkdir -p "$work/src/llvm"
  local top=llvm-project-$LLVM_VERSION.src
  tar -xf "$work/src/llvm.tar.xz" -C "$work/src/llvm" --strip-components=1 \
    "$top/llvm" "$top/cmake" "$top/third-party" "$top/libc" "$top/LICENSE.TXT"
  cmake -S "$work/src/llvm/llvm" -B "$work/llvm-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$abi" \
    -DANDROID_PLATFORM="android-$api" -DANDROID_STL=c++_static \
    -DLLVM_HOST_TRIPLE="$triple" -DLLVM_DEFAULT_TARGET_TRIPLE="$triple" \
    -DCMAKE_INSTALL_PREFIX="$work/llvm" -DCMAKE_C_FLAGS="$prefix_map" -DCMAKE_CXX_FLAGS="$prefix_map" \
    -DLLVM_TARGETS_TO_BUILD="$llvm_target" -DLLVM_ENABLE_RTTI=ON \
    -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_TERMINFO=OFF -DLLVM_ENABLE_LIBPFM=OFF -DLLVM_ENABLE_BINDINGS=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DLLVM_APPEND_VC_REV=OFF -DLLVM_DISTRIBUTION_COMPONENTS="llvm-headers;llvm-libraries"
  ninja -C "$work/llvm-build" -j "$jobs" install-distribution NativeLLVMConfig
  mkdir -p "$work/llvm/bin"
  cp "$work/llvm-build/NATIVE/bin/llvm-config" "$work/llvm/bin/llvm-config-here"
  cp "$work/src/llvm/LICENSE.TXT" "$work/llvm/LICENSE.TXT"
  echo "$LLVM_SHA256" >"$work/llvm/BUILT"
  rm -rf "$work/llvm-build"
}

# llvm-config runs here and reports on the libraries beside it. Meson asks it for "native", which it
# takes for this machine's processor, and for system libraries, where it names this machine's own
# (zlib, zstd, libxml2), which the Android build of LLVM does without, and librt and libpthread, which
# Android doesn't have. Written on every build, so a cached LLVM gets the current one.
llvm_config() {
  cat >"$work/llvm/bin/llvm-config" <<EOF
#!/usr/bin/env bash
set -euo pipefail
args=()
for a in "\$@"; do
  [[ \$a != native ]] || a=$component
  args+=("\$a")
done
"\$(dirname "\$0")/llvm-config-here" "\${args[@]}" | sed -E 's/(^| )-l(rt|pthread|z|zstd|xml2)\\b//g'
EOF
  chmod +x "$work/llvm/bin/llvm-config"
}

tools() {
  fetch "$MESON_WHEEL_URL" "$MESON_WHEEL_SHA256" "$work/src/meson-$MESON_VERSION-py3-none-any.whl"
  if [[ ! -f $work/meson/mesonbuild/mesonmain.py ]]; then
    python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
      "$work/src/meson-$MESON_VERSION-py3-none-any.whl" "$work/meson"
  fi
  if [[ ! -x $work/glslang/bin/glslangValidator ]]; then
    fetch "$GLSLANG_URL" "$GLSLANG_SHA256" "$work/src/glslang.tar.gz"
    rm -rf "$work/src/glslang"
    mkdir -p "$work/src/glslang"
    tar -xf "$work/src/glslang.tar.gz" -C "$work/src/glslang" --strip-components=1
    cmake -S "$work/src/glslang" -B "$work/src/glslang/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$work/glslang" -DENABLE_OPT=OFF -DGLSLANG_TESTS=OFF
    ninja -C "$work/src/glslang/build" -j "$jobs" install
    [[ -e $work/glslang/bin/glslangValidator ]] || ln -s glslang "$work/glslang/bin/glslangValidator"
  fi
}

build() {
  [[ -f $work/llvm/BUILT ]] || die "no LLVM in $work/llvm: run the llvm stage first"
  [[ $(<"$src/VERSION") == "$MESA_VERSION" ]] || die "VERSION is $(<"$src/VERSION"), pins.env says $MESA_VERSION"
  tools
  llvm_config
  rm -rf "$work/build"
  cat >"$work/cross.ini" <<EOF
[binaries]
c = '$bin/$triple-clang'
cpp = '$bin/$triple-clang++'
ar = '$bin/llvm-ar'
strip = '$bin/llvm-strip'
llvm-config = '$work/llvm/bin/llvm-config'
[host_machine]
system = 'android'
cpu_family = '$cpu'
cpu = '$cpu'
endian = 'little'
EOF
  cat >"$work/native.ini" <<EOF
[binaries]
glslangValidator = '$work/glslang/bin/glslangValidator'
EOF
  # libdrm for importing the buffers gralloc makes, zlib for the shader cache: both linked in. The
  # platform's own libraries are stubs here (android-stub) and the device's at run time. 16 KB pages
  # because Android 15 devices may have them.
  # Lists in Meson's own syntax: these arguments have commas in them.
  local args="['-ffile-prefix-map=$work=.', '-ffile-prefix-map=$src=mesa']"
  local link="['-static-libstdc++', '-Wl,-z,max-page-size=16384']"
  PYTHONPATH=$work/meson python3 -m mesonbuild.mesonmain setup "$work/build" "$src" \
    --cross-file "$work/cross.ini" --native-file "$work/native.ini" \
    --force-fallback-for=libdrm,zlib -Dallow-fallback-for=libdrm \
    -Dbuildtype=release -Db_ndebug=true -Dlibdrm:default_library=static -Dzlib:default_library=static \
    "-Dc_args=$args" "-Dcpp_args=$args" "-Dc_link_args=$link" "-Dcpp_link_args=$link" \
    -Dplatforms=android -Dplatform-sdk-version=$api -Dandroid-stub=true -Dandroid-libbacktrace=disabled \
    -Dvulkan-drivers=swrast -Dgallium-drivers=llvmpipe -Dvulkan-layers= -Dvideo-codecs= \
    -Dllvm=enabled -Dshared-llvm=disabled -Dcpp_rtti=false -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
    -Degl=disabled -Dgbm=disabled -Dglx=disabled -Dglvnd=disabled -Dgallium-va=disabled \
    -Dshader-cache=enabled -Dzstd=disabled -Dexpat=disabled -Dxmlconfig=disabled -Dspirv-tools=disabled \
    -Dlibunwind=disabled -Dlmsensors=disabled -Dvalgrind=disabled -Dbuild-tests=false
  grep -q -- '-DHAVE_LIBDRM' "$work/build/build.ninja" || die "Mesa was configured without libdrm"
  # The build calls `python3 -m mesonbuild` again for its generated files, so it needs the path too.
  PYTHONPATH=$work/meson ninja -C "$work/build" -j "$jobs" src/gallium/targets/lavapipe/libvulkan_lvp.so
  mkdir -p "$work/out" "$work/symbols"
  cp "$work/build/src/gallium/targets/lavapipe/libvulkan_lvp.so" "$work/symbols/vulkan.lvp.so"
  "$bin/llvm-strip" --strip-unneeded -o "$lib" "$work/symbols/vulkan.lvp.so"
  say "built $lib ($(stat -c %s "$lib") bytes) with NDK $(sed -n 's/^Pkg.Revision *= *//p' "$ndk/source.properties")"
}

verify() {
  [[ -f $lib ]] || die "no $lib: run the build stage first"
  local exported needed
  exported=$("$bin/llvm-nm" -D --defined-only "$lib" | awk '{ print $3 }' | LC_ALL=C sort | tr '\n' ' ')
  say "exports: $exported"
  [[ $exported == "HMI " ]] || die "must export HMI, the HAL module, and nothing else"
  needed=$("$bin/llvm-readelf" -d "$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
  say "needs: $(tr '\n' ' ' <<<"$needed")"
  # What Android lets a vendor's library use.
  needed=$(grep -Ev '^lib(c|m|dl|log|sync|nativewindow|hardware)\.so$' <<<"$needed" || true)
  [[ -z $needed ]] || die "needs libraries a vendor partition may lack: $needed"
}

package() {
  [[ -f $lib && -f $work/symbols/vulkan.lvp.so ]] || die "no $lib: run the build stage first"
  local version=${LAVAPIPE_VERSION:-android-lavapipe-dev} name top=$work/package
  name=$version-android-$arch
  rm -rf "$top" "$work/dist"
  mkdir -p "$top/$name/lib64/hw" "$top/$name/licenses" "$top/$name-symbols" "$work/dist"
  cp "$lib" "$top/$name/lib64/hw/"
  cp "$work/symbols/vulkan.lvp.so" "$top/$name-symbols/"
  local to=$top/$name/licenses
  cp "$src/docs/license.rst" "$to/mesa.rst"
  cp "$src/licenses/MIT" "$to/mesa-MIT.txt"
  cp "$work/llvm/LICENSE.TXT" "$to/llvm.txt"
  cp "$ndk/NOTICE.toolchain" "$to/ndk-toolchain.txt" # libc++ and compiler-rt are linked in
  cp "$src"/subprojects/zlib-*/LICENSE "$to/zlib.txt"
  # No license file of their own: the notice is at the top of their sources.
  sed -n '1,/\*\//p' "$src"/subprojects/libdrm-*/xf86drm.c >"$to/libdrm.txt"
  sed -n '1,/\*\//p' "$src/src/util/sse2neon.h" >"$to/sse2neon.txt"
  VERSION=$version python3 -I - "$top/$name/BUILD-INFO.json" <<EOF
import json, os, sys
json.dump({
  "version": os.environ["VERSION"],
  "source": "https://github.com/auto-mobile-oss/mesa",
  "commit": "$(git -C "$src" rev-parse HEAD)",
  "mesa": {"version": "$MESA_VERSION", "url": "$MESA_URL", "sha256": "$MESA_SHA256"},
  "llvm": {"version": "$LLVM_VERSION", "url": "$LLVM_URL", "sha256": "$LLVM_SHA256"},
  "ndk": "$(sed -n 's/^Pkg.Revision *= *//p' "$ndk/source.properties")",
  "os": "android", "arch": "$arch", "api": $api,
  "library": "lib64/hw/vulkan.lvp.so",
}, open(sys.argv[1], "w"), indent=2)
EOF
  find "$to" -type f -empty | grep . && die "an empty license file"
  local n
  for n in "$name" "$name-symbols"; do
    tar -C "$top" --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf - "$n" | gzip -9n >"$work/dist/$n.tar.gz"
    (cd "$work/dist" && sha256sum "$n.tar.gz" >"$n.tar.gz.sha256")
  done
  say "packed $(cd "$work/dist" && echo ./*.tar.gz)"
}

if [[ $stage == all ]]; then
  llvm
  build
  verify
else
  "$stage"
fi
