#!/usr/bin/env bash
# Composition-quad benchmark: two lavapipe builds, each with gfxstream's compositor shader and with
# a texture-only one, in alternating rounds on this machine (quadbench.c says what a frame is). The
# new build also runs a third time with llvmpipe's fast paths off (LP_PERF=no_rast_linear,no_solid),
# as "new-nolinear", to show whether its frame time comes from the linear path.
#
#   simee/bench/run.sh BASE_DIR NEW_DIR OUT_DIR [ROUNDS]
#
# BASE_DIR and NEW_DIR are unpacked lavapipe tarballs (lib64/vulkan/lvp_icd.json). ROUNDS (default 6)
# must be a multiple of 3. Every round also times quadbench --scaled (bilinear magnification, which
# the 1:1 frames never filter) with the texture shader, as shader "scaled", and 150 overlapping solid
# shapes, rounded edges and images like the ones Skia draws (solid.vert, round.vert, image.vert), 4000 glyphs (glyph.vert) and 150
# scaled 8-bit masks (mask.frag) and images under Android's stretch effect (stretch.frag). After the rounds come
# untimed 1:1 frames. Base and new draw the texture shader on a BGRA8 target ("texture-bgra"),
# tint.frag, which must take the general path in every build, on an RGBA8 and a BGRA8 target ("tint",
# "tint-bgra"), and the texture shader blended by a constant alpha ("fade"). New and new-nolinear draw
# two solid colors from push constants, at offset 16 ("push16", "push16-bgra") and as a vec3 ("push3",
# "push3-bgra"); not base, whose linear path gets these wrong on x86_64. New also draws the texture
# and push16 shaders under an occlusion query that spans three render passes ("texture-query",
# "push16-query"), and one inside a single pass ("-query-inside"; OUT_DIR/queries.jsonl). Base and new also time
# two opaque quads with and without a clear before them (OUT_DIR/clears.jsonl). Writes OUT_DIR/results.jsonl
# (one line per timed run, with "build", "shader" and "round") and OUT_DIR/summary.md: the median over
# rounds of each run's median frame time, NEW against BASE and NEW-NOLINEAR, and the frames
# (OUT_DIR/SHADER-BUILD.rgba) byte by byte against a reference drawn by llvmpipe's general path: base,
# or new-nolinear for the push constants. Exits non-zero when a run fails, a composed frame or a query's count is wrong,
# any byte is further from its reference than allowed (1 for texture, texture-bgra and fade, 2 for
# scaled, 0 for the tints and the push constants), or NEW's texture or scaled time is above 0.7 x
# NEW-NOLINEAR (it no longer takes the linear path), or NEW's clear is not dropped. Needs cc, libvulkan-dev and glslangValidator.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$1" && pwd) new=$(cd "$2" && pwd) out=$3 rounds=${4:-6}
((rounds > 0 && rounds % 3 == 0)) || { echo "ROUNDS must be a positive multiple of 3" >&2; exit 2; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
cc -O2 -std=c11 -o "$out/quadbench" "$here/quadbench.c" -lvulkan -lm
glslangValidator -V -o "$out/vert.spv" "$here/compositor.vert" >/dev/null
glslangValidator -V -o "$out/compositor.spv" "$here/compositor.frag" >/dev/null
glslangValidator -V -o "$out/texture.spv" "$here/texture.frag" >/dev/null
glslangValidator -V -o "$out/tint.spv" "$here/tint.frag" >/dev/null
glslangValidator -V -o "$out/push16.spv" "$here/push16.frag" >/dev/null
glslangValidator -V -o "$out/push3.spv" "$here/push3.frag" >/dev/null
for s in solid round image glyph; do
  glslangValidator -V -o "$out/$s-vert.spv" "$here/$s.vert" >/dev/null
  glslangValidator -V -o "$out/$s.spv" "$here/$s.frag" >/dev/null
done
glslangValidator -V -o "$out/clamp-vert.spv" "$here/clamp.vert" >/dev/null
glslangValidator -V -o "$out/rows-vert.spv" "$here/rows.vert" >/dev/null
glslangValidator -V -o "$out/mask.spv" "$here/mask.frag" >/dev/null
cp "$out/image-vert.spv" "$out/mask-vert.spv"
glslangValidator -V -o "$out/stretch.spv" "$here/stretch.frag" >/dev/null
cp "$out/image-vert.spv" "$out/stretch-vert.spv"
glslangValidator -V -o "$out/blur-vert.spv" "$here/blur.vert" >/dev/null
cp "$out/blur-vert.spv" "$out/mix-vert.spv"
cp "$out/image-vert.spv" "$out/filter-vert.spv"
glslangValidator -V -o "$out/cover-vert.spv" "$here/cover.vert" >/dev/null
for s in blur mix filter cover; do glslangValidator -V -o "$out/$s.spv" "$here/$s.frag" >/dev/null; done
# The same quads, for quadbench --batch and --loose. The glyphs leave out those with samples on texel
# boundaries, where two triangles and one rectangle may round to either side. Of 16 loose quads, one
# has other texcoords in its second triangle, so it is no rectangle, and one is a sliver.
for shader in image glyph; do
  sed -e 's/gl_VertexIndex == 3/gl_VertexIndex % 4 == 3/' -e 's/gl_InstanceIndex/gl_VertexIndex \/ 4/' \
    -e 's/ == [24]) p +=/ == 16) p +=/' "$here/$shader.vert" >"$out/batch$shader.vert"
  {
    sed -e 's/gl_VertexIndex % 4 == 3/gl_VertexIndex % 6 == 4/' -e 's/gl_VertexIndex \/ 4/gl_VertexIndex \/ 6/' \
      -e '$d' "$out/batch$shader.vert"
    echo '    if (i % 16 == 6 && gl_VertexIndex % 6 >= 3) uv += 32.0 / 730.0;'
    echo '    if (i % 16 == 9) gl_Position.y = gl_Position.x * 1.7 + 0.1;'
    echo '}'
  } >"$out/loose$shader.vert"
  for list in batch loose; do
    glslangValidator -V -o "$out/$list$shader-vert.spv" "$out/$list$shader.vert" >/dev/null
  done
done
# glyph.frag with other colors: the whole texel, no tint, and one that no fast path takes.
glyph_frag() {
  sed "s/outColor = .*;/outColor = $2;/" "$here/glyph.frag" >"$out/$1.frag"
  glslangValidator -V -o "$out/$1.spv" "$out/$1.frag" >/dev/null
}
glyph_frag glyph-texel "color * texture(texSampler, uv, -0.475)"
glyph_frag glyph-plain "texture(texSampler, uv, -0.475).rrrr"
glyph_frag glyph-swizzle "color.bgra * texture(texSampler, uv, -0.475).r"
# The shaders as Skia writes them for Android: where nothing has perspective, the inputs say so.
for s in image glyph mask stretch blur mix filter cover; do
  sed -E 's/^(layout\(location = [0-9]+\)) in /\1 noperspective in /' "$here/$s.frag" >"$out/$s-noperspective.frag"
  grep -q noperspective "$out/$s-noperspective.frag"
  glslangValidator -V -o "$out/$s-noperspective.spv" "$out/$s-noperspective.frag" >/dev/null
done
# The environment that runs build $1 (base, new, new-nolinear or new-norect), into the array envs.
set_envs() {
  local dir=$new
  [[ $1 == base ]] && dir=$base
  envs=("VK_DRIVER_FILES=$dir/lib64/vulkan/lvp_icd.json" "VK_ICD_FILENAMES=$dir/lib64/vulkan/lvp_icd.json")
  # LP_PERF takes flag names, not numbers: no_rast_linear is PERF_NO_RAST_LINEAR (0x100).
  if [[ $1 == new-nolinear ]]; then envs+=("LP_PERF=no_rast_linear,no_solid"); fi
  # Each triangle by itself, too: what the shapes that become rectangles are compared with.
  if [[ $1 == new-norect ]]; then envs+=("LP_PERF=no_rast_linear,no_solid,no_rect"); fi
}
# Run quadbench on build $1, shader $2, with the arguments that follow; its JSON goes into line.
quadbench() {
  local b=$1 shader=$2 rc=0 vert=$out/vert.spv
  shift 2
  [[ $shader != solid* && $shader != round* && $shader != image* && $shader != clamp* && $shader != glyph* && $shader != mask* && $shader != stretch* && $shader != rows* && $shader != blur* && $shader != mix* && $shader != filter* && $shader != cover* && $shader != batch* && $shader != loose* ]] || vert=$out/${shader%%-*}-vert.spv
  set_envs "$b"
  line=$(env "${envs[@]}" "$out/quadbench" "$vert" "$@") || rc=$?
  [[ $line == \{* ]] || { echo "quadbench failed ($rc) on $b, $shader" >&2; exit 1; }
  ((rc == 0)) || failed=1
}
: >"$out/results.jsonl"
: >"$out/shapes.jsonl"
failed=0
orders=("base new new-nolinear" "new new-nolinear base" "new-nolinear base new")
for r in $(seq 1 "$rounds"); do
  # Rotate through the three orders, so over every 3 rounds each build runs once in each slot
  # (first, second, last) and none always runs on a warmer or colder machine.
  for b in ${orders[(r - 1) % 3]}; do
    for shader in compositor texture scaled solid round image glyph mask stretch; do
      case $shader in
        compositor) args=("$out/compositor.spv") ;;
        texture) args=("$out/texture.spv" --dump "$out/texture-$b.rgba") ;;
        scaled) args=("$out/texture.spv" --width 1000 --height 1000 --scaled --dump "$out/scaled-$b.rgba") ;;
        solid | round | image) args=("$out/$shader.spv" --width 1000 --height 1000 --scaled --instances 150 --dump "$out/$shader-$b.rgba") ;;
        glyph) args=("$out/glyph.spv" --width 1000 --height 1000 --scaled --mask --nearest --instances 4000 --dump "$out/glyph-$b.rgba") ;;
        stretch) args=("$out/stretch.spv" --width 1000 --height 1000 --scaled --stretch --instances 150 --dump "$out/stretch-$b.rgba") ;;
        mask) args=("$out/mask.spv" --width 1000 --height 1000 --scaled --mask --instances 150 --dump "$out/mask-$b.rgba") ;;
      esac
      quadbench "$b" "$shader" "${args[@]}"
      echo "${line%\}}, \"build\": \"$b\", \"shader\": \"$shader\", \"round\": $r}" | tee -a "$out/results.jsonl"
    done
  done
done
for b in base new; do
  for shader in texture-bgra tint tint-bgra fade; do
    spv=${shader%-bgra}
    [[ $shader != fade ]] || spv=texture
    args=("$out/$spv.spv" --frames 1 --warmup 0 --dump "$out/$shader-$b.rgba")
    [[ $shader != *-bgra ]] || args+=(--bgra)
    [[ $shader != fade ]] || args+=(--fade)
    [[ $shader == texture* ]] || args+=(--no-check)  # its frame is not the usual blend of the layers
    quadbench "$b" "$shader" "${args[@]}"
    echo "$b, $shader, untimed: $line"
  done
done
# Timed over a few frames, so the summary can tell that the last one, which is compared, took the fast path.
: >"$out/steady.jsonl"
steady() {
  local b=$1 shader=$2 spv=$3
  shift 3
  quadbench "$b" "$shader" "$out/$spv.spv" --width 1000 --height 1000 --scaled --frames 20 --warmup 2 "$@" \
    --dump "$out/$shader-$b.rgba"
  echo "${line%\}}, \"build\": \"$b\", \"shader\": \"$shader\"}" | tee -a "$out/steady.jsonl"
}
for b in base new new-nolinear; do
  steady "$b" image-bgra image --instances 150 --bgra
  steady "$b" mask-bgra mask --instances 150 --mask --bgra
  steady "$b" glyph-bgra glyph --instances 4000 --mask --nearest --bgra
  steady "$b" stretch-both stretch --instances 150 --stretch-both
  steady "$b" stretch-bgra stretch --instances 150 --stretch --bgra
  steady "$b" clamp image
  steady "$b" rows image --instances 150
  steady "$b" rows-bgra image --instances 150 --bgra
  steady "$b" rows-mask mask --instances 150 --mask
  steady "$b" blur blur --instances 150 --blur
  steady "$b" blur-bgra blur --instances 150 --blur --bgra
  steady "$b" mix mix --instances 150 --blur
  steady "$b" mix-bgra mix --instances 150 --blur --bgra
  steady "$b" mix-full mix --instances 150 --blur-full
  steady "$b" mix-none mix --instances 150 --blur-none
  steady "$b" filter filter --instances 150 --filter
  steady "$b" filter-bgra filter --instances 150 --filter --bgra
  steady "$b" filter-all filter --instances 150 --filter-all
  steady "$b" filter-all-bgra filter --instances 150 --filter-all --bgra
  steady "$b" cover cover --instances 150
  steady "$b" cover-bgra cover --instances 150 --bgra
  # Inputs without perspective, a stencil buffer that few draws test, and both, as in Android's windows.
  steady "$b" image-noperspective image-noperspective --instances 150
  steady "$b" glyph-noperspective glyph-noperspective --instances 4000 --mask --nearest
  steady "$b" mask-noperspective mask-noperspective --instances 150 --mask
  steady "$b" stretch-noperspective stretch-noperspective --instances 150 --stretch
  steady "$b" blur-noperspective blur-noperspective --instances 150 --blur
  steady "$b" mix-noperspective mix-noperspective --instances 150 --blur
  steady "$b" filter-noperspective filter-noperspective --instances 150 --filter
  steady "$b" cover-noperspective cover-noperspective --instances 150
  steady "$b" image-stencil image --instances 150 --stencil
  steady "$b" glyph-stencil glyph --instances 4000 --mask --nearest --stencil
  steady "$b" solid-stencil solid --instances 150 --stencil
  steady "$b" round-stencil round --instances 150 --stencil
  steady "$b" image-android image-noperspective --instances 150 --stencil
  steady "$b" stretch-android stretch-noperspective --instances 150 --stretch --stencil
done
for b in new new-nolinear; do
  # glyph-texel and glyph-red read an RGBA8 texture.
  steady "$b" glyph-texel glyph-texel --instances 4000 --nearest
  steady "$b" glyph-plain glyph-plain --instances 4000 --mask --nearest
  steady "$b" glyph-swizzle glyph-swizzle --instances 4000 --mask --nearest
  steady "$b" glyph-red glyph --instances 4000 --nearest
  for shader in solid-bgra round-bgra; do
    quadbench "$b" "$shader" "$out/${shader%-bgra}.spv" --width 1000 --height 1000 --scaled --instances 150 \
      --frames 1 --warmup 0 --bgra --dump "$out/$shader-$b.rgba"
    echo "$b, $shader, untimed: $line"
  done
  # Not a multiple of 4, so blocks and tiles at the right and bottom are cut off.
  quadbench "$b" round-cut "$out/round.spv" --width 997 --height 990 --scaled --instances 150 \
    --frames 1 --warmup 0 --dump "$out/round-cut-$b.rgba"
  echo "$b, round-cut, untimed: $line"
  for shader in push16 push16-bgra push3 push3-bgra; do
    args=("$out/${shader%-bgra}.spv" --frames 1 --warmup 0 --push --no-check --dump "$out/$shader-$b.rgba")
    [[ $shader != *-bgra ]] || args+=(--bgra)
    quadbench "$b" "$shader" "${args[@]}"
    echo "$b, $shader, untimed: $line"
  done
done
for b in new new-nolinear new-norect; do
  # The shapes Android draws: strips, and lists longer than llvmpipe takes at once.
  for shader in mask image; do
    for shape in strip strip-indexed; do
      args=("$out/$shader.spv" --width 1000 --height 1000 --scaled --instances 150 --frames 20 --warmup 2 "--$shape")
      [[ $shader != mask ]] || args+=(--mask)
      quadbench "$b" "$shader-$shape" "${args[@]}" --dump "$out/$shader-$shape-$b.rgba"
      echo "${line%\}}, \"build\": \"$b\", \"shader\": \"$shader-$shape\"}" | tee -a "$out/shapes.jsonl"
    done
  done
  for shader in batchglyph batchimage looseglyph looseimage; do
    # Five letters of the list's kind, then the fragment shader.
    args=("$out/${shader:5}.spv" --width 1000 --height 1000 --scaled --frames 20 --warmup 2 "--${shader:0:5}")
    if [[ $shader == *glyph ]]; then args+=(--mask --nearest --instances 4000); else args+=(--instances 351); fi
    quadbench "$b" "$shader" "${args[@]}" --dump "$out/$shader-$b.rgba"
    echo "${line%\}}, \"build\": \"$b\", \"shader\": \"$shader\"}" | tee -a "$out/shapes.jsonl"
  done
done
# Six shapes, which leave most of the target as it was cleared. A clear lost from a tile shows here: the
# second frame would blend with the first.
for b in base new; do
  quadbench "$b" solid-few "$out/solid.spv" --width 1000 --height 1000 --scaled --instances 6 --frames 2 --warmup 0 \
    --dump "$out/solid-few-$b.rgba"
  echo "$b, solid-few, untimed: $line"
done
# Two opaque quads over the whole target, with the usual clear and without one.
: >"$out/clears.jsonl"
for r in 1 2 3; do
  for b in base new; do
    for load in clear keep; do
      args=("$out/push16.spv" --layers 1 --frames 100 --push --no-check --dump "$out/first-$load-$b.rgba")
      [[ $load == clear ]] || args+=(--keep)
      quadbench "$b" "push16-$load" "${args[@]}"
      echo "${line%\}}, \"build\": \"$b\", \"load\": \"$load\", \"round\": $r}" | tee -a "$out/clears.jsonl"
    done
  done
done
: >"$out/queries.jsonl"
for shader in texture push16; do
  args=("$out/$shader.spv" --frames 1 --warmup 0 --query)
  [[ $shader != push16 ]] || args+=(--push --no-check)
  quadbench new "$shader-query" "${args[@]}"
  echo "${line%\}}, \"shader\": \"$shader\"}" | tee -a "$out/queries.jsonl"
  quadbench new "$shader-query-inside" "${args[@]}" --query-inside
  echo "${line%\}}, \"shader\": \"$shader, inside one pass\"}" | tee -a "$out/queries.jsonl"
done
diff_rc=0
python3 -I - "$out/results.jsonl" "$out/summary.md" "$out" <<'EOF' || diff_rc=$?
import json, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
m = {}
for r in rows:
    m.setdefault((r["build"], r["shader"]), []).append(r["ms_p50"])
med = {k: st.median(v) for k, v in m.items()}
lines = ["| shader | base, ms/frame | new, ms/frame | new-nolinear, ms/frame | new vs base | new vs new-nolinear |",
         "|---|---|---|---|---|---|"]
for s in ("compositor", "texture", "scaled", "solid", "round", "image", "glyph", "mask", "stretch"):
    b, n, nl = med[("base", s)], med[("new", s)], med[("new-nolinear", s)]
    lines.append(f"| {s} | {b:.2f} | {n:.2f} | {nl:.2f} | {100 * (n / b - 1):+.0f}% | {100 * (n / nl - 1):+.0f}% |")
lines.append("")
composed = [r for r in rows if r["shader"] in ("compositor", "texture")]
scaled = next(r for r in rows if r["shader"] == "scaled")
bad = [r for r in composed if r["off_pixels"]]
lines.append(f"Median over {len(m[('base', 'compositor')])} rounds of each run's median of "
             f"{composed[0]['frames']} frames, on {composed[0]['device']}: {composed[0]['width']}x{composed[0]['height']}, "
             f"{composed[0]['layers']} opaque layers and a translucent one; scaled is one {scaled['src_width']}x{scaled['src_height']} "
             f"hash-noise layer magnified to {scaled['width']}x{scaled['height']} by the texture shader, "
             f"LINEAR, CLAMP_TO_EDGE. new-nolinear is the new build with llvmpipe's linear rasterizer off "
             f"(LP_PERF=no_rast_linear,no_solid). " + (f"{len(bad)} runs composed a frame that does not match its layer: "
             + ", ".join(f"{r['build']}/{r['shader']}" for r in bad) if bad else
             f"Every composed frame matched the blend of its layers to 1 in 255 (largest channel error {max(r['max_diff'] for r in composed):.2f})."))

# Each byte of the frames against the general path's.
lines += ["", "Frames against the general path's, byte by byte. The tints take it in every build, and the push constants are "
          "exact in 8 bits, so they must match exactly:", "",
          "| frame | build | reference | max abs diff | allowed | differing bytes |", "|---|---|---|---|---|---|"]
over = []
both = ("new", "new-nolinear")
frames = [("1:1", "texture", 1, both, "base"), ("scaled", "scaled", 2, both, "base"),
          ("1:1, BGRA8 target", "texture-bgra", 1, ("new",), "base"),
          ("tint", "tint", 0, ("new",), "base"), ("tint, BGRA8 target", "tint-bgra", 0, ("new",), "base"),
          ("constant-alpha fade", "fade", 1, ("new",), "base"),
          ("solid shapes", "solid", 0, ("new",), "new-nolinear"),
          ("six solid shapes on the clear color", "solid-few", 0, ("new",), "base"),
          ("solid shapes, BGRA8 target", "solid-bgra", 0, ("new",), "new-nolinear"),
          ("rounded edges", "round", 1, ("new",), "new-nolinear"),
          ("rounded edges, against the release", "round", 1, ("new",), "base"),
          ("rounded edges, 997x990 target", "round-cut", 1, ("new",), "new-nolinear"),
          ("rounded edges, BGRA8 target", "round-bgra", 1, ("new",), "new-nolinear"),
          ("images", "image", 2, ("new",), "new-nolinear"),
          ("glyphs", "glyph", 0, ("new",), "new-nolinear"),
          ("glyphs, BGRA8 target", "glyph-bgra", 0, ("new",), "new-nolinear"),
          ("glyphs of an RGBA8 texture", "glyph-texel", 0, ("new",), "new-nolinear"),
          ("glyphs, no color", "glyph-plain", 0, ("new",), "new-nolinear"),
          ("glyphs, swizzled color", "glyph-swizzle", 0, ("new",), "new-nolinear"),
          ("glyphs, red of an RGBA8 texture", "glyph-red", 0, ("new",), "new-nolinear"),
          ("masks", "mask", 2, ("new",), "new-nolinear"),
          ("masks, BGRA8 target", "mask-bgra", 2, ("new",), "new-nolinear"),
          ("stretched images", "stretch", 2, ("new",), "new-nolinear"),
          ("images stretched in x and y", "stretch-both", 2, ("new",), "new-nolinear"),
          ("stretched images, BGRA8 target", "stretch-bgra", 2, ("new",), "new-nolinear"),
          ("clamped 2:1 image", "clamp", 2, ("new",), "new-nolinear"),
          ("images, BGRA8 target", "image-bgra", 2, ("new",), "new-nolinear"),
          ("images scaled in y only", "rows", 2, ("new",), "new-nolinear"),
          ("images scaled in y only, BGRA8 target", "rows-bgra", 2, ("new",), "new-nolinear"),
          ("masks scaled in y only", "rows-mask", 2, ("new",), "new-nolinear"),
          ("blur", "blur", 1, ("new",), "new-nolinear"),
          ("blur, BGRA8 target", "blur-bgra", 1, ("new",), "new-nolinear"),
          ("mix of two textures", "mix", 2, ("new",), "new-nolinear"),
          ("mix of two textures, BGRA8 target", "mix-bgra", 2, ("new",), "new-nolinear"),
          ("mix, all of the first texture", "mix-full", 1, ("new",), "new-nolinear"),
          ("mix, all of the second texture", "mix-none", 1, ("new",), "new-nolinear"),
          ("icons in one color", "filter", 2, ("new",), "new-nolinear"),
          ("icons in one color, BGRA8 target", "filter-bgra", 2, ("new",), "new-nolinear"),
          ("icons, all blend factors", "filter-all", 2, ("new",), "new-nolinear"),
          ("icons, all blend factors, BGRA8 target", "filter-all-bgra", 2, ("new",), "new-nolinear"),
          ("images times coverage", "cover", 2, ("new",), "new-nolinear"),
          ("images times coverage, BGRA8 target", "cover-bgra", 2, ("new",), "new-nolinear")]
for shader, limit in (("image", 2), ("glyph", 0), ("mask", 2), ("stretch", 2), ("blur", 1), ("mix", 2), ("filter", 2), ("cover", 2)):
    frames += [(f"{shader}, no perspective", f"{shader}-noperspective", limit, ("new",), "new-nolinear")]
for name, shader, limit in (("images", "image-stencil", 2), ("glyphs", "glyph-stencil", 0), ("solid shapes", "solid-stencil", 0),
                            ("rounded edges", "round-stencil", 1), ("images, no perspective", "image-android", 2),
                            ("stretched images, no perspective", "stretch-android", 2)):
    frames += [(f"{name}, with a stencil buffer", shader, limit, ("new",), "new-nolinear"),
               # The release clips to the target when there is a stencil buffer, which moves samples on
               # edges and texel boundaries.  Without one it doesn't, and those are the frames to match.
               (f"{name}, with a stencil buffer, against the release without", shader, limit, ("new",),
                f"{shader.split('-')[0]}-base"),
               (f"{name}, the release with a stencil buffer and without", shader, 255, ("base",),
                f"{shader.split('-')[0]}-base")]
# The vector widths and shortcuts of the fast path must not change a byte.
frames += [(f"{shader}, against the release", shader, 0, ("new",), "base")
           for shader in ("scaled", "image", "image-bgra", "mask", "mask-bgra", "stretch", "stretch-both", "stretch-bgra",
                          "clamp", "rows", "rows-bgra", "rows-mask", "glyph", "glyph-bgra")]
# The shapes that become rectangles, in two steps, as the differences add up where shapes overlap: the
# fast path against the general one, then rectangles against the triangles they are made of.
for name, shader, limit in (("masks, strips", "mask-strip", 2), ("masks, indexed strips", "mask-strip-indexed", 2),
                            ("images, strips", "image-strip", 2), ("images, indexed strips", "image-strip-indexed", 2),
                            ("images, one list", "batchimage", 2), ("images, one list without indices", "looseimage", 2),
                            ("glyphs, one list", "batchglyph", 0), ("glyphs, one list without indices", "looseglyph", 0)):
    frames += [(name, shader, limit, ("new",), "new-nolinear"),
               (f"{name}, as rectangles", shader, max(limit, 1), ("new-nolinear",), "new-norect")]
for name, shader in (("push constant at 16", "push16"), ("vec3 push constant", "push3")):
    frames += [(name, shader, 0, ("new",), "new-nolinear"),
               (f"{name}, BGRA8 target", f"{shader}-bgra", 0, ("new",), "new-nolinear")]
frames += [("two opaque quads after a clear", "first-clear", 0, ("new",), "base"),
           ("two opaque quads, no clear", "first-keep", 0, ("new",), "base")]
for name, shader, limit, builds, refbuild in frames:
    ref = open(f"{sys.argv[3]}/{refbuild if refbuild.endswith('-base') else f'{shader}-{refbuild}'}.rgba", "rb").read()
    for b in builds:
        got = open(f"{sys.argv[3]}/{shader}-{b}.rgba", "rb").read()
        if len(got) != len(ref):
            lines.append(f"| {name} | {b} | {refbuild} | size {len(got)}, not {len(ref)} | {limit} | - |")
            over.append(f"{name} {b}")
            continue
        d = [] if got == ref else [abs(x - y) for x, y in zip(got, ref) if x != y]
        mx = max(d, default=0)
        lines.append(f"| {name} | {b} | {refbuild} | {mx} | {limit} | {len(d)} of {len(ref)} |")
        if mx > limit:
            over.append(f"{name} {b}")
lines += ["", "FAIL: too far from the general path: " + ", ".join(over) + "." if over else
          "Every frame is as close to the general path's as allowed."]
slow = False
# Small glyphs drawn one instance each, or without indices, mostly cost vertices and setup, which no fast
# path saves. batchglyph, one indexed list as Android draws text, has the usual limit.
allowed = {"glyph": 0.95, "looseglyph": 0.95}
lines.append("")
for name, shader in (("1:1", "texture"), ("scaled", "scaled"), ("solid shapes", "solid"),
                     ("rounded edges", "round"), ("images", "image"),
                     ("glyphs", "glyph"), ("masks", "mask"), ("stretched images", "stretch")):
    ratio = med[("new", shader)] / med[("new-nolinear", shader)]
    limit = allowed.get(shader, 0.7)
    ok = ratio <= limit
    slow |= not ok
    lines.append(f"{'' if ok else 'FAIL: '}The {name} frame {'takes' if ok else 'does not take'} the fast path: "
                 f"new is {ratio:.2f} x new-nolinear, allowed {limit:.2f}.")
shapes = {(r["shader"], r["build"]): r["ms_p50"] for r in map(json.loads, open(f"{sys.argv[3]}/shapes.jsonl"))}
for shader in sorted({s for s, _ in shapes}):
    ratio = shapes[shader, "new"] / shapes[shader, "new-norect"]
    limit = allowed.get(shader, 0.7)
    ok = ratio <= limit
    slow |= not ok
    lines.append(f"{'' if ok else 'FAIL: '}The {shader} frame {'takes' if ok else 'does not take'} the fast path: "
                 f"new is {ratio:.2f} x new-norect, allowed {limit:.2f}.")
steady = {(r["shader"], r["build"]): r["ms_p50"] for r in map(json.loads, open(f"{sys.argv[3]}/steady.jsonl"))}
for shader in sorted({s for s, _ in steady}):
    ratio = steady[shader, "new"] / steady[shader, "new-nolinear"]
    if shader.startswith("glyph"):  # too close to 1 to judge over so few frames
        lines.append(f"The {shader} frame: new is {ratio:.2f} x new-nolinear.")
        continue
    ok = ratio <= 0.7
    slow |= not ok
    lines.append(f"{'' if ok else 'FAIL: '}The {shader} frame {'takes' if ok else 'does not take'} the fast path: "
                 f"new is {ratio:.2f} x new-nolinear, allowed 0.70"
                 + (f"; {steady[shader, 'new'] / steady[shader, 'base']:.2f} x base." if (shader, "base") in steady else "."))
# A clear that opaque draws cover must cost next to nothing: it is dropped with the tile's other commands,
# unless something flushes it first.
clears = {}
for r in map(json.loads, open(f"{sys.argv[3]}/clears.jsonl")):
    clears.setdefault((r["build"], r["load"]), []).append(r["ms_p50"])
clears = {k: min(v) for k, v in clears.items()}
ratio = {b: clears[b, "clear"] / clears[b, "keep"] for b in ("base", "new")}
ok = ratio["new"] <= 1.25
slow |= not ok
lines.append(f"{'' if ok else 'FAIL: '}Two opaque quads take {ratio['new']:.2f} x as long after a clear as without one "
             f"({clears['new', 'clear']:.2f} and {clears['new', 'keep']:.2f} ms), allowed 1.25; base: {ratio['base']:.2f} x "
             f"({clears['base', 'clear']:.2f} and {clears['base', 'keep']:.2f} ms).")
lines += ["", "Occlusion query over three render passes, or inside one, new build:", ""]
for q in map(json.loads, open(f"{sys.argv[3]}/queries.jsonl")):
    ok = q["samples"] == q["samples_want"]
    lines.append(f"- {'' if ok else 'FAIL: '}{q['shader']}: {q['samples']} samples, expected {q['samples_want']}")
open(sys.argv[2], "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(4 if over or slow else 0)
EOF
((diff_rc == 0 || diff_rc == 4)) || { echo "summary failed ($diff_rc)" >&2; exit 1; }
((failed == 0)) || { echo "a composed frame did not match its layers, or a query miscounted: see off_pixels and samples in the lines above" >&2; exit 1; }
((diff_rc == 0)) || { echo "a frame is too far from the general path's, or the linear path is not used: see summary.md" >&2; exit 1; }
