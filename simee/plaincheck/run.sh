#!/usr/bin/env bash
# Small scenes on several lavapipe builds: the linear path against the general one, and triangle
# lists against the same triangles drawn one by one.
#
#   run.sh OUT NAME=lvp_icd.json ...
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
shift
cc -O2 -std=gnu11 -o "$out/plaincheck" "$here/plaincheck.c" -lvulkan || exit 1
glslangValidator -V -o "$out/v.spv" "$here/v.vert" >/dev/null || exit 1
for f in "$here"/*.frag; do
  glslangValidator -V -o "$out/$(basename "$f" .frag).spv" "$f" >/dev/null || exit 1
done
echo "Pixels that differ, of 16384, and the largest difference of 255."
echo
echo "| Build | Scene | Target | Fast against general | List against single triangles |"
echo "|---|---|---|---|---|"
for b in "$@"; do
  name=${b%%=*}
  export VK_DRIVER_FILES=${b#*=} VK_ICD_FILENAMES=${b#*=}
  for scene in first second vec3 swizzle inputswizzle round fade coverage query seam sliver nine; do
    for fmt in rgba bgra; do
      t="$out/$name-$scene-$fmt" note=''
      for mode in fast general; do
        for s in list split; do
          args=("$fmt" "$s")
          perf=''
          [ "$mode" = fast ] || perf=no_rast_linear
          got=$(LP_PERF=$perf timeout 60 "$out/plaincheck" "$out" "$scene" "${args[@]}" "$t-$mode-$s.rgba" 2>"$t-$mode-$s.log") || note+=" ($mode $s: exit $?)"
          [ -z "$got" ] || [ "$s" = split ] || note+=" ($mode: $got)"
        done
      done
      python3 -I - "$t" "| $name | $scene | $fmt |" "$note" <<'EOF'
import sys

base, head, note = sys.argv[1:]


def diff(a, b):
    try:
        x, y = (open(f"{base}-{n}.rgba", "rb").read() for n in (a, b))
    except OSError:
        return "failed"
    e = [max(abs(p - q) for p, q in zip(x[i:i + 4], y[i:i + 4])) for i in range(0, len(x), 4)]
    return f"{sum(1 for v in e if v)}, {max(e)}"


print(f"{head} {diff('fast-list', 'general-list')}{note} | {diff('fast-list', 'fast-split')} |")
EOF
    done
  done
  echo "<!-- $name: $(cat "$out/$name"-*.log | sort | uniq -c | sort -rn | head -3 | tr '\n' ';') -->"
done
