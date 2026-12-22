# Mesa for simee

This branch is a Mesa release plus the few commits that make lavapipe, Mesa's Vulkan driver for the
CPU, faster for [simee](https://github.com/auto-mobile-oss/simee), which renders Android with it on
Linux hosts without a GPU.

- `main` is upstream's `main`, unchanged. Never commit to it.
- `simee` is the release named in `pins.env` plus our commits. See them with
  `git log mesa-26.2.8..simee`.

## Rules

- Keep the changes as few and as small as possible. Each commit fixes or speeds up one thing and says
  how it was measured, so that it can go upstream on its own.
- Only `simee/` and `.github/workflows/simee-lavapipe.yml` are ours. `src/util/sse2neon.h` is an
  unchanged copy, pinned in `pins.env`.
- Nothing is sent to Mesa automatically.

## Build and test

`simee/build.sh` builds, checks and packages the driver on Ubuntu 22.04, x86_64 or arm64. CI does the
same for each push and pull request to `simee`, then compares the build with an earlier release: frame
times and pixels (`bench/run.sh`) and Vulkan conformance (`bench/deqp.sh`).

## Release

Tag a commit of `simee` whose CI passed `lavapipe-<Mesa version>-<number>` and push the tag. The tag
builds from scratch and publishes the tarballs. Tags skip the comparison, so never tag an untested
commit. Releases up to `lavapipe-26.2.8-3` are in auto-mobile-oss/gfxstream.

## Move to a newer Mesa

    git fetch upstream main tag mesa-<new>
    git rebase --onto mesa-<new> mesa-<old> simee

Then change the Mesa version, URL and hash in `pins.env`, drop the commits upstream has taken, and let
CI compare it.
