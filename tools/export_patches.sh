#!/bin/sh
# Export the port's llama.cpp commits (branch lamq-vulkan, on top of upstream 0bc838c) as patch files in patches/.
# Re-run at the end of every milestone, then commit patches/.
#   Apply on a fresh checkout:  git -C llama.cpp checkout 0bc838c && git -C llama.cpp am ../patches/*.patch
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
base=0bc838c
branch=lamq-vulkan
rm -rf "$here/patches"
mkdir -p "$here/patches"
git -C "$here/llama.cpp" format-patch -q --no-signature -o "$here/patches" "$base..$branch"
git -C "$here/llama.cpp" rev-parse "$base" > "$here/patches/BASE"
git -C "$here/llama.cpp" rev-parse "$branch" > "$here/patches/HEAD"
ls "$here/patches"
