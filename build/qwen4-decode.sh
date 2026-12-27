#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the optional decode libraries without installing an OPP or loading a device.
set -euo pipefail
if [[ $# != 1 || -z $1 ]]; then
  printf 'usage: bash build/qwen4-decode.sh EMPTY_OUTPUT_DIRECTORY\n' >&2
  exit 2
fi
src=$(cd "$(dirname "$0")/.." && pwd -P)
dest=$(realpath -m -- "$1")
if [[ $dest == "$src" || $dest == "$src/"* || $dest == / ]]; then
  printf 'choose an output directory outside the source tree\n' >&2
  exit 2
fi
mkdir -p -- "$dest"
if [[ -n $(find "$dest" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
  printf 'output directory is not empty: %s\n' "$dest" >&2
  exit 2
fi
test -r "${ASCEND_HOME_PATH:?source CANN set_env.sh first}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || exit 2
ops=(moe-merge hc-norm gdn-vector decode-vector gdn-gate qsa-pages moe-route moe-router w8-scale)
devices=(merge hc gdn vector gate pages route router scale)
sources=(build/qwen4-decode.sh)
libraries=()
for i in "${!ops[@]}"; do
  op=${ops[i]}
  target=${op//-/_}
  sources+=("ops/$op")
  libraries+=("$op/lib/lib$target.so" "$op/lib/lib${devices[i]}_device.so")
done
(
  cd "$src"
  find "${sources[@]}" -type f \( -name '*.cpp' -o -name '*.h' -o -name CMakeLists.txt -o -name '*.sh' \) \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$dest/SOURCES.sha256"
)
for op in "${ops[@]}"; do
  cmake -S "$src/ops/$op" -B "$dest/$op" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$dest/$op" --target "${op//-/_}" --parallel "$jobs"
done
(
  cd "$src"
  sha256sum --check --quiet "$dest/SOURCES.sha256"
)
(
  cd "$dest"
  for lib in "${libraries[@]}"; do
    test -s "$lib"
  done
  sha256sum "${libraries[@]}" > LIBRARIES.sha256
  sha256sum --check --quiet LIBRARIES.sha256
)
printf 'built %d libraries under %s\n' "${#libraries[@]}" "$dest"
