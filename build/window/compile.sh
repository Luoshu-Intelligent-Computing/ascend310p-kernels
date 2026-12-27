#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run offline in the pinned build image. /src is a read-only staged source tree.
set -eo pipefail
source /usr/local/Ascend/cann-9.3.0.P036/set_env.sh
set -u
cd /src
sha256sum --quiet -c SOURCES.sha256
compile() {
  local op=$1
  shift
  local flags=()
  case "$op" in
    prefill-hc) flags=(-DHC_ROW_PIPELINE=ON) ;;
    qsa-prefill) flags=(-DQSA_STRIPE_PIPELINE=ON) ;;
  esac
  cmake -S "/src/$op" -B "/build/$op" -DCMAKE_BUILD_TYPE=Release "${flags[@]}"
  cmake --build "/build/$op" --target "$@" --parallel 3
}
compile moe-merge moe_merge
compile prefill-hc prefill_hc
compile qsa-prefill qsa_prefill
compile gdn-vector gdn_prefill
compile w4-expand w4_expand
compile w8-scale prefill_scale swiglu_scale
sha256sum --quiet -c SOURCES.sha256
cd /build
sha256sum -c /src/LIBRARIES.sha256
