#!/bin/sh
set -eu
src=${1:?b13044 source root}
lib=$(cd "${2:?optimized backend packed directory}" && pwd)
out=${3:-.cache/rust_layer}
here=$(dirname "$0")
mkdir -p "$out"
clang++ -std=c++17 -O3 -fno-objc-arc -I"$src/ggml/include" -I"$src/ggml/src" \
  -I"$src/ggml/src/ggml-metal" -c "$here/bridge.mm" -o "$out/bridge.o"
rustc --edition=2021 -O -C panic=abort "$here/main.rs" -o "$out/layer" \
  -C link-arg="$out/bridge.o" -C link-arg="-Wl,-rpath,$lib" -L "$lib" \
  -l ggml-metal -l ggml-base -l ggml -l c++ -l objc -l framework=Metal -l framework=Foundation
