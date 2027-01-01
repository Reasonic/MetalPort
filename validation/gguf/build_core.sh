#!/bin/zsh
# Builds the engine with its test program t_core, and the reference program if a build of stock llama.cpp and its sources are given.
#   build_core.sh OUT
#   LLAMA=sources STOCK=build build_core.sh OUT
# Kernels are compiled when the program starts, from the folder in CORE_KERNELS. OUT/core is a copy of ours: muse/feed.metal becomes muse_feed.metal.
set -e; setopt extendedglob
here=${0:a:h}; core=${here:h:h}/metalport/gguf/core; out=$1
mkdir -p $out/core
rm -f $out/core/*.metal(N) $out/core/*.metalh(N)
cd $core
parts=(**/*.mm~tests/*)
for m in **/*.metal~tests/* **/*.metalh~tests/*; do cp $m $out/core/${m//\//_}; done
clang++ -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=14.0 -Wall -I. -o $out/t_core $parts $here/t_core.mm -framework Metal -framework Foundation -framework IOKit
if [[ -n $STOCK ]]; then
    clang++ -std=c++17 -O2 -mmacosx-version-min=14.0 -Wall -I$LLAMA/include -I$LLAMA/ggml/include -o $out/t_core_values $here/t_core_values.cpp -L$STOCK -lllama -lggml -lggml-base -Wl,-rpath,@executable_path
fi
echo built $out
