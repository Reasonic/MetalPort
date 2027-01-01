#!/bin/zsh
# Builds the engine's test program, and the reference program if a build of stock llama.cpp and its sources are given.
#   build_core.sh OUT [MORE.mm ...]                     MORE: ways that are not in metalport/gguf/core yet
#   LLAMA=sources STOCK=build build_core.sh OUT
# Kernels are compiled when the program starts, from the folders in CORE_KERNELS. OUT/core is a copy of ours.
set -e
here=${0:a:h}; core=$here/../../metalport/gguf/core; out=$1; shift
mkdir -p $out/core
cp $core/*.metal $core/*.metalh $out/core/
for m in $*; do cp ${m:r}*.metal(N) $out/core/; done
clang++ -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=14.0 -Wall -I$core -o $out/t_core $* $core/{muse,qwen4,engine,file,model}.mm $here/t_core.mm -framework Metal -framework Foundation -framework IOKit
if [[ -n $STOCK ]]; then
    clang++ -std=c++17 -O2 -mmacosx-version-min=14.0 -Wall -I$LLAMA/include -I$LLAMA/ggml/include -o $out/t_core_values $here/t_core_values.cpp -L$STOCK -lllama -lggml -lggml-base -Wl,-rpath,@executable_path
fi
echo built $out
