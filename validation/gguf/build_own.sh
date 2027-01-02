#!/bin/zsh
# Builds the worker on our own engine into one folder: metalport-engine, kernels/, and llama.cpp's libraries for words and templates (on the processor only).
#   build_own.sh OUT LLAMA LIBS         LLAMA: sources of llama.cpp b13044. LIBS: a build of them without Metal
setopt extendedglob
core=${0:a:h:h:h}/metalport/gguf/core; out=${1:a}; llama=${2:a}; libs=${3:a}
rm -rf $out; mkdir -p $out/o; cd $core || exit 1
mac=-mmacosx-version-min=13.0; jobs=(); bad=0
for f in **/*.mm~tests/*; do clang++ -std=c++20 -O2 -fobjc-arc $mac -Wall -I. -c $f -o $out/o/${f//\//_}.o & jobs+=($!); done
clang++ -std=c++17 -O2 $mac -Wall -Wno-deprecated-declarations -Wno-unused-function -I. -I$llama/{include,common,vendor,vendor/sheredom,ggml/include} -c worker.cpp -o $out/o/worker.o & jobs+=($!)
for j in $jobs; do wait $j || bad=1; done
(( bad )) && exit 1
for l in llama-common llama ggml ggml-base ggml-cpu; do cp -a $libs/lib$l.*dylib $out/ || exit 1; done
clang++ $mac $out/o/*.o -L$out -lllama-common -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,@executable_path \
    -framework Metal -framework Foundation -framework IOKit -framework CoreML -framework CoreVideo -framework IOSurface -o $out/metalport-engine || exit 1
rm -rf $out/o
# Settings that the worker reads beside itself, only for Qwen4: MB for kept chats, and from how many tokens on the Neural Engine reads prompts along (M4 Max). Measured with these numbers
print 700 > $out/chats-mb.txt; print 600 > $out/long-prompts.txt
for f in **/*.(metal|metalh|h)~tests/*; do mkdir -p $out/kernels/${f:h}; cp $f $out/kernels/$f || exit 1; done
print "built $out"
