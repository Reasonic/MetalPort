#!/bin/zsh
# Builds the seven Core ML models with which our engine reads long prompts of Qwen4 on the Neural Engine, and compares them with others if asked to.
#   build_qwen4_read_models.sh OUT          into the folder OUT, which goes into `share` beside the engine
#   build_qwen4_read_models.sh OUT OTHER    and compares them with those in OTHER. Ends with 1 if one calculates something else
#
# NO WEIGHTS END UP IN THEM, and no model file is read: everything comes from t_muse_ane.mm beside this script. A model is one matrix product whose two sides both come with the call, as INT8:
#   x [2N][2048]       N tokens, each in two lines, as the Neural Engine takes 8 bits at a time and the inputs have 15
#   w [12288][2048]    the weights, which the engine makes from the user's own file while it runs
#   y [2N][12288]      the sums, times 2^-15, as half precision
# So all models do the same for prompts of different lengths, and fit any weights of this size. Each holds about 23 KB of text and two small tables.
#
# A long prompt is read in two pieces at a time. A piece takes the smallest model that holds it:
#   read512     pieces up to 256 tokens    no prompt of 600 tokens or more needs it. For tests, and if the engine is told to start earlier
#   read640     257 to 320                 prompts from 600 tokens
#   read768     321 to 384                 from 641
#   read1024    385 to 512                 from 769
#   read1280    513 to 640                 from 1,025
#   read1536    641 to 768                 from 1,281
#   read2048    769 to 1,024               from 1,537, and most pieces of all longer ones
# The prompt lengths are calculated from how the engine divides a prompt (pieces_of in qwen4.mm), for a start at 600 tokens. Without one of the models, its pieces take the next larger one, which is slower.
# Each serves two products: the input of the delta nets (2,048 to 12,288) and, where the engine does that too, the queries of the attention (2,048 to 8,192), with the rest of the weights empty.
#
# Needs macOS 26 and Xcode's command line tools. Compiles on the processor, and uses neither the GPU nor the Neural Engine. Core ML writes its own version into each model, so on another macOS that line differs.
here=${0:a:h}; (( $# == 1 || $# == 2 )) || { sed -n '2,4p' $0; exit 2; }
out=${1:a}; other=${2:+${2:a}}; sizes=(256 320 384 512 640 768 1024); bad=0
[[ -z $other || -d $other ]] || { print "no folder $other"; exit 2; }
[[ $out != $other ]] || { print "both folders are the same"; exit 2; }
mkdir -p $out || exit 1; work=$(mktemp -d) || exit 1; trap 'rm -rf $work' EXIT
frameworks=(Foundation CoreML CoreVideo QuartzCore IOSurface Metal MetalPerformanceShaders)
clang++ -std=c++17 -O2 -fobjc-arc $here/t_muse_ane.mm ${(s: :)${(j: :)frameworks/#/-framework }} -o $work/tool || exit 1
rules() { sed 's/"coremlc-[^"]*", "[^"]*"/COMPILER/g' $1; }        # what a model calculates, without the version of the compiler
for n in $sizes; do
  name=read$((2*n))-2048x12288.mlmodelc; new=$work/$name
  said=$(env -u MP_USE -u MP_RUNS MP_CPU=1 MP_SHAPE=2048,12288 MP_PART=2048 MP_TOKENS=$((2*n)) MP_KEEP=$new $work/tool $work/models pack) && [[ -s $new/model.mil ]] || { print "$name: NOT BUILT. $said"; bad=1; continue; }
  # A weight of its own would be a file, and the text would name it
  if [[ -e $new/weights ]] || grep -q "BLOBFILE\|model_path" $new/model.mil; then print "$name: HOLDS WEIGHTS"; bad=1; continue; fi
  rm -rf $out/$name; cp -R $new $out/ || exit 1
  if [[ -z $other ]]; then print "$name: built, $(cat $new/**/*(.) | wc -c | tr -d ' ') bytes, no weights"
  elif [[ ! -s $other/$name/model.mil ]]; then print "$name: built, missing in the other folder"; bad=1
  elif diff -rq $new $other/$name > /dev/null; then print "$name: every file is the same"
  elif cmp -s <(rules $new/model.mil) <(rules $other/$name/model.mil); then print "$name: calculates the same. Different are:"; diff -rq $new $other/$name | sed 's/^/    /'
  else print "$name: CALCULATES SOMETHING ELSE"; bad=1; fi
done
exit $bad
