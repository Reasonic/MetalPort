#!/bin/zsh
# Builds the engine with its test programs t_core, t_muse_write, t_muse_draft, t_muse_long, t_muse_guesses, t_muse_short, t_muse_nll_cut, t_muse_small_exact, t_muse_read, t_start, t_unit_check, t_rounds, t_q4_draft, t_q4_write, t_qwen4_same, t_qwen4_rows, t_piece, t_qwen4_pieces, t_qwen4_experts_long, t_prompt, t_prompt_loss, t_piece_parts, t_apart, t_rest, t_delta_blocks, t_qwen4_leftovers, t_engine_c and t_engine_state, and the reference program t_core_values if a build of stock
# llama.cpp and its sources are given. Kernels are compiled when a program starts, from OUT/core, a copy of ours with the same folders.
#   build_core.sh OUT
#   LLAMA=sources STOCK=build build_core.sh OUT
setopt extendedglob
here=${0:a:h}; core=${here:h:h}/metalport/gguf/core; out=${1:a}
rm -rf $out/core $out/o; mkdir -p $out/o; cd $core || exit 1
mac=-mmacosx-version-min=14.0; warn=(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
cpp=(clang++ -std=c++20 -O2 -fobjc-arc $mac $warn -I.); jobs=(); bad=0
for f in **/*.mm~tests/*; do $cpp -c $f -o $out/o/engine_${f//\//_}.o & jobs+=($!); done
for f in t_core.mm core/t_muse_write.mm core/t_muse_draft.mm core/t_muse_long.mm core/t_muse_guesses.mm core/t_muse_short.mm core/t_muse_nll_cut.mm core/t_muse_small_exact.mm core/t_muse_read.mm core/t_start.mm core/t_unit_check.mm core/t_rounds.mm core/t_q4_draft.mm core/t_q4_write.mm core/t_qwen4_same.mm core/t_qwen4_rows.mm core/t_piece.mm core/t_qwen4_pieces.mm core/t_qwen4_experts_long.mm core/t_prompt.mm core/t_prompt_loss.mm core/t_piece_parts.mm core/t_qwen4_long.mm core/t_bits.mm core/t_prompt_bits.mm core/t_apart.mm core/t_rest.mm core/t_delta_blocks.mm core/t_qwen4_leftovers.mm core/t_border.mm core/t_seats.mm; do $cpp -c $here/$f -o $out/o/${f:t:r}.o & jobs+=($!); done
$cpp -c $here/core/strict.mm -o $out/o/strict.o & jobs+=($!)
clang -std=c11 -O2 -pedantic $mac $warn -c $here/core/t_engine_c.c -o $out/o/t_engine_c.o & jobs+=($!)
clang -std=c11 -O2 -pedantic $mac $warn -c $here/core/t_engine_state.c -o $out/o/t_engine_state.o & jobs+=($!)
for j in $jobs; do wait $j || bad=1; done
for t in t_core t_muse_write t_muse_draft t_muse_long t_muse_guesses t_muse_short t_muse_nll_cut t_muse_small_exact t_muse_read t_start t_unit_check t_rounds t_q4_draft t_q4_write t_qwen4_same t_qwen4_rows t_piece t_qwen4_pieces t_qwen4_experts_long t_prompt t_prompt_loss t_piece_parts t_qwen4_long t_bits t_prompt_bits t_apart t_rest t_delta_blocks t_qwen4_leftovers t_engine_c t_engine_state t_border t_seats; do
    (( bad )) || clang++ $mac $out/o/engine_*.o $out/o/strict.o $out/o/$t.o -framework Metal -framework Foundation -framework IOKit -framework CoreML -framework CoreVideo -framework IOSurface -o $out/$t || bad=1
done
(( bad )) && exit 1
rm -rf $out/o
for f in **/*.(metal|metalh|h)~tests/*; do mkdir -p $out/core/${f:h}; cp $f $out/core/$f || exit 1; done
if [[ -n $STOCK ]]; then
    clang++ -std=c++20 -O2 $mac -Wall -I$LLAMA/include -I$LLAMA/ggml/include -o $out/t_core_values $here/t_core_values.cpp -L$STOCK -lllama -lggml -lggml-base -Wl,-rpath,@executable_path || exit 1
fi
print "built $out"
