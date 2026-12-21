set -eu
for op in popc brev clz;do
 for bits in 32 64;do
  sed "s/popc/$op/" unary.ptx >$op$bits.ptx
  if [ $bits = 64 ];then
    sed -i "s/%r1,4/%r1,8/g; s/ld.global.u32 %r2/ld.global.u64 %rd5/;s/$op.b32 %r3,%r2/$op.b64 %r3,%rd5/" $op$bits.ptx
    if [ $op = brev ]; then sed -i 's/64 %r3/64 %rd2/;s/st.global.u32 \[%rd4\],%r3/st.global.u64 [%rd4],%rd2/' $op$bits.ptx
    else sed -i 's/add.s64 %rd4/mul.wide.u32 %rd2,%r1,4;\nadd.s64 %rd4/' $op$bits.ptx;fi
  fi
  ptxas -arch=sm_89 -o $op$bits.cubin $op$bits.ptx
  nvdisasm -hex $op$bits.cubin >$op$bits.sass
  fatbinary --create=$op$bits.fatbin --image=profile=sm_89,file=$op$bits.cubin
 done
done
