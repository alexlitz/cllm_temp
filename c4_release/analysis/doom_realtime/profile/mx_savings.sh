#!/bin/sh
# Measured steps/frame of the mx rule sets (draft interpreter = the reference semantics;
# frames 1-11 of E1M1; every frame hash checked against the committed c4vm32 hashes).
# *[draft -- AI-written, pending review]*
B=${B:-/tmp/drt2_target/release/doom_rt}
O=${1:-results/rt2/profile/mx}
mkdir -p $O
$B --mode e1m1 --profile $O/base.bin --frames 12 > /dev/null
for R in abi abi,ldl abi,ldlp abi,leap abi,opi abi,opl abi,stl abi,ldl,ldlp abi,ldl,ldlp,leap abi,ldl,ldlp,leap,opi all; do
  LLMVM_MX=1 LLMVM_MX_RULES=$R $B --mode e1m1 --profile $O/$(echo $R | tr , _).bin --frames 12 > /dev/null
done
LLMVM_MX=1 $B --mode e1m1 --profile $O/all_26.bin --frames 26 > /dev/null
$B --mode e1m1 --profile $O/base_26.bin --frames 26 > /dev/null
