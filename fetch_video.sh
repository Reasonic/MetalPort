#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p .cache .cache/sources
fetch() {
  if [ ! -f "$1" ]; then
    curl -fsSL --retry 2 "$2" -o "$1.part"
    echo "$3  $1.part" | shasum -a 256 -c -
    mv "$1.part" "$1"
  fi
  echo "$3  $1" | shasum -a 256 -c -
}
fetch .cache/basicvsr.pth https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549
if [ "${1:-}" != "--test" ]; then exit 0; fi
base=https://raw.githubusercontent.com/ckkelvinchan/BasicVSR_PlusPlus/bbd417c6ac3b995148e98960f4b7458900774889
fetch .cache/sources/basicvsr_pp.py "$base/mmedit/models/backbones/sr_backbones/basicvsr_pp.py" 1695e3f94a151f08d24d04a4022d78e023911f3a90ee0264d81ba98b81e0ac95
fetch .cache/basicvsr_net.py "$base/mmedit/models/backbones/sr_backbones/basicvsr_net.py" 8b94f8e517cdec58b087a2335f13cef6a70a57cd0cda9a16085549601541d134
fetch .cache/flow_warp.py "$base/mmedit/models/common/flow_warp.py" da1ac084ed39306c59d084b4480a17ebcb44148f73b896bac1054087978c6ee6
fetch .cache/vimeo1.png "$base/tests/data/vimeo90k/00001/0266/im1.png" f6b46a2078435f11a51f4a3be5852a6c845dfe338220846f393152f6b8fa159a
fetch .cache/vimeo2.png "$base/tests/data/vimeo90k/00001/0266/im2.png" 8b2ff8db0a326048824d855d7256c5bb35421af97180b1171a9ac7ec93b36520
fetch .cache/vimeo3.png "$base/tests/data/vimeo90k/00001/0266/im3.png" ae34220933af6506350ede4522b579186e84ed47c44cec18d31ad85e42c39698
fetch .cache/vimeo4.png "$base/tests/data/vimeo90k/00001/0266/im4.png" 566b68e0671718a66dd65c0f3ed059bfd45e5dec1b77ae7fcbaef34b48fdd59d
fetch .cache/vimeo5.png "$base/tests/data/vimeo90k/00001/0266/im5.png" 9e0a6aa92142a1afdff220e4be327d15931f9b6cfc7976240f75a3f3903926b6
fetch .cache/vimeo6.png "$base/tests/data/vimeo90k/00001/0266/im6.png" 03b7f97c46d08db77e3e683758eef98d77a8e8ef433fba4a7cdc3f1915c0d9a3
fetch .cache/vimeo7.png "$base/tests/data/vimeo90k/00001/0266/im7.png" cde8cd5665fe267a94dd34938cccc10229ee94427c8bd2b783085d3aca4b434a
fetch .cache/demo0.png "$base/data/demo_000/00000000.png" 4591e0f47d72239ae6382c178b75c122bd759ed6082a1642660d06c1d1e85ee4
fetch .cache/demo1.png "$base/data/demo_000/00000001.png" 3493f96801018ea43edffb05b7df036ca4b3341ecf9536eed03854bd3eb97dfc
fetch .cache/demo2.png "$base/data/demo_000/00000002.png" 9d452174db93f91c3376949b7057007498175041c8b51d418bc65afc98843a64
fetch .cache/demo3.png "$base/data/demo_000/00000003.png" a9b107c5ccf5b93eaa8d6f3bb9eb83bf215457ced0633ffe2d5781f0bbcd5b1a
fetch .cache/demo4.png "$base/data/demo_000/00000004.png" c810cec2afb3eedf61692d2f190f829fcfdd4578ddb144aeb6cd237ff242e351
