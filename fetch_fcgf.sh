#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p .cache/fcgf
cd .cache/fcgf
hf=https://huggingface.co/chrischoy/FCGF/resolve/a373c872980bdc2795394a56e7c30e27935867de
geo=https://raw.githubusercontent.com/qinzheng93/GeoTransformer/e7a135af4c318ff3b8d7f6c963df094d7e4ea540/data/demo
fetch() {
    if [ -f "$1" ] && echo "$2  $1" | shasum -a 256 -c -; then return; fi
    curl --retry 3 -fLsS "$3" -o "$1.part"
    echo "$2  $1.part" | shasum -a 256 -c -
    mv "$1.part" "$1"
}
fetch weights.pth a23cfd3d33b5aef2bd2518a51d16acb5a78e554ea89c0d32f052f99b86178e32 "$hf/2019-08-19_06-17-41.pth"
fetch redkitchen-20.ply 3136a13ae09ae6fcd9a1db759860516c623150460a1d18f3a6ffc5db62aacf1d "$hf/redkitchen-20.ply"
fetch src.npy 266f01df95375b33b4d259c40d9009f2f86dd7219ec23a9fb4fca92e3b3a1b02 "$geo/src.npy"
fetch ref.npy 030c5e827916c99684ae4a50435581bbf6caeb80f918de705a738beb007d827d "$geo/ref.npy"
fetch gt.npy 04ab380fe5152dfe70a54dc5a852fdfa0bba73eed1943be660b2462f6a80f237 "$geo/gt.npy"
