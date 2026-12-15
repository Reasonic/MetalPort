#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p .cache/tripo
cd .cache/tripo
get() {
    if [ ! -f "$1" ]; then
        curl -fsSL --retry 3 "$2" -o "$1.part"
        echo "$3  $1.part" | shasum -a 256 -c -
        mv "$1.part" "$1"
    fi
    echo "$3  $1" | shasum -a 256 -c -
}
base=https://huggingface.co/stabilityai/TripoSR/resolve/5b521936b01fbe1890f6f9baed0254ab6351c04a
get model.ckpt "$base/model.ckpt" 429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee
get config.yaml "$base/config.yaml" 74ca708ce086bf68e97709ea6b3d91f14717921c04691e84043f0eb8fcc68e62
get source.tar.gz https://codeload.github.com/VAST-AI-Research/TripoSR/tar.gz/107cefdc244c39106fa830359024f6a2f1c78871 bcb414550dcfcb9f5ea6a7b9c12f2bbff889f5b4a564a493178393360d9034ec
tar -xzf source.tar.gz --strip-components=1
