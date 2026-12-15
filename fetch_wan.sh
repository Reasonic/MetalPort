#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p .cache/wan
cd .cache/wan
fetch() {
    mkdir -p "$(dirname "$1")"
    if [ -f "$1" ] && echo "$2  $1" | shasum -a 256 -c -; then return; fi
    curl --retry 3 -fsSL "$3" -o "$1.part"
    echo "$2  $1.part" | shasum -a 256 -c -
    mv "$1.part" "$1"
}
fetch model_index.json b8b28e022329acf975e027579a1d2dc3de44dba28f4c909b98a880fbf5b0de7d https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/model_index.json
fetch scheduler/scheduler_config.json 3fed2abbd9bbc301a74db01947198057ec5049808910dccab320925bf27bea6e https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/scheduler/scheduler_config.json
fetch text_encoder/config.json 4087b6192155a4643f6d29fd326c4610103130674011ef4d0a53f8bce5de967d https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/text_encoder/config.json
fetch tokenizer/special_tokens_map.json 456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/tokenizer/special_tokens_map.json
fetch tokenizer/spiece.model e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/tokenizer/spiece.model
fetch tokenizer/tokenizer.json 20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/tokenizer/tokenizer.json
fetch tokenizer/tokenizer_config.json 1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/tokenizer/tokenizer_config.json
fetch transformer/config.json 0b093fa072e9ff28763febe9b964ee582f566733a6d6709deb9dfba1bde16b81 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/transformer/config.json
fetch transformer/diffusion_pytorch_model-00001-of-00002.safetensors 6d011927dbd2cc8afe53d57abab04a8fd86f615d83324770d985fb058ece3a24 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/transformer/diffusion_pytorch_model-00001-of-00002.safetensors
fetch transformer/diffusion_pytorch_model-00002-of-00002.safetensors b92ec2309b1f239af6f746431815a881afcc938abb26a4f08d9a2fd6c892f872 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/transformer/diffusion_pytorch_model-00002-of-00002.safetensors
fetch transformer/diffusion_pytorch_model.safetensors.index.json dcbcf3497134a3f50557ff069dd7d2c84b5c4d8c5932472f6bdb780fb4016589 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/transformer/diffusion_pytorch_model.safetensors.index.json
fetch vae/config.json f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/vae/config.json
fetch vae/diffusion_pytorch_model.safetensors d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/0fad780a534b6463e45facd96134c9f345acfa5b/vae/diffusion_pytorch_model.safetensors
fetch text_encoder/model.safetensors 7b8850f1961e1cf8a77cca4c964a358d303f490833c6c087d0cff4b2f99db2af https://huggingface.co/Comfy-Org/Wan-2.1/resolve/d6258323e18f14c60d37899da97ca555f3118259/split_files/text_encoders/umt5_xxl_fp16.safetensors
