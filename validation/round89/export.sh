#!/bin/sh
set -eu
cd outputs/round89
tag="${1:-224x384x17x20-89-source}"
name="${2:-HunyuanVideo-Goldfish}"
ffmpeg -loglevel error -n -framerate 15 -start_number 0 -i "$tag/%d.png" -frames:v 17 -c:v libx264 -threads 1 -crf 13 -pix_fmt yuv420p -movflags +faststart "$name.mp4"
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,duration,nb_read_frames -of json "$name.mp4" > "$tag/stream.json"
ffmpeg -loglevel error -n -i "$name.mp4" -vf "scale=288:-2,tile=4x5:padding=2:margin=2:color=0x242424" -frames:v 1 "$tag/review.jpg"
