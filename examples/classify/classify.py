"""Classify a local photo with a pretrained SqueezeNet model."""

import argparse
import torch
from PIL import Image, ImageOps
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo")
    args = parser.parse_args()
    weights = SqueezeNet1_1_Weights.IMAGENET1K_V1
    model = squeezenet1_1(weights=weights).eval().cuda()
    with Image.open(args.photo) as image:
        batch = weights.transforms()(ImageOps.exif_transpose(image).convert("RGB"))[None].cuda()
    with torch.inference_mode():
        scores = model(batch).softmax(dim=-1)[0]
        print("Device", scores.device)
        values, indices = scores.cpu().topk(5)
        for value, index in zip(values, indices):
            print(f"{value.item():7.2%}  {weights.meta['categories'][index.item()]}")


if __name__ == "__main__":
    main()
