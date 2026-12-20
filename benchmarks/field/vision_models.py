"""Torchvision default weight digests and test shapes for the ONNX replay."""

DIGESTS = {
    "r3d_18": "b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d",
    "lraspp_mobilenet_v3_large": "d234d4eae9d55d5f76de18b77cf0dc62c66fe5c5482758209d00f950c92bb280",
    "densenet121": "a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395",
    "googlenet": "1378be20a8e875cf1568b8a71654e704449655e34711a959a38b04fb34905cef",
    "mc3_18": "a90a0ba35ca1242d15b77511ff28bfb29cc596988b5ea36081042f8e2f54212b",
    "r2plus1d_18": "91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8",
    "s3d": "d76dad2f4b2a6701ad7f64e85b294b2d1989f1ea0d3f8b240446ed2152850bbb",
    "deeplabv3_mobilenet_v3_large": "fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70",
    "fcn_resnet50": "1167a1affa42e1e62858f8d3fac12d109e0108327ffc91c5855a324b11683c36",
    "swin3d_t": "7615ae035996b65eb38dad437ae533d2dfcd36f9f89d28c0f0fa7bfb8e6b3130",
}
SHAPES = {
    "r3d_18": (3, 8, 112, 112),
    "mc3_18": (3, 8, 112, 112),
    "r2plus1d_18": (3, 8, 112, 112),
    "s3d": (3, 16, 224, 224),
    "swin3d_t": (3, 8, 112, 112),
}
SEGMENTATION = {
    "lraspp_mobilenet_v3_large",
    "deeplabv3_mobilenet_v3_large",
    "fcn_resnet50",
}
