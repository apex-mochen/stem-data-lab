"""Materialize a temporary RGB column like a multi-stage media recipe."""

from hashlib import sha256

from PIL import Image
from data_juicer.ops.base_op import OPERATORS, Mapper


@OPERATORS.register_module("decode_rgb_mapper")
class DecodeRGBMapper(Mapper):
    """Keep decoded pixels for the following operator."""

    def process_single(self, sample):
        with Image.open(sample["image_path"]) as image:
            pixels = image.convert("RGB").resize((512, 512)).tobytes()
        sample["decoded_rgb"] = pixels
        return sample


@OPERATORS.register_module("pixel_fingerprint_mapper")
class PixelFingerprintMapper(Mapper):
    """Fingerprint the decoded image and discard temporary payload bytes."""

    drop_text = True

    def process_single(self, sample):
        pixels = sample.pop("decoded_rgb")
        sample["pixel_sha256"] = sha256(pixels).hexdigest()
        return sample
