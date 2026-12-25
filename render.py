"""Rebuild a PNG painting directly from an exported EvoCanvas JSON recipe."""
import argparse
import json
from pathlib import Path

from image_utils import encode_png
from shapes import render_from_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="Path to exported shapes JSON file")
    parser.add_argument("output", type=Path, help="Destination PNG file path")
    args = parser.parse_args()

    data = json.loads(args.recipe.read_text(encoding="utf-8"))
    height, width = data["size_hw"]
    if not (1 <= height <= 512 and 1 <= width <= 512 and len(data["strokes"]) <= 2000):
        parser.error("Please provide a valid recipe exported by EvoCanvas.")

    image = render_from_recipe(data)
    args.output.write_bytes(encode_png(image))


if __name__ == "__main__":
    main()
