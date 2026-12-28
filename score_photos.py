"""Score photos from one phone near the target: python score_photos.py <folder>

The first photo shows the empty target. Each photo after it shows one more arrow.
"""
import argparse
import sys

from src.video.photos import score_photos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="folder with the photos, numbered in the order they were taken")
    parser.add_argument("--output", default="output", help="folder for results (default: output)")
    args = parser.parse_args()
    try:
        result = score_photos(args.folder, args.output)
    except ValueError as error:
        sys.exit(f"Error: {error}")
    for a in result["arrows"]:
        print(f'{a["photo"]}: {"not found" if a["score"] is None else a["score"]}')
    print(*result["warnings"], sep="\n")
    print("Total", sum(a["score"] or 0 for a in result["arrows"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
