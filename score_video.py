"""Score a competition video: python score_video.py <YouTube URL or video file>"""
import argparse
import sys

from src.video.pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="YouTube URL or path to a video file")
    parser.add_argument("--output", default="output", help="folder for results (default: output)")
    parser.add_argument("--title", help="title on the SVGs (default: the video's title)")
    args = parser.parse_args()
    try:
        run(args.source, args.output, args.title)
    except ValueError as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
