"""Watch a match and see each arrow land on the target: python live.py"""
import argparse
import sys
import webbrowser

from src.web.server import Server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--videos", default="output/videos", help="folder for downloaded videos")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()
    server = Server(args.port, args.videos)
    address = f"http://localhost:{args.port}"
    print(f"Open {address}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
