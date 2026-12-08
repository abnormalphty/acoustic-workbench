"""Start the workbench on loopback. Use --port to select another local port."""

import argparse


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run("server.app:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
