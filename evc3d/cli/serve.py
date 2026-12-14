"""Start the local simulation explorer."""

import argparse
from pathlib import Path


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "serve", help="Browse evolution runs and simulate creatures in a web browser.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="Run directory tree.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address. Use a trusted network only, no authentication.")
    parser.add_argument("--port", default=8080, type=int, help="HTTP and WebSocket port.")
    return parser


def validate(args):
    if not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    if args.runs.exists() and not args.runs.is_dir():
        raise ValueError("--runs must be a directory")


def run(args):
    try:
        import uvicorn
        from ..web import create_app
    except ImportError as exc:
        raise SystemExit("Install the web dependencies with pip install -e '.[web]'") from exc

    uvicorn.run(create_app(args.runs, args.host), host=args.host, port=args.port,
                proxy_headers=False, ws_max_size=16 * 1024**2)
