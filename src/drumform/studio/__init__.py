"""The local Drumform instrument. Import the server lazily for CLI startup."""

from pathlib import Path


def arguments(subcommands):
    p = subcommands.add_parser("studio", help="Run the local Drumform instrument")
    p.add_argument("--port", type=int, default=8788)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=1, help="CPU inference threads")
    p.add_argument(
        "--kits", type=Path, help="Folder for validated one-instrument adapters"
    )
    p.add_argument(
        "--open", action="store_true", help="Open the local instrument in a browser"
    )
    p.add_argument(
        "--idle",
        type=int,
        default=600,
        help="Unload the model after this many idle seconds, 0 keeps it loaded",
    )
