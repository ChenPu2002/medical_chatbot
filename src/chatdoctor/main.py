"""Application entry point for ChatDoctor."""

from __future__ import annotations

import sys

from chatdoctor.gui import launch_app


def main() -> int:
    """Launch the ChatDoctor desktop GUI."""
    return launch_app()


if __name__ == "__main__":
    sys.exit(main())
