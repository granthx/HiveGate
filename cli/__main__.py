"""Run the HiveGate Terminal Console via `python -m cli`."""

from __future__ import annotations

import sys

from .console import launch_console

if __name__ == "__main__":
    sys.exit(launch_console())
