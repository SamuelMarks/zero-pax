"""AST-based static typing and anti-reflection CLI entrypoint for zero-pax."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.lint_typing_and_hacks import main

__all__ = ["main"]


if __name__ == "__main__":
    sys.exit(main())
