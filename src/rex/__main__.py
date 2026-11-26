"""Allow running REX via `python3 -m rex`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
