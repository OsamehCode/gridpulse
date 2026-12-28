"""Allow ``python -m gridpulse`` to run the CLI report."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
