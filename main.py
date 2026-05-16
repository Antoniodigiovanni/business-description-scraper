from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.runner import run


def main() -> None:
    cfg = load_config(Path("config.yaml"))
    run(cfg)


if __name__ == "__main__":
    main()
