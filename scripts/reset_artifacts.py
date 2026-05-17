from __future__ import annotations

import shutil
from pathlib import Path


def main() -> None:
    artifacts = Path("artifacts")
    if artifacts.exists():
        shutil.rmtree(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / ".gitkeep").write_text("", encoding="utf-8")
    print("Reset artifacts folder.")


if __name__ == "__main__":
    main()
