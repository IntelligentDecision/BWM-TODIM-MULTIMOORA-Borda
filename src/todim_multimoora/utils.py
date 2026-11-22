"""Logging utilities shared by the evaluation pipeline and the ablation study."""

from __future__ import annotations

import datetime as dt
from pathlib import Path


class ResultLogger:
    """Print results to the console and persist them to a result file."""

    def __init__(self, output_dir: Path, file_prefix: str) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = output_dir / f"{file_prefix}_{timestamp}.txt"

    def write(self, content: object = "", title: str | None = None) -> None:
        """Print content and append it to the result file."""
        lines: list[str] = []

        if title:
            lines.append(f"\n=== {title} ===")
        lines.append(str(content))

        for line in lines:
            print(line)

        with self.file_path.open("a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
