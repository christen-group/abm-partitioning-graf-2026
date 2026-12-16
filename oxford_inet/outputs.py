from __future__ import annotations

import csv
from pathlib import Path

from .config import FIGURE_FOLDER, TABLE_FOLDER


def clear_previous_outputs() -> None:
    """Remove CSV and PNG files created by earlier application runs."""
    output_specs = ((TABLE_FOLDER, {".csv"}), (FIGURE_FOLDER, {".png"}))

    for output_folder, allowed_suffixes in output_specs:
        if not output_folder.exists():
            continue

        for output_path in output_folder.iterdir():
            if output_path.is_file() and output_path.suffix.lower() in allowed_suffixes:
                output_path.unlink()


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write result dictionaries to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(mode="w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()
        for result_row in rows:
            csv_writer.writerow({name: result_row.get(name) for name in fieldnames})
