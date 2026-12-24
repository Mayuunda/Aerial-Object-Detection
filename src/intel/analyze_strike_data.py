from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def num(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def main() -> None:
    path = ROOT / "missile_attacks_daily.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    totals = {"launched": 0.0, "destroyed": 0.0}
    by_year = defaultdict(lambda: {"launched": 0.0, "destroyed": 0.0})
    by_model = defaultdict(lambda: {"launched": 0.0, "destroyed": 0.0})
    launch_places = Counter()

    for row in rows:
        launched = num(row["launched"])
        destroyed = num(row["destroyed"])
        year = row["time_start"][:4]
        model = row["model"].strip()
        place = row["launch_place"].strip()

        totals["launched"] += launched
        totals["destroyed"] += destroyed
        if launched:
            by_year[year]["launched"] += launched
            by_year[year]["destroyed"] += destroyed
            by_model[model]["launched"] += launched
            by_model[model]["destroyed"] += destroyed
        if place:
            launch_places[place] += 1

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "day1_intel_summary.txt"

    lines: list[str] = []
    lines.append(f"rows={len(rows)}")
    lines.append(f"launched={totals['launched']:.0f}")
    lines.append(f"destroyed={totals['destroyed']:.0f}")
    rate = f"{totals['destroyed'] / totals['launched']:.3f}" if totals["launched"] else "n/a"
    lines.append(f"interception_rate={rate}")
    lines.append("")
    lines.append("yearly_totals:")
    for year in sorted(by_year):
        launched = by_year[year]["launched"]
        destroyed = by_year[year]["destroyed"]
        lines.append(
            f"  {year}: launched={launched:.0f} destroyed={destroyed:.0f} rate={destroyed / launched:.3f}"
        )
    lines.append("")
    lines.append("top_models_by_launch_volume:")
    for model, stats in sorted(by_model.items(), key=lambda item: item[1]["launched"], reverse=True)[:15]:
        launched = stats["launched"]
        destroyed = stats["destroyed"]
        lines.append(
            f"  {model}: launched={launched:.0f} destroyed={destroyed:.0f} rate={destroyed / launched:.3f}"
        )
    lines.append("")
    lines.append("top_launch_places:")
    for place, count in launch_places.most_common(10):
        lines.append(f"  {place}: {count}")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
