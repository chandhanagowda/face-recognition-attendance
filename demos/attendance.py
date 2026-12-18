"""Show attendance records (Phase 10). Attendance is marked by `python -m demos.recognize`.

Run:
    python -m demos.attendance                      today's attendance
    python -m demos.attendance --date 2026-01-05    one day
    python -m demos.attendance --history [--search asha] [--limit 50]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

from app.database.database import Database
from app.services.attendance_service import AttendanceService, local_time
from demos import run_demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD (default: today)")
    parser.add_argument("--history", action="store_true", help="all days, newest first")
    parser.add_argument("--search", help="filter by name")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    service = AttendanceService(Database())
    if args.history:
        records, title = service.history(search=args.search, limit=args.limit), "Attendance history"
    else:
        day = args.date or date.today()
        records, title = service.for_day(day, search=args.search), f"Attendance on {day:%d %b %Y}"

    print(f"{title}: {len(records)} record(s)")
    if records:
        print(f"{'Name':<25} {'Date':<12} {'Time':<9} {'Similarity':>10}  Status")
        for r in records:
            ts = local_time(r.timestamp)
            print(f"{r.name:<25} {ts:%Y-%m-%d}   {ts:%I:%M %p} {r.similarity_score:>10.2f}  {r.status}")


if __name__ == "__main__":
    sys.exit(run_demo(main))
