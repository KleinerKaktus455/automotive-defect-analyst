"""Select the latest distinct complaints in an as-of scope, then run the analyst."""

import argparse, sys
from pathlib import Path
from datetime import datetime
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyst import Analyst
from common import redact
from prepare import rows


def select(path, make, model, year, component, as_of, n):
    if not 2 <= n <= 12:
        raise ValueError("Batch size must be between 2 and 12")
    datetime.strptime(as_of, "%Y%m%d")
    chosen = {}
    for a in rows(path):
        if (a[3], a[4], a[5], a[11]) != (make, model, year, component):
            continue
        if not (
            a[1].isdigit()
            and a[15]
            and a[16]
            and max(a[15:17]) <= as_of
            and a[19].strip()
        ):
            continue
        chosen[a[1]] = dict(
            id=a[1],
            make=make,
            model=model,
            year=year,
            added=a[15],
            received=a[16],
            crash=a[6],
            fire=a[8],
            injured=a[9],
            deaths=a[10],
            text=redact(a[19]),
        )
    return sorted(chosen.values(), key=lambda x: (x["received"], x["id"]))[-n:]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("make", "model", "year", "component", "as-of", "question"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--version", choices=("baseline", "v1", "v2"), default="v2")
    a = p.parse_args()
    make, model, component = [x.upper() for x in (a.make, a.model, a.component)]
    batch = select(a.archive, make, model, a.year, component, a.as_of, a.n)
    c = dict(
        id="custom",
        make=make,
        model=model,
        year=a.year,
        as_of=a.as_of,
        question=a.question,
        component=component,
        complaint_ids=[r["id"] for r in batch],
        records=batch,
    )
    engine = Analyst(a.models)
    try:
        print(json.dumps(engine.analyze(c, a.version)[0], indent=2))
    finally:
        engine.save_trace()
