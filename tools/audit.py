"""Verify frozen files, PDF anchors, time boundaries and held-out examples."""

from pathlib import Path
from datetime import datetime
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyst import read, vehicle, SQLTool
from common import dump, digest


def audit():
    docs = read("documents.json")
    pages = read("pages.json")
    chunks = read("chunks.json")
    cases = read("cases.json")
    records = read("complaints.json")
    gold = {g["id"]: g for g in read("gold.json")}
    sql = SQLTool()
    for d in docs:
        assert digest(ROOT / "data/pdfs" / d["url"].split("/")[-1]) == d["sha256"]
    index = {(c["doc"], c["section"], c["page"]) for c in chunks}
    seen = set()
    dates = lambda s: datetime.strptime(s, "%Y%m%d")
    for c in cases:
        g = gold[c["id"]]
        for i in c["complaint_ids"]:
            assert i not in seen
            seen.add(i)
            r = records[i]
            assert (
                vehicle(r) == vehicle(c)
                and max(r["received"], r["added"]) <= c["as_of"]
            )
        assert all((t["doc"], t["section"], t["page"]) in index for t in g["targets"])
        for t in g["targets"]:
            assert (
                next(d["available"] for d in docs if d["doc"] == t["doc"]) <= c["as_of"]
            )
        if g["systematic"] is True:
            assert 0 < (dates(g["opened"]) - dates(g["anchor"])).days <= 365
        if g["recall"]:
            assert g["recall"] in {r["id"] for r in sql.lookup(c)}
    assert len(cases) == len(gold) == 50 and len(seen) == 100
    assert seen.isdisjoint({"11436432", "11436764", "11442480", "11442676", "11450597"})
    assert seen.isdisjoint(read("classifier_audit.json")["confirmation_ids"])
    anchors = {
        "PE23001": "windshield trim",
        "PE23015": "oil pressure",
        "PE24027": "loss of braking",
        "PE25002": "downshift",
        "RQ24013": "connecting rod",
        "PE22003": "278 complaints",
        "EA24002": "pe22003",
        "PE21005": "thermal event",
    }
    checks = {}
    for inv, term in anchors.items():
        text = " ".join(
            c["text"]
            for c in chunks
            if c["inv"] == inv
            and c["doc"].startswith("INOA")
            and c["page"] == 1
            and c["section"] == "ACTION"
        ).lower()
        checks[inv] = term in text
    assert all(checks.values()), checks
    return dict(
        pdf_documents=len(docs),
        physical_pages=len(pages),
        chunks=len(chunks),
        pages_with_native_text=sum(q["native_characters"] >= 45 for q in pages),
        pages_with_readable_text=sum(q["characters"] >= 45 for q in pages),
        ocr_pages=sum(q["method"] == "ocr" for q in pages),
        anchor_checks=checks,
        distinct_cases=len(cases),
        distinct_complaints=len(seen),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    result = audit()
    print(json.dumps(result, indent=2))
    if args.out:
        dump(args.out, result)
