"""Three worked examples including supporting passages. Run from a warmed model cache."""

import argparse, time
from pathlib import Path
from analyst import Analyst, ROOT, read


def demonstrate(model_dir):
    engine = Analyst(model_dir)
    cases = {c["id"]: c for c in read("cases.json")}
    for label, case_id in (
        ("Investigate a campaign link", "B08"),
        ("Inspect a conflicting match", "B12"),
        ("Decline an unsupported question", "B41"),
    ):
        c = cases[case_id]
        print("\n" + label, flush=True)
        print(
            c["make"],
            c["model"],
            c["year"],
            "| Evidence date",
            c["as_of"],
            "|",
            case_id,
            flush=True,
        )
        print(c["question"], flush=True)
        for r in engine.sql.complaints(c["complaint_ids"]):
            print("  ODI", r["id"], r["text"][:150], flush=True)
        start = time.perf_counter()
        a, _ = engine.analyze(c)
        print(
            "Recommendation:",
            a["recommendation"] or a["reason"],
            "|",
            round(time.perf_counter() - start, 2),
            "s",
            flush=True,
        )
        for cit in a["citations"]:
            if cit["type"] != "complaint":
                print(" ", cit["type"], cit["id"], cit["url"], flush=True)
        if case_id == "B12":
            print(
                "Review: the reference campaign is 26V237000. Check the mechanism before accepting a link.",
                flush=True,
            )

    engine.save_trace()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    demonstrate(p.parse_args().models)
