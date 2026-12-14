"""Rebuild frozen source tables and the local ML weights from NHTSA releases."""

from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlretrieve
import argparse, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import redact, dump, digest

SOURCES = {
    "complaints": "cmpl/COMPLAINTS_RECEIVED_2020-2024.zip",
    "investigations": "inv/FLAT_INV.zip",
    "recalls": "rcl/FLAT_RCL_POST_2010.zip",
}
MAKES = {"HONDA", "FORD", "TOYOTA"}
YEARS = {"2017", "2018", "2019"}
# Train only on other vehicle lines. Honda CR-V and Accord are reserved for the development pilot.
TEST_MODELS = set(
    "EXPLORER|ECOSPORT|FOCUS|FUSION|FUSION HYBRID|RIDGELINE|PILOT|FLEX|F-150|EDGE|RAV4|INSIGHT|PASSPORT|EXPEDITION|CAMRY|HIGHLANDER|SIENNA|CIVIC|FIT|MUSTANG|ODYSSEY|YARIS|COROLLA|HR-V|CR-V|ACCORD|ACCORD HYBRID".split(
        "|"
    )
)


def rows(path):
    with ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".txt")]
        if len(names) != 1:
            raise ValueError(f"Unexpected members in {path}")
        with z.open(names[0]) as source:
            for line in source:
                try:
                    s = line.decode("utf-8")
                except UnicodeDecodeError:
                    s = line.decode("cp1252", errors="replace")
                yield [x.strip() for x in s.rstrip("\r\n").split("\t")]


def source_tables(raw):
    paths = {}
    manifest = {}
    for key, tail in SOURCES.items():
        p = raw / Path(tail).name
        if not p.exists():
            tmp = p.with_suffix(".part")
            urlretrieve("https://static.nhtsa.gov/odi/ffdd/" + tail, tmp)
            tmp.replace(p)
        paths[key] = p
        manifest[key] = {
            "url": "https://static.nhtsa.gov/odi/ffdd/" + tail,
            "sha256": digest(p),
        }
    records = {}
    for a in rows(paths["complaints"]):
        if a[3] not in MAKES or a[5] not in YEARS or not a[1].isdigit():
            continue
        k = (a[1], a[3], a[4], a[5])
        if k not in records:
            records[k] = dict(
                id=a[1],
                make=a[3],
                model=a[4],
                year=a[5],
                received=a[16],
                added=a[15],
                crash=a[6],
                fire=a[8],
                injured=a[9],
                deaths=a[10],
                text=redact(a[19]),
                components=[],
            )
        record = records[k]
        if a[11] not in record["components"]:
            record["components"].append(a[11])
    inv = [
        dict(
            inv=a[0],
            make=a[1],
            model=a[2],
            year=a[3],
            component=a[4],
            opened=a[6],
            closed=a[7],
            campaign=a[8],
            subject=a[9],
        )
        for a in rows(paths["investigations"])
        if a[1] in MAKES and a[3] in YEARS
    ]
    recalls = [
        dict(
            id=a[1],
            make=a[2],
            model=a[3],
            year=a[4],
            component=a[6],
            available=max(a[15], a[16]),
            description=redact(a[19]),
        )
        for a in rows(paths["recalls"])
        if a[2] in MAKES and a[4] in YEARS and a[15] and a[16]
    ]
    return list(records.values()), inv, recalls, manifest


def parse_pdf(path, doc):
    import pymupdf

    chunks = []
    qa = []
    headings = [
        (
            "ACTION",
            r"^(?:ACTION\s*/\s*SUMMARY|ACTION SUMMARY|SUMMARY(?: OF INVESTIGATION)?\s*:|Action:\s|Summary:\s)",
        ),
        ("FAILURE REPORT", r"^FAILURE REPORT"),
        ("PRODUCT", r"^MANUFACTURER\s*(?:&|AND)|^Investigation Information"),
        ("COMPLAINT IDS", r"^ODI (?:Report|Number|Identification)"),
    ]
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, 1):
            text = page.get_text(sort=True)
            native_chars = len(text.strip())
            method = "native"
            if native_chars < 45:
                import subprocess

                # A page may be a scanned image inside a mostly digital document.
                raster = page.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5))
                text = subprocess.run(
                    ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6"],
                    input=raster.tobytes("png"),
                    capture_output=True,
                    check=True,
                ).stdout.decode("utf-8")
                method = "ocr"
            lines = [s.strip() for s in text.splitlines() if s.strip()]
            qa.append(
                dict(
                    doc=doc["doc"],
                    page=i,
                    native_characters=native_chars,
                    method=method,
                    characters=sum(map(len, lines)),
                )
            )
            section = "PAGE TEXT"
            words = []

            def flush():
                for j in range(0, len(words), 105):
                    text = " ".join(words[j : j + 125])
                    if text:
                        chunks.append(
                            dict(
                                doc=doc["doc"],
                                inv=doc["inv"],
                                page=i,
                                section=section,
                                text=redact(text),
                                available=doc["available"],
                            )
                        )

            for line in lines:
                new = next((k for k, p in headings if re.search(p, line, re.I)), None)
                if new and new != section:
                    flush()
                    words = []
                    section = new
                words.extend(line.split())
            flush()
    return chunks, qa


def build(raw, out):
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    records, inv, recalls, manifest = source_tables(raw)
    dump(out / "investigations.json", inv)
    dump(out / "recalls.json", recalls)
    from fit_classifier import fit

    fit(raw, out)
    manifest["training"] = {
        "details": "classifier_audit.json",
        "url": "https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2015-2019.zip",
    }
    docs = json.loads((ROOT / "data/documents.json").read_text())
    chunks = []
    pages = []
    for d in docs:
        p = raw / d["url"].split("/")[-1]
        if not p.exists():
            urlretrieve(d["url"], p)
        if digest(p) != d["sha256"]:
            raise ValueError(f"PDF version changed: {p.name}")
        c, q = parse_pdf(p, d)
        chunks.extend(c)
        pages.extend(q)
    dump(out / "chunks.json", chunks)
    dump(out / "pages.json", pages)
    dump(out / "sources.json", manifest)
    return records, inv, recalls


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Choose an empty output directory.")
    build(args.raw, args.out)
