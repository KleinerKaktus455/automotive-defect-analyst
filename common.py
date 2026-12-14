from pathlib import Path
import hashlib, json, re
from sklearn.feature_extraction.text import HashingVectorizer

classes = (
    "brakes",
    "engine",
    "transmission",
    "visibility",
    "body",
    "electrical",
    "steering",
    "restraint",
    "fuel",
    "other",
)
roots = {
    "brakes": (
        "SERVICE BRAKES",
        "FORWARD COLLISION",
        "PARKING BRAKE",
        "AUTOMATIC EMERGENCY",
    ),
    "engine": ("ENGINE", "VEHICLE SPEED CONTROL"),
    "transmission": ("POWER TRAIN",),
    "visibility": ("VISIBILITY", "BACK OVER", "EXTERIOR LIGHT"),
    "body": ("STRUCTURE", "LATCHES"),
    "electrical": ("ELECTRICAL",),
    "steering": ("STEERING", "LANE DEPARTURE"),
    "restraint": ("AIR BAG", "SEAT BELT", "SEATS"),
    "fuel": ("FUEL", "FUEL/PROPULSION"),
}


def category(component):
    return next(
        (k for k, p in roots.items() if component.upper().startswith(p)), "other"
    )


def redact(text):
    patterns = [
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\w)",
        r"(?i)\b[A-HJ-NPR-Z0-9]{17}\b",
        r"(?i)https?://\S+",
        r"(?i)\b\d{1,5}\s+(?:[a-z]+\s+){1,4}(?:street|avenue|boulevard|road|drive)\b",
    ]
    for p in patterns:
        text = re.sub(p, "[redacted]", text)
    return " ".join(text.split())


def hash_vectorizer():
    return HashingVectorizer(
        n_features=2**15,
        ngram_range=(1, 2),
        alternate_sign=False,
        norm=None,
        stop_words="english",
    )


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
