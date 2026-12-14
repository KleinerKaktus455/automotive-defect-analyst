"""Fit on older ODI records, calibrate on disjoint 2020 complaints and confirm on 2024."""

from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyst import keywords, MLTool
from common import classes, category, redact, hash_vectorizer, dump, digest
from prepare import rows, TEST_MODELS, MAKES


def extract(path, part, exclude):
    rec = {}
    for a in rows(path):
        if a[3] not in MAKES or not a[5].isdigit() or a[1] in exclude or not a[19]:
            continue
        y = int(a[5])
        if part == "train":
            if (
                a[4] in TEST_MODELS
                or not 2010 <= y <= 2019
                or max(a[15:17]) > "20191231"
            ):
                continue
        elif part == "calibrate":
            if (
                a[4] in TEST_MODELS
                or not 2017 <= y <= 2019
                or not "20200101" <= max(a[15:17]) <= "20201231"
            ):
                continue
        elif not (
            a[4] in TEST_MODELS - {"CR-V", "ACCORD", "ACCORD HYBRID"}
            and 2017 <= y <= 2019
            and "20241001" <= a[16] <= "20241231"
        ):
            continue
        if a[1] not in rec:
            rec[a[1]] = [a[19], set()]
        rec[a[1]][1].add(category(a[11]))
    ids = sorted(
        rec, key=lambda k: hashlib.sha256(("ODI2026:" + k).encode()).hexdigest()
    )
    if part == "confirm":
        ids = ids[:500]
    texts = [redact(rec[i][0])[:320] for i in ids]
    labels = np.array([[k in rec[i][1] for k in classes] for i in ids])
    return ids, texts, labels


def fit(raw, out):
    old = raw / "COMPLAINTS_RECEIVED_2015-2019.zip"
    new = raw / "COMPLAINTS_RECEIVED_2020-2024.zip"
    if not old.exists():
        from urllib.request import urlretrieve

        urlretrieve("https://static.nhtsa.gov/odi/ffdd/cmpl/" + old.name, old)
    excluded = set(json.loads((ROOT / "data/complaints.json").read_text())) | {
        "11436432",
        "11436764",
        "11442480",
        "11442676",
        "11450597",
    }
    train, xt, yt = extract(old, "train", excluded)
    cal, xc, yc = extract(new, "calibrate", excluded | set(train))
    tx = hash_vectorizer()
    tf = TfidfTransformer()
    xtm = tf.fit_transform(tx.transform(xt))
    xcm = tf.transform(tx.transform(xc))
    co = []
    bi = []
    weights = []
    thresholds = []
    literal = np.array([[k in keywords(t) for k in classes] for t in xc], dtype=float)
    for j, k in enumerate(classes):
        clf = LogisticRegression(
            C=5, max_iter=400, solver="liblinear", random_state=17
        ).fit(xtm, yt[:, j])
        co.append(clf.coef_[0])
        bi.append(clf.intercept_[0])
        proba = clf.predict_proba(xcm)[:, 1]
        best = None
        for w in (0, 0.15, 0.3, 0.45):
            score = (1 - w) * proba + w * literal[:, j]
            for t in np.arange(0.15, 0.66, 0.05):
                pred = score >= t
                metric = (
                    2 * (pred & yc[:, j]).sum() / max(1, pred.sum() + yc[:, j].sum())
                )
                if best is None or metric > best[0]:
                    best = (metric, w, float(t))
        weights.append(best[1])
        thresholds.append(best[2])
    np.savez_compressed(
        out / "ml.npz",
        idf=tf.idf_,
        coef=co,
        intercept=bi,
        weights=weights,
        thresholds=thresholds,
    )
    # This independent audit is scored only after thresholds are fixed.
    ids, xa, ya = extract(new, "confirm", excluded | set(cal) | set(train))
    ml = MLTool(out / "ml.npz")

    def score(p):
        return dict(
            macro_f1=round(f1_score(ya, p, average="macro", zero_division=0), 4),
            micro_f1=round(f1_score(ya, p, average="micro", zero_division=0), 4),
        )

    pred_kw = np.array([[k in keywords(t) for k in classes] for t in xa])
    pred_ml = np.array([[k in ml.classify(t) for k in classes] for t in xa])
    audit = dict(
        training_release_sha256=digest(old),
        train_n=len(train),
        calibration_n=len(cal),
        confirmation_n=len(ids),
        split_overlap=0,
        confirmation_ids=ids,
        keyword=score(pred_kw),
        calibrated_ml=score(pred_ml),
    )
    dump(out / "classifier_audit.json", audit)
    print({k: v for k, v in audit.items() if k != "confirmation_ids"}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    fit(a.raw, a.out)
