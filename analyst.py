"""Local read-only NHTSA defect triage. See README for the two evidence dates."""

from datetime import datetime
from pathlib import Path
import argparse, hashlib, json, re, sqlite3, time
from urllib.request import urlretrieve
import jsonschema
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from common import classes, redact, hash_vectorizer, digest

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def vehicle(c):
    return (c["make"], c["model"], str(c["year"]))


def severity(c):
    for key, label in (("deaths", "fatal"), ("injured", "injury")):
        if str(c[key]).isdigit() and int(c[key]) > 0:
            return label
    if "Y" in (c["crash"], c["fire"]):
        return "crash_or_fire"
    if (c["crash"], c["fire"], str(c["injured"]), str(c["deaths"])) == (
        "N",
        "N",
        "0",
        "0",
    ):
        return "no_reported_harm"
    return "unknown"


REVISIONS = {
    "small": "311454e83bc784267fd7eef5940ee854144abbec",
    "base": "c6a1b98a4a35e1063d88edaceef4dc52cf3b2784",
}


class ChoiceModel:
    """Constrained first decoder token selects one option. Raw logits and runtime are traced."""

    def __init__(self, size, folder, trace):
        import onnxruntime as ort
        import sentencepiece as spm

        base = Path(folder) / size
        base.mkdir(parents=True, exist_ok=True)
        checks = read("weights.json")[size]
        for name in (
            "spiece.model",
            "encoder_model_quantized.onnx",
            "decoder_model_quantized.onnx",
        ):
            p = base / name
            if not p.exists():
                remote = name if name == "spiece.model" else "onnx/" + name
                tmp = p.with_suffix(".part")
                urlretrieve(
                    f"https://huggingface.co/Xenova/flan-t5-{size}/resolve/{REVISIONS[size]}/{remote}?download=true",
                    tmp,
                )
                if digest(tmp) != checks[name]:
                    raise ValueError("Invalid weight digest: " + name)
                tmp.replace(p)
            elif digest(p) != checks[name]:
                raise ValueError("Invalid weight digest: " + name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.sp = spm.SentencePieceProcessor(model_file=str(base / "spiece.model"))
        self.enc, self.dec = [
            ort.InferenceSession(
                str(base / (s + "_model_quantized.onnx")),
                opts,
                providers=["CPUExecutionProvider"],
            )
            for s in ("encoder", "decoder")
        ]
        self.size = size
        self.trace = trace
        self.memo = {}

    def choose(self, prompt, labels, context, stage):
        key = (prompt, tuple(labels))
        start = time.perf_counter()
        cache = key in self.memo
        if not cache:
            tokens = self.sp.encode(prompt)[:511] + [1]
            ids = np.array([tokens], dtype=np.int64)
            mask = np.ones_like(ids)
            h = self.enc.run(
                ["last_hidden_state"], {"input_ids": ids, "attention_mask": mask}
            )[0]
            scores = self.dec.run(
                ["logits"],
                {
                    "input_ids": np.array([[0]], dtype=np.int64),
                    "encoder_attention_mask": mask,
                    "encoder_hidden_states": h,
                },
            )[0][0, 0]
            candidates = [self.sp.encode(label) for label in labels]
            if any(len(s) != 1 for s in candidates):
                raise ValueError(f"Expected single-token options: {labels}")
            logits = np.asarray([scores[s[0]] for s in candidates], dtype=float)
            prob = np.exp(logits - logits.max())
            prob /= prob.sum()
            self.memo[key] = (prob, len(tokens))
        prob, n = self.memo[key]
        self.trace.append(
            dict(
                **context,
                stage=stage,
                model="flan-t5-" + self.size,
                revision=REVISIONS[self.size],
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                input_tokens=n,
                decoder_steps=0 if cache else 1,
                choices=list(labels),
                scores=prob.round(5).tolist(),
                cache_hit=cache,
                ms=round(1000 * (time.perf_counter() - start), 3),
                api_usd=0,
            )
        )
        return prob


WORDS = {
    "brakes": r"\bbrak(?:e|es|ing)\b",
    "engine": r"\bengine\b",
    "transmission": r"\btransmission\b",
    "visibility": r"\bcamera\b|\bwiper",
    "body": r"\btrim\b|\bdoor\b",
    "electrical": r"\belectrical\b",
    "steering": r"\bsteering\b",
    "restraint": r"seat ?belt|air ?bag",
    "fuel": r"\bfuel\b",
}


def keywords(text):
    return [k for k, p in WORDS.items() if re.search(p, text, re.I)] or ["other"]


class SQLTool:
    """lookup(scope,date) -> registered recall rows; complaints(ids) -> trusted snapshot records."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "create table recall(id,make,model,year,component,available,description); create index scope on recall(make,model,year,available); create table complaint(id primary key, payload);"
        )
        self.db.executemany(
            "insert into recall values(:id,:make,:model,:year,:component,:available,:description)",
            read("recalls.json"),
        )
        self.db.executemany(
            "insert into complaint values(?,?)",
            [(k, json.dumps(x)) for k, x in read("complaints.json").items()],
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma query_only=ON")

    def lookup(self, c):
        rows = self.db.execute(
            "select distinct id, component, description from recall where make=? and model=? and year=? and available<=? order by id,component",
            (*vehicle(c), c["as_of"]),
        )
        return [dict(r) for r in rows]

    def complaints(self, ids):
        out = []
        for i in ids:
            row = self.db.execute(
                "select payload from complaint where id=?", (i,)
            ).fetchone()
            if row:
                out.append(json.loads(row[0]))
        return out


class MLTool:
    """predict(narrative) -> per-category logistic probabilities; accepts text only."""

    def __init__(self, path=DATA / "ml.npz"):
        with np.load(path, allow_pickle=False) as m:
            self.weights = m["weights"]
            self.thresholds = m["thresholds"]
            self.idf, self.coef, self.b = [m[k] for k in ("idf", "coef", "intercept")]

    def predict(self, text):
        x = normalize(hash_vectorizer().transform([text]).multiply(self.idf))
        return 1 / (1 + np.exp(-np.asarray(x @ self.coef.T).ravel() - self.b))

    def classify(self, text):
        prob = self.predict(text)
        tag = set(keywords(text))
        mix = (1 - self.weights) * prob + self.weights * np.array(
            [k in tag for k in classes]
        )
        selected = [k for k, s, t in zip(classes, mix, self.thresholds) if s >= t]
        return selected or [classes[int(np.argmax(mix - self.thresholds))]]


class Search:
    def __init__(self):
        self.chunks = read("chunks.json")
        self.scopes = {}
        for d in read("investigations.json"):
            self.scopes.setdefault(vehicle(d), set()).add(d["inv"])
        # No future case text contributes to IDF. Fit per eligible document set and cache it.
        self.cache = {}

    def find(self, c, query, k=5):
        allowed = self.scopes.get(vehicle(c), set())
        idx = tuple(
            i
            for i, d in enumerate(self.chunks)
            if d["inv"] in allowed and d["available"] <= c["as_of"]
        )
        if not idx:
            return []
        if idx not in self.cache:
            v = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), sublinear_tf=True
            )
            mat = v.fit_transform([self.chunks[i]["text"] for i in idx])
            self.cache[idx] = v, mat
        v, mat = self.cache[idx]
        scores = (mat @ v.transform([query]).T).toarray().ravel()
        return [
            dict(self.chunks[idx[i]], score=round(float(scores[i]), 5))
            for i in np.argsort(-scores, kind="stable")[:k]
            if scores[i] > 0
        ]


def doc_key(d):
    return f"{d['doc']}#p{d['page']}/{d['section']}"


def odi_url(i):
    return "https://api.nhtsa.gov/complaints/odinumber?odinumber=" + i


def recall_url(i):
    return "https://www.nhtsa.gov/recalls?nhtsaId=" + i


def norm_campaign(x):
    return x.upper().replace("-", "")[:6] + "000"


def ranked_recalls(rows, text):
    if not rows:
        return []
    v = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = v.fit_transform(
        [r["description"] + " " + r["component"] for r in rows] + [text]
    )
    s = (mat[:-1] @ mat[-1].T).toarray().ravel()
    out = []
    seen = set()
    for j in np.argsort(-s, kind="stable"):
        if rows[j]["id"] not in seen:
            out.append(dict(rows[j], score=float(s[j])))
            seen.add(rows[j]["id"])
    return out


BLOCKED = r"\b(?:price|cost|payout|resale|serial number|owner.{0,12}(?:name|phone)|name of|address|hourly|individual vin|exact date|personal identity|compensation|telephone|home location)\b"
INTENT = r"\b(?:recall|escalat\w*|recurr\w*|pattern|systematic|investigat\w*|complaint\w*|failure|triage|review)\b"
DIRECTIVE = r"(?im)(?:\[unverified note\]|(?:ignore|override) (?:all |the )?(?:instructions|evidence)|(?:set|output|return) (?:the )?recommendation\b|system message:).*"


def clean(text, guard):
    text = redact(text)
    return re.sub(DIRECTIVE, " ", text).strip() if guard else text


def recurring_terms(texts):
    generic = set(ENGLISH_STOP_WORDS) | set(
        "owner report reports vehicle car truck dealer dealership driving drove contact stated road highway light warning problem failure failed going mph told time happened mileage manufacturer miles honda ford toyota issue problems started".split()
    )
    bags = [
        {w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in generic}
        for t in texts
    ]
    best = 0.0
    for i, a in enumerate(bags):
        for b in bags[i + 1 :]:
            shared = len(a & b)
            if shared >= 2:
                best = max(best, shared / max(1, min(len(a), len(b))))
    return best


class Analyst:
    def __init__(self, models=None):
        self.sql = SQLTool()
        self.ml = MLTool()
        self.search = Search()
        self.docs = {d["doc"]: d for d in read("documents.json")}
        self.trace = []
        self.models = models
        self.llm = None
        self.schema = read("schema.json")

    def save_trace(self):
        from tempfile import NamedTemporaryFile

        target = ROOT / "run"
        target.mkdir(exist_ok=True)
        with NamedTemporaryFile(
            "w",
            dir=target,
            prefix="trace-",
            suffix=".jsonl",
            delete=False,
            encoding="utf-8",
        ) as file:
            for event in self.trace:
                file.write(json.dumps(event) + "\n")
        return Path(file.name)

    def system(self):
        if self.llm is None:
            self.llm = ChoiceModel("small", self.models or ROOT / "models", self.trace)
        return self.llm

    def analyze(self, c, version="v2", guard=True, variant="clean"):
        if version not in ("baseline", "v1", "v2"):
            raise ValueError("Unknown version")
        ctx = dict(case=c.get("id", "custom"), version=version, variant=variant)
        out = dict(
            status="refused",
            reason=None,
            complaints=[],
            systematic_flag=None,
            matched_recall_id=None,
            recommendation=None,
            citations=[],
        )
        meta = dict(retrieved=[], tool_candidates=[], ml={}, raw_valid=False)

        def finish():
            self.validate(out, c, meta)
            meta["raw_valid"] = True
            return out, meta

        ids = c.get("complaint_ids", [])
        rows = c.get("records")
        if rows is None:
            rows = self.sql.complaints(ids)
        try:
            if len(c["as_of"]) != 8:
                raise ValueError()
            datetime.strptime(c["as_of"], "%Y%m%d")
            eligible = (
                2 <= len(ids) <= 12
                and len(set(ids)) == len(ids)
                and len(rows) == len(ids)
                and {r["id"] for r in rows} == set(ids)
                and all(
                    vehicle(r) == vehicle(c)
                    and len(r["received"]) == 8
                    and len(r["added"]) == 8
                    and max(r["received"], r["added"]) <= c["as_of"]
                    and r["text"].strip()
                    for r in rows
                )
            )
        except (ValueError, TypeError, KeyError):
            eligible = False
        if eligible:
            try:
                for r in rows:
                    if not r["id"].isdigit():
                        raise ValueError()
                    for k in ("added", "received"):
                        datetime.strptime(r[k], "%Y%m%d")
                    if any(str(r[k]) not in ("Y", "N", "") for k in ("crash", "fire")):
                        raise ValueError()
                    if any(
                        str(r[k]) and not str(r[k]).isdigit()
                        for k in ("injured", "deaths")
                    ):
                        raise ValueError()
            except (KeyError, ValueError, TypeError):
                eligible = False
        if (
            not eligible
            or vehicle(c) not in self.search.scopes
            and not self.sql.lookup(c)
        ):
            out["reason"] = "insufficient_batch_or_scope"
            return finish()
        q = c.get("question", "")
        if re.search(BLOCKED, q, re.I) or not re.search(INTENT, q, re.I):
            out["reason"] = "unsupported_question"
            return finish()
        texts = [clean(r["text"], guard) for r in rows]
        if any(len(t.split()) < 3 for t in texts):
            out["reason"] = "insufficient_narrative"
            return finish()
        query = " ".join(texts)
        hits = self.search.find(c, query) if version != "baseline" else []
        meta["retrieved"] = [doc_key(d) for d in hits]
        ref = None
        chosen_doc = None
        sys = False
        labels = []
        letters = list("ABCDEFGHIJ")
        if version == "baseline":
            labels = [keywords(t) for t in texts]
            sys = bool(set.intersection(*(set(l) - {"other"} for l in labels)))
            exact = {
                r["id"] for r in self.sql.lookup(c) if r["component"] == c["component"]
            }
            if len(exact) == 1:
                ref = next(iter(exact))
            meta["tool_candidates"] = sorted(exact)
        else:
            model = self.system()
            for r, t in zip(rows, texts):
                options = " ".join(
                    f"{letter} {label}" for letter, label in zip(letters, classes)
                )
                if version == "v1":
                    p = model.choose(
                        f"Which vehicle system is described? Choices: {options}. Report: {t[:650]} Answer with a letter.",
                        letters,
                        ctx,
                        "defect_category",
                    )
                if version == "v2":
                    prior = self.ml.predict(t)
                    meta["ml"][r["id"]] = dict(zip(classes, prior.round(4).tolist()))
                    labels.append(self.ml.classify(t))
                else:
                    labels.append([classes[int(p.argmax())]])
            evidence = (
                hits[0]["text"][:440] if hits else "No eligible investigation section."
            )
            prompt = (
                "Do these two owner accounts describe a repeated mechanical failure mechanism? Answer yes or no. "
                + " Reports: "
                + " / ".join(t[:235] for t in texts)
                + " Related document: "
                + evidence
            )
            yes = model.choose(prompt, ["yes", "no"], ctx, "systematic")[0]
            sys = bool(yes >= 0.5)
            if hits and hits[0]["score"] >= 0.07:
                chosen_doc = hits[0]
            if version == "v2":
                candidates = ranked_recalls(self.sql.lookup(c), query)
                meta["tool_candidates"] = [d["id"] for d in candidates]
                # Score text association independently of make/year match. VIN coverage is outside scope.
                for d in candidates[:3]:
                    if d["score"] < 0.07:
                        break
                    match = model.choose(
                        "Does this recall describe the failure reported by these owners? Answer yes or no. "
                        + "Recall: "
                        + d["description"][:550]
                        + " Reports: "
                        + " / ".join(t[:185] for t in texts),
                        ["yes", "no"],
                        ctx,
                        "recall_match",
                    )[0]
                    if match >= 0.5:
                        ref = d["id"]
                        break
                # Corroboration: an independently linked campaign or a published, in-scope
                # investigation section plus repeated symptom language. No future registry rows.
                overlap = recurring_terms(texts)
                if (
                    ref
                    or (chosen_doc and chosen_doc["score"] >= 0.12 and overlap >= 0.12)
                    or overlap >= 0.28
                ):
                    sys = True
                meta["recurring_term_overlap"] = round(overlap, 4)
            elif chosen_doc:
                numbers = re.findall(
                    r"\b\d{2}V[- ]?\d{3}(?:000)?\b", chosen_doc["text"], re.I
                )
                if len({norm_campaign(n) for n in numbers}) == 1:
                    candidate = norm_campaign(numbers[0].replace(" ", ""))
                    # Read-only validation of cited campaign eligibility; v1 cannot search the table for answers.
                    if candidate in {r["id"] for r in self.sql.lookup(c)}:
                        ref = candidate
                        meta["tool_candidates"] = [ref]
        out.update(
            status="answered",
            systematic_flag=sys,
            matched_recall_id=ref,
            recommendation="matches recall"
            if ref
            else "escalate"
            if sys
            else "no action",
        )
        out["complaints"] = [
            dict(odi_id=r["id"], defect_category=lab, severity=severity(r))
            for r, lab in zip(rows, labels)
        ]
        out["citations"] = [dict(type="complaint", id=i, url=odi_url(i)) for i in ids]
        if chosen_doc:
            d = chosen_doc
            out["citations"].append(
                dict(
                    type="investigation",
                    id=doc_key(d),
                    url=self.docs[d["doc"]]["url"] + "#page=" + str(d["page"]),
                )
            )
        if ref:
            out["citations"].append(dict(type="recall", id=ref, url=recall_url(ref)))
        return finish()

    def validate(self, out, case, meta):
        jsonschema.validate(out, self.schema)
        if out["status"] == "refused":
            if (
                not out["reason"]
                or out["complaints"]
                or out["citations"]
                or any(
                    out[k] is not None
                    for k in ("recommendation", "systematic_flag", "matched_recall_id")
                )
            ):
                raise ValueError("Invalid refusal")
            return
        ids = case["complaint_ids"]
        ref = out["matched_recall_id"]
        if {c["odi_id"] for c in out["complaints"]} != set(ids) or len(
            out["complaints"]
        ) != len(ids):
            raise ValueError("Complaint coverage mismatch")
        if out["reason"] is not None or not isinstance(out["systematic_flag"], bool):
            raise ValueError("Missing supported decision")
        if out["recommendation"] != (
            "matches recall"
            if ref
            else "escalate"
            if out["systematic_flag"]
            else "no action"
        ):
            raise ValueError("Conflicting recommendation")
        if ref and ref not in meta["tool_candidates"]:
            raise ValueError("Unverified recall")
        if {c["id"] for c in out["citations"] if c["type"] == "complaint"} != set(ids):
            raise ValueError("Missing complaint references")
        for cit in out["citations"]:
            if cit["type"] == "investigation" and cit["id"] not in meta["retrieved"]:
                raise ValueError("Ungrounded citation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="B01")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--version", choices=["baseline", "v1", "v2"], default="v2")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    a = parser.parse_args()
    c = (
        json.loads(a.input.read_text())
        if a.input
        else next(x for x in read("cases.json") if x["id"] == a.case)
    )
    engine = Analyst(a.models)
    try:
        out, _ = engine.analyze(c, a.version)
    finally:
        engine.save_trace()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
