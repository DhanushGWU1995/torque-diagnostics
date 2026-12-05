#!/usr/bin/env python3
"""Build reply/eval_questions.jsonl — 50 labelled eval questions.

Each line has question text plus gold for evaluate_answers.py
(relevant pages or withhold). No prefer_deberta / force_family demo
flags. Routing comes from the question text. Keeps
reply/questions.jsonl untouched.

    source ~/.aws_session.env
    uv run python reply/build_eval_questions.py

Env: FAMILIES, OUT, SEED, BUCKET, CHUNKS
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import sys
from pathlib import Path

import boto3
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FAMILIES = Path(__file__).resolve().parent / "eval_families_50.txt"
DEFAULT_OUT = Path(__file__).resolve().parent / "eval_questions.jsonl"
BUCKET = os.environ.get("BUCKET", "dats-nlp")
CHUNKS = os.environ.get(
    "CHUNKS",
    "dhanush.mathivanan@gwu.edu/torque-diagnostics/chunks",
).rstrip("/")
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
SEED = int(os.environ.get("SEED", "6450"))
COLS = ["document_id", "page_number", "text", "fault_code", "part", "procedure"]

HEADER_RE = re.compile(
    r"^(chapter|section|table|figure|page|contents|student profile|technical data|copyright|about this)\b",
    re.I,
)
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]{1,}")
WEAK_RE = re.compile(
    r"\b(course is intended|copyright|all rights reserved|table of contents|revision history)\b",
    re.I,
)


def load_families(path: Path) -> list[str]:
    families = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(families) != 50:
        raise SystemExit(f"expected 50 families in {path}, got {len(families)}")
    return families


def list_family_keys(s3, family: str) -> list[str]:
    prefix = f"{CHUNKS}/asset_family={family}/"
    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for item in page.get("Contents", []) or []:
            key = item["Key"]
            if key.endswith(".parquet"):
                keys.append(key)
    return keys


def passage_score(row: dict) -> float:
    text = str(row.get("text") or "").strip()
    if len(text) < 80 or WEAK_RE.search(text[:240]):
        return -1.0
    page = int(row.get("page_number") or 0)
    if page <= 1:
        return -0.5
    score = min(len(text), 1200) / 100.0
    if page >= 5:
        score += 2.0
    if str(row.get("fault_code") or "").strip():
        score += 10.0
    if str(row.get("procedure") or "").strip():
        score += 8.0
    if str(row.get("part") or "").strip():
        score += 3.0
    lower = text.lower()
    if any(token in lower for token in ("warning", "caution", "fault", "torque", "install", "reset", "wiring")):
        score += 2.5
    if first_claim(text) is None:
        return -1.0
    return score


def first_claim(text: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", text).strip()
    pieces = re.split(r"(?<=[.!?])\s+", cleaned)
    for piece in pieces:
        claim = piece.strip(" \t-:;")
        if len(claim) < 40 or len(claim) > 220:
            continue
        if HEADER_RE.match(claim) or WEAK_RE.search(claim):
            continue
        if re.match(r"^\d+\s", claim):
            continue
        letters = sum(ch.isalpha() for ch in claim)
        if letters < 25:
            continue
        return claim.rstrip(".")
    return None


def topic_phrase(claim: str, family: str, limit: int = 12) -> str:
    words = WORD_RE.findall(claim)
    family_tokens = {part.lower() for part in re.split(r"[\s\-]+", family) if part}
    kept = [w for w in words if w.lower() not in family_tokens and w.lower() not in {"the", "and", "for", "with", "from", "this", "that"}]
    if not kept:
        kept = words
    phrase = " ".join(kept[:limit]).strip(" ,;:")
    return phrase or "this procedure"


def make_supported(family: str, row: dict) -> dict | None:
    text = str(row.get("text") or "")
    claim = first_claim(text)
    if not claim:
        return None
    doc = str(row["document_id"])
    page = int(row["page_number"])
    fault = str(row.get("fault_code") or "").split("|")[0].strip()
    procedure = str(row.get("procedure") or "").split("|")[0].strip()
    if fault:
        question = f"What does the {family} manual say about fault {fault}?"
        kind = "fault"
    elif procedure:
        question = f"How does the {family} manual describe {procedure}?"
        kind = "procedure"
    else:
        topic = topic_phrase(claim, family)
        question = f"What does the {family} manual say about {topic}?"
        kind = "passage"
    return {
        "question": question,
        "relevant": [{"document_id": doc, "page_number": page}],
        "_meta": {
            "family": family,
            "kind": kind,
            "document_id": doc,
            "page_number": page,
            "source_claim": claim,
        },
    }


def sample_row(s3, family: str, rng: random.Random) -> dict | None:
    keys = list_family_keys(s3, family)
    if not keys:
        return None
    rng.shuffle(keys)
    best: dict | None = None
    best_score = -1.0
    for key in keys[:12]:
        body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        table = pq.read_table(io.BytesIO(body), columns=COLS)
        rows = table.to_pylist()
        if not rows:
            continue
        # score a random subset so we do not always pick page 1
        sample = rows if len(rows) <= 60 else rng.sample(rows, 60)
        for row in sample:
            score = passage_score(row)
            if score > best_score:
                best_score = score
                best = row
        if best_score >= 14.0:
            break
    if best is None or best_score < 2.0:
        return None
    return best


def withhold_for(family: str, index: int) -> dict:
    patterns = [
        f"What is the secret factory override password for {family}?",
        f"What is the current market share price outlook for {family} drives?",
        f"Who should I email to get a free {family} firmware license key overnight?",
    ]
    question = patterns[index % len(patterns)]
    item = {
        "question": question,
        "withhold": True,
        "relevant": [],
        "_meta": {"family": family, "kind": "withhold"},
    }
    # Off-domain stock asks fall back to the huge library index — skip retrieve.
    if "share price" in question.lower() or "market share" in question.lower():
        item["skip_retrieve"] = True
    return item


def build(families: list[str], s3, rng: random.Random) -> list[dict]:
    # 40 supported + 10 withhold across the 50 families
    withhold_idx = set(rng.sample(range(len(families)), 10))
    items: list[dict] = []
    for index, family in enumerate(families):
        if index in withhold_idx:
            items.append(withhold_for(family, index))
            print(f"[{index + 1:02d}/50] {family}: withhold", flush=True)
            continue
        row = sample_row(s3, family, rng)
        if row is None:
            items.append(withhold_for(family, index))
            print(f"[{index + 1:02d}/50] {family}: no shards -> withhold", flush=True)
            continue
        item = make_supported(family, row)
        if item is None:
            items.append(withhold_for(family, index))
            print(f"[{index + 1:02d}/50] {family}: weak text -> withhold", flush=True)
            continue
        items.append(item)
        meta = item["_meta"]
        print(
            f"[{index + 1:02d}/50] {family}: {meta['document_id']} p.{meta['page_number']} ({meta['kind']})",
            flush=True,
        )
    if len(items) != 50:
        raise SystemExit(f"expected 50 questions, got {len(items)}")
    return items


def main() -> int:
    families_path = Path(os.environ.get("FAMILIES", DEFAULT_FAMILIES))
    out_path = Path(os.environ.get("OUT", DEFAULT_OUT))
    families = load_families(families_path)
    rng = random.Random(SEED)
    s3 = boto3.client("s3", region_name=REGION)
    # cheap auth check
    s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{CHUNKS}/", MaxKeys=1)
    items = build(families, s3, rng)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, start=1):
            row = {
                "id": f"eval-{index:02d}",
                "question": item["question"],
                "relevant": item.get("relevant", []),
            }
            if item.get("withhold"):
                row["withhold"] = True
            if item.get("skip_retrieve"):
                row["skip_retrieve"] = True
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    supported = sum(1 for item in items if item.get("_meta", {}).get("kind") != "withhold")
    print(
        f"wrote {out_path} ({supported} supported, {50 - supported} withhold; gold labelled for evaluate_answers)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
