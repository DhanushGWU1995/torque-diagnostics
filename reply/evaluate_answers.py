#!/usr/bin/env python3
"""Score cited pages against the hand-checked gold pages.

Each line in questions.jsonl is one JSON object: id, question, and the
pages that support it. Precision / recall / F1 / MRR use the pages the
answer cites, in citation order. A cite counts as correct when both
document_id and page_number are in the gold list. MRR uses the position
of the first correct citation. Indexes are not rebuilt.

Set ANSWER=1 to run Qwen + the confidence gate. Without that there is
no prediction to score.

    uv run python reply/evaluate_answers.py
    ANSWER=1 uv run python reply/evaluate_answers.py

QUESTIONS overrides the question file. TOP_K overrides the passage
cutoff. REPORT overrides the output path (default evaluation_report.txt
in the working directory).

Large labelled eval lives in reply/eval_questions.jsonl — keep
reply/questions.jsonl for Streamlit demos only:

    ANSWER=1 QUESTIONS=reply/eval_questions.jsonl \\
      REPORT=reports/evaluation_report_eval_v1.txt \\
      uv run python reply/evaluate_answers.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reply"))

from answer_question import (  # noqa: E402
    WITHHOLD,
    citations,
    draft,
    entailment_checker,
    gate,
    is_refusal,
    load_texts,
    retrieve,
)
from manual_tokens import route_families  # noqa: E402

REPORT_NAME = "evaluation_report.txt"
DEFAULT_QUESTIONS = Path(__file__).resolve().parent / "questions.jsonl"


def page_key(document_id: object, page_number: object) -> tuple[str, int]:
    return str(document_id), int(page_number)


def prediction_scores(
    predicted: list[tuple[str, int]],
    relevant: list[dict],
    withheld: bool,
    expect_withhold: bool,
) -> dict[str, float | int]:
    """Score the pages the answer cites against the hand-checked pages."""
    ordered: list[tuple[str, int]] = []
    for page in predicted:
        if page not in ordered:
            ordered.append(page)
    gold = {page_key(item["document_id"], item["page_number"]) for item in relevant}
    if expect_withhold:
        correct = withheld
        value = 1.0 if correct else 0.0
        return {
            "precision": value,
            "recall": value,
            "f1": value,
            "mrr": value,
            "rank": 1 if correct else 0,
            "matched": 1 if correct else 0,
        }
    matched = [page for page in ordered if page in gold]
    precision = len(matched) / len(ordered) if ordered else 0.0
    recall = len(matched) / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    rank = next((index for index, page in enumerate(ordered, start=1) if page in gold), 0)
    mrr = 1 / rank if rank else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mrr": mrr,
        "rank": rank,
        "matched": len(matched),
    }


def confidence_label(released: str, deberta_keeps: int) -> str:
    if is_refusal(released) or released.strip() == WITHHOLD:
        return "withheld"
    if deberta_keeps:
        return "deberta"
    return "copied-sentence"


def load_questions(path: Path) -> list[dict]:
    questions = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not str(item.get("question", "")).strip():
            raise ValueError(f"line {line_number} has no question")
        if "relevant" not in item and not item.get("withhold"):
            raise ValueError(f"line {line_number} needs relevant pages or withhold")
        item.setdefault("relevant", [])
        item.setdefault("id", f"q{line_number}")
        questions.append(item)
    if not questions:
        raise ValueError(f"no questions in {path}")
    return questions


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def answer_one(
    question: str,
    hits: list[dict],
    *,
    prefer_deberta: bool = False,
) -> tuple[str, str, int, int]:
    """Run the writer and the gate.

    Returns released text, confidence label, DeBERTa call count, and DeBERTa keep count.
    """
    passages = load_texts(hits)
    if not passages:
        return WITHHOLD, "withheld", 0, 0
    calls = {"count": 0, "keeps": 0}
    entails = entailment_checker()

    def counting_entails(premise: str, hypothesis: str) -> bool:
        calls["count"] += 1
        kept = entails(premise, hypothesis)
        if kept:
            calls["keeps"] += 1
        return kept

    released = gate(
        draft(question, passages),
        passages,
        counting_entails,
        question,
        prefer_deberta=prefer_deberta,
    )
    return released, confidence_label(released, calls["keeps"]), calls["count"], calls["keeps"]


def cited_pages(released: str) -> list[tuple[str, int]]:
    return [page_key(document_id, page_number) for document_id, page_number in citations(released)]


def format_row(item: dict, scores: dict[str, float | int], released: str, check: str) -> str:
    pages = ", ".join(
        f"{page['document_id']} p.{page['page_number']}" for page in item.get("relevant", [])
    )
    qtype = str(item.get("type") or "")
    line = (
        f"{item['id']}\tprecision={scores['precision']:.3f}\trecall={scores['recall']:.3f}\t"
        f"f1={scores['f1']:.3f}\tmrr={scores['mrr']:.3f}\trank={scores['rank']}\t"
        f"relevant={pages or 'withhold'}"
    )
    if qtype:
        line += f"\ttype={qtype}"
    if check:
        line += f"\tconfidence={check}"
    if released:
        line += f"\n  answer: {released}"
    return line


def evaluate(questions: list[dict], k: int) -> str:
    lines = [
        f"k={k}",
        "precision, recall, f1, and mrr score the pages cited in the answer",
        "withhold_accuracy / false_withhold / false_answer summarize the gate on labelled withhold flags",
        "id\tprecision\trecall\tf1\tmrr\trank\trelevant\ttype\tconfidence",
    ]
    scored: list[dict[str, float | int]] = []
    expect_flags: list[bool] = []
    got_withheld: list[bool] = []
    for item in questions:
        expect_withhold = bool(item.get("withhold"))
        forced = str(item.get("force_family") or "").strip()
        skip_retrieve = bool(item.get("skip_retrieve"))
        prefer_deberta = bool(item.get("prefer_deberta"))
        question = str(item["question"])

        if skip_retrieve:
            released, check, calls, _keeps = WITHHOLD, "withheld", 0, 0
        else:
            families = [forced] if forced else route_families(question)
            # Off-topic asks with no named drive fall back to library — skip
            # that huge index (same safety as the chat UI path).
            if families == ["library"]:
                released, check, calls, _keeps = WITHHOLD, "withheld", 0, 0
            else:
                hits = retrieve(question, families, k)
                released, check, calls, _keeps = answer_one(
                    question,
                    hits,
                    prefer_deberta=prefer_deberta,
                )
        withheld = check == "withheld"
        scores = prediction_scores(
            cited_pages(released),
            item.get("relevant", []),
            withheld,
            expect_withhold,
        )
        scored.append(scores)
        expect_flags.append(expect_withhold)
        got_withheld.append(withheld)
        check = f"{check}; deberta_calls={calls}"
        lines.append(format_row(item, scores, released, check))

    lines.append(
        "macro\t"
        f"precision={mean([float(row['precision']) for row in scored]):.3f}\t"
        f"recall={mean([float(row['recall']) for row in scored]):.3f}\t"
        f"f1={mean([float(row['f1']) for row in scored]):.3f}\t"
        f"mrr={mean([float(row['mrr']) for row in scored]):.3f}"
    )

    # Gate behavior on labelled withhold expectations (feedback metrics).
    n = len(questions)
    expect_yes = sum(1 for flag in expect_flags if flag)
    expect_no = n - expect_yes
    true_withhold = sum(
        1 for exp, got in zip(expect_flags, got_withheld) if exp and got
    )
    false_withhold = sum(
        1 for exp, got in zip(expect_flags, got_withheld) if (not exp) and got
    )
    false_answer = sum(
        1 for exp, got in zip(expect_flags, got_withheld) if exp and (not got)
    )
    withhold_accuracy = (true_withhold / expect_yes) if expect_yes else 0.0
    false_withhold_rate = (false_withhold / expect_no) if expect_no else 0.0
    false_answer_rate = (false_answer / expect_yes) if expect_yes else 0.0
    lines.append(
        "withhold_summary\t"
        f"n={n}\texpect_withhold={expect_yes}\t"
        f"withhold_accuracy={withhold_accuracy:.3f}\t"
        f"false_withhold_rate={false_withhold_rate:.3f}\t"
        f"false_answer_rate={false_answer_rate:.3f}\t"
        f"false_withhold_count={false_withhold}\t"
        f"false_answer_count={false_answer}"
    )
    return "\n".join(lines) + "\n"


def check_metrics() -> None:
    one = [{"document_id": "3AXD50000349838", "page_number": 17}]
    flange = prediction_scores([("3AXD50000349838", 17)], one, False, False)
    assert flange["precision"] == 1
    assert flange["recall"] == 1
    assert flange["f1"] == 1
    assert flange["mrr"] == 1
    acs_gold = [
        {"document_id": "3AXD50000034052", "page_number": 68},
        {"document_id": "3ABD00069490", "page_number": 27},
    ]
    acs = prediction_scores(
        [("3AXD50000034052", 68), ("3AXD50000034052", 213)],
        acs_gold,
        False,
        False,
    )
    assert abs(float(acs["precision"]) - 0.5) < 1e-9
    assert abs(float(acs["recall"]) - 0.5) < 1e-9
    assert abs(float(acs["f1"]) - 0.5) < 1e-9
    assert acs["rank"] == 1
    assert acs["mrr"] == 1
    missed = prediction_scores([], one, True, False)
    assert missed["f1"] == 0
    assert confidence_label(WITHHOLD, 0) == "withheld"
    assert confidence_label("Use a torque wrench (document A, page 2).", 0) == "copied-sentence"
    assert confidence_label("Use a torque wrench (document A, page 2).", 1) == "deberta"
    assert cited_pages("Use a torque wrench (document A, page 2).") == [("A", 2)]


def main() -> int:
    check_metrics()
    path = Path(os.environ.get("QUESTIONS", str(DEFAULT_QUESTIONS)))
    if not path.is_file():
        print(f"Question file not found: {path}", file=sys.stderr)
        return 1
    if os.environ.get("ANSWER", "").strip() != "1":
        print("Set ANSWER=1. Precision, recall, F1, and MRR score the pages the answer cites.", file=sys.stderr)
        return 1
    k = int(os.environ.get("TOP_K", "15"))
    report = evaluate(load_questions(path), k)
    out = Path(os.environ.get("REPORT", REPORT_NAME))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
