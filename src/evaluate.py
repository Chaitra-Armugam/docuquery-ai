"""Evaluation helpers for DocuQuery AI: run a question set through the pipeline and score it."""
import time

import pandas as pd

from src.rag_pipeline import ask


def load_questions(*paths):
    """Read one or more question CSV files into a single table."""
    frames = [pd.read_csv(p, dtype=str) for p in paths]
    return pd.concat(frames, ignore_index=True)


def run_eval(vectordb, questions, k=3, pause=1.0):
    """Ask every question and score the answer.

    Answerable questions are correct if the answer contains an expected keyword
    and does not refuse. Unanswerable questions are correct if the system refuses.
    """
    rows = []
    for _, q in questions.iterrows():
        answer, sources = ask(q["question"], vectordb, k=k)
        text = answer.lower()
        keywords = [w.strip().lower() for w in q["expected_keywords"].split("|")]
        refused = "could not find" in text
        keyword_hit = any(w in text for w in keywords)
        source_hit = q["expected_source"] in [s[0] for s in sources]

        if q["type"] == "unanswerable":
            correct = refused
        else:
            correct = keyword_hit and not refused

        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "correct": correct, "source_hit": source_hit, "answer": answer,
        })
        time.sleep(pause)  # stay within the free API rate limit
    return pd.DataFrame(rows)


def summarize(results):
    """Correct and total counts per question type, plus an overall row."""
    by_type = results.groupby("type")["correct"].agg(correct="sum", total="count")
    overall = pd.DataFrame(
        {"correct": [results["correct"].sum()], "total": [len(results)]}, index=["overall"]
    )
    return pd.concat([by_type, overall])