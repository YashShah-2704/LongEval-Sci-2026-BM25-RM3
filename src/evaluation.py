"""Evaluation metrics (nDCG@10, Recall@100, MRR) and per-query comparison.

Binary relevance. Documents without a judgment are treated as non-relevant. This is the project's own
implementation and has not been verified against the official LongEval evaluation tool.
"""
import math
from typing import Dict, Iterable, List, Set

import pandas as pd

from . import config


def calculate_metrics(ranked_doc_ids: List[str], relevant_doc_ids: Iterable[str]) -> Dict[str, float]:
    relevant = set(relevant_doc_ids)
    if not relevant:
        return {"nDCG@10": 0.0, "Recall@100": 0.0, "MRR": 0.0}

    recall_100 = len(set(ranked_doc_ids[:100]) & relevant) / len(relevant)

    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, doc_id in enumerate(ranked_doc_ids[:10], start=1) if doc_id in relevant)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), 10) + 1))

    return {"nDCG@10": dcg / idcg if idcg > 0 else 0.0, "Recall@100": recall_100, "MRR": reciprocal_rank}


def evaluate_rankings(rankings: Dict[str, List[str]], qrels_dict: Dict[str, Set[str]]) -> pd.DataFrame:
    """Per-query metrics for queries that have at least one relevant document."""
    rows = []
    for qid, ranked in rankings.items():
        relevant = qrels_dict.get(qid, set())
        if relevant:
            rows.append({"query_id": qid, **calculate_metrics(ranked, relevant)})
    return pd.DataFrame(rows, columns=["query_id", *config.METRICS])


def mean_metrics(per_query: pd.DataFrame) -> Dict[str, float]:
    return {m: float(per_query[m].mean()) for m in config.METRICS}


def compare_systems(bm25_df: pd.DataFrame, rm3_df: pd.DataFrame, queries=None) -> pd.DataFrame:
    """Per-query table with ``<metric>_BM25``, ``<metric>_RM3`` and ``<metric>_difference`` (RM3 - BM25)."""
    merged = bm25_df.merge(rm3_df, on="query_id", suffixes=("_BM25", "_RM3"))
    for m in config.METRICS:
        merged[f"{m}_difference"] = merged[f"{m}_RM3"] - merged[f"{m}_BM25"]
    if queries is not None:
        text = {q.query_id: q.text for q in queries}
        merged["query_text"] = merged["query_id"].map(text)
    return merged


def summary_table(bm25_df: pd.DataFrame, rm3_df: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics for both systems with the relative change of RM3 over BM25 (percent)."""
    b, r = mean_metrics(bm25_df), mean_metrics(rm3_df)
    return pd.DataFrame({"BM25": b, "RM3": r,
                         "relative_change_%": {m: 100.0 * (r[m] - b[m]) / b[m] for m in b}})


def win_loss_counts(comparison: pd.DataFrame, metric: str = "nDCG@10", tol: float = 1e-12) -> Dict[str, int]:
    d = comparison[f"{metric}_difference"]
    return {"RM3 better": int((d > tol).sum()), "BM25 better": int((d < -tol).sum()),
            "equal": int((d.abs() <= tol).sum())}
