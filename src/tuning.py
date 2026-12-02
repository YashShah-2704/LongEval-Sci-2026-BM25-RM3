"""Grid search over RM3 parameters on the training queries."""
from itertools import product
from typing import Dict, Iterable, List, Set

import pandas as pd

from . import config
from .evaluation import evaluate_rankings, mean_metrics
from .retrieval import configure_rm3, run_queries


def grid(fb_docs_values=config.FB_DOCS_VALUES, fb_terms_values=config.FB_TERMS_VALUES,
         weights=config.ORIGINAL_QUERY_WEIGHTS) -> List[tuple]:
    return list(product(fb_docs_values, fb_terms_values, weights))


def tune_rm3(rm3_searcher, queries: Iterable, qrels_dict: Dict[str, Set[str]],
             configurations: List[tuple] = None, k: int = config.TOP_K) -> pd.DataFrame:
    """Evaluate every configuration on ``queries`` (use TRAINING queries only).

    Returns a DataFrame sorted by nDCG@10 (best first).
    """
    queries = list(queries)
    configurations = configurations or grid()
    rows = []
    for fb_docs, fb_terms, weight in configurations:
        configure_rm3(rm3_searcher, fb_docs, fb_terms, weight)
        rankings = run_queries(rm3_searcher, queries, k=k, show_progress=False)
        scores = mean_metrics(evaluate_rankings(rankings, qrels_dict))
        rows.append({"fb_docs": fb_docs, "fb_terms": fb_terms, "original_query_weight": weight, **scores})
        print(f"fb_docs={fb_docs:>2} fb_terms={fb_terms:>2} weight={weight}  nDCG@10={scores['nDCG@10']:.4f}")
    return pd.DataFrame(rows).sort_values("nDCG@10", ascending=False).reset_index(drop=True)


def best_configuration(tuning_df: pd.DataFrame) -> Dict[str, float]:
    top = tuning_df.sort_values("nDCG@10", ascending=False).iloc[0]
    return {"fb_docs": int(top.fb_docs), "fb_terms": int(top.fb_terms),
            "original_query_weight": float(top.original_query_weight)}
