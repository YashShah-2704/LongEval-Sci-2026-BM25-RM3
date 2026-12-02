"""Loading LongEval-Sci data, relevance judgments and document records."""
from collections import defaultdict
from typing import Dict, Iterator, List, Set

from ir_datasets_longeval import load


def load_dataset(dataset_id: str):
    """Load a LongEval dataset by id, e.g. ``longeval-sci-2026/snapshot-1/train/raw``."""
    return load(dataset_id)


def build_qrels_dict(qrels) -> Dict[str, Set[str]]:
    """Map query_id -> set of relevant doc_ids (relevance > 0).

    Documents without a judgment are simply absent, so metrics treat them as non-relevant.
    """
    qrels_dict: Dict[str, Set[str]] = defaultdict(set)
    for qrel in qrels:
        if qrel.relevance > 0:
            qrels_dict[qrel.query_id].add(qrel.doc_id)
    return qrels_dict


def load_queries_and_qrels(dataset):
    """Return (queries list, qrels dict) for a loaded dataset."""
    queries = list(dataset.queries_iter())
    qrels_dict = build_qrels_dict(dataset.qrels_iter())
    return queries, qrels_dict


def judged_queries(queries: List, qrels_dict: Dict[str, Set[str]]) -> List:
    """Keep only queries with at least one relevant judgment (queries that can be scored)."""
    return [q for q in queries if qrels_dict.get(q.query_id)]


def document_text(doc) -> str:
    """Document representation used for indexing: title + abstract."""
    return f"{doc.title or ''} {doc.abstract or ''}".strip()


def iter_document_records(dataset) -> Iterator[dict]:
    """Yield Pyserini JSON records ``{"id": ..., "contents": title + abstract}``."""
    for doc in dataset.docs_iter():
        yield {"id": doc.doc_id, "contents": document_text(doc)}


def check_split_overlap(train_queries, other_queries) -> int:
    """Number of query ids shared by two query sets (should be 0 for a clean held-out split)."""
    return len({q.query_id for q in train_queries} & {q.query_id for q in other_queries})
