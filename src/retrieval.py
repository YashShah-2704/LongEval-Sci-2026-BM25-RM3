"""BM25 and BM25 + RM3 retrieval with Pyserini's LuceneSearcher."""
from typing import Dict, Iterable, List

from pyserini.search.lucene import LuceneSearcher

from . import config


def make_bm25_searcher(index_dir: str, k1: float = config.BM25_K1, b: float = config.BM25_B) -> LuceneSearcher:
    searcher = LuceneSearcher(str(index_dir))
    searcher.set_bm25(k1=k1, b=b)
    return searcher


def configure_rm3(searcher: LuceneSearcher, fb_docs: int, fb_terms: int,
                  original_query_weight: float, filter_terms: bool = True) -> LuceneSearcher:
    """(Re)configure RM3 on an existing searcher; any previous RM3 setting is removed first."""
    if searcher.is_using_rm3():
        searcher.unset_rm3()
    searcher.set_rm3(fb_docs=fb_docs, fb_terms=fb_terms,
                     original_query_weight=original_query_weight, filter_terms=filter_terms)
    return searcher


def make_rm3_searcher(index_dir: str, fb_docs: int, fb_terms: int, original_query_weight: float,
                      k1: float = config.BM25_K1, b: float = config.BM25_B) -> LuceneSearcher:
    """Searcher over the docvector index: BM25 with RM3 expansion."""
    searcher = LuceneSearcher(str(index_dir))
    searcher.set_bm25(k1=k1, b=b)
    return configure_rm3(searcher, fb_docs, fb_terms, original_query_weight)


def run_queries(searcher: LuceneSearcher, queries: Iterable, k: int = config.TOP_K,
                show_progress: bool = True) -> Dict[str, List[str]]:
    """Return ``{query_id: [doc_id, ...]}`` (ranked, top ``k``)."""
    queries = list(queries)
    if show_progress:
        try:
            from tqdm.auto import tqdm
            queries_iter = tqdm(queries, desc="searching")
        except ImportError:
            queries_iter = queries
    else:
        queries_iter = queries
    return {q.query_id: [hit.docid for hit in searcher.search(q.text, k=k)] for q in queries_iter}
