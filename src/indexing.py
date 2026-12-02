"""Building Lucene indexes with Pyserini.

Two indexes are used: a plain BM25 index and an index built with stored document vectors,
which Pyserini's RM3 implementation requires.
"""
import shutil
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

from pyserini.index.lucene import LuceneIndexer

from . import config


def _batches(records: Iterable[dict], size: int) -> Iterator[list]:
    it = iter(records)
    while True:
        batch = list(islice(it, size))
        if not batch:
            return
        yield batch


def build_index(records: Iterable[dict], index_dir: str, store_docvectors: bool = False,
                batch_size: int = config.INDEX_BATCH_SIZE, threads: int = config.INDEX_THREADS,
                overwrite: bool = False, total: int = None) -> int:
    """Index ``records`` into ``index_dir`` and return the number of documents indexed."""
    path = Path(index_dir)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{index_dir} exists; pass overwrite=True to rebuild it")
        shutil.rmtree(path)

    if store_docvectors:
        indexer = LuceneIndexer(args=["-index", str(index_dir), "-collection", "JsonCollection",
                                      "-input", "", "-storeDocvectors", "-threads", str(threads)])
    else:
        indexer = LuceneIndexer(index_dir=str(index_dir), threads=threads)

    try:
        from tqdm.auto import tqdm
        progress = tqdm(total=total, desc=f"indexing -> {Path(index_dir).name}")
    except ImportError:  # tqdm is optional
        progress = None

    count = 0
    for batch in _batches(records, batch_size):
        indexer.add_batch_dict(batch)
        count += len(batch)
        if progress:
            progress.update(len(batch))
    indexer.close()
    if progress:
        progress.close()
    return count


def build_bm25_index(records, index_dir, **kwargs) -> int:
    return build_index(records, index_dir, store_docvectors=False, **kwargs)


def build_rm3_index(records, index_dir, **kwargs) -> int:
    """Index with ``-storeDocvectors`` so RM3 can read term vectors of feedback documents."""
    return build_index(records, index_dir, store_docvectors=True, **kwargs)
