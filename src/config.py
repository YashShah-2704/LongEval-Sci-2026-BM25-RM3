"""Central place for the settings used in the report. Change values here, not in the other modules."""

TRAIN_DATASET_ID = "longeval-sci-2026/snapshot-1/train/raw"
HELDOUT_DATASET_ID = "longeval-sci-2026/snapshot-1/raw"

# BM25 (fixed, not tuned)
BM25_K1 = 0.9
BM25_B = 0.4

# Retrieval / indexing
TOP_K = 100
INDEX_BATCH_SIZE = 1000
INDEX_THREADS = 2

# RM3 search grid (27 configurations)
FB_DOCS_VALUES = [3, 5, 10]
FB_TERMS_VALUES = [5, 10, 20]
ORIGINAL_QUERY_WEIGHTS = [0.3, 0.5, 0.7]

# Configuration selected on the training queries (nDCG@10) in the report
BEST_RM3 = {"fb_docs": 10, "fb_terms": 5, "original_query_weight": 0.7}

METRICS = ["nDCG@10", "Recall@100", "MRR"]
