# Improving Scientific Document Retrieval Using Pseudo-Relevance Feedback

IT550 Information Retrieval course project (Student ID 202303004, Prof. Sandeep Modha).

Compares **BM25** with **BM25 + RM3** on **LongEval-Sci 2026, Task 1 (Snapshot 1)** using Pyserini/Lucene.

## Repository layout

```text
├── Graphs/             # Graphs used in the report and analysis
├── Notebook/
│   └── LongEval_Sci_2026_Project.ipynb
├── Report/
│   └── IT550_Project_Report.pdf
├── Results/
│   ├── heldout_bm25_results.csv
│   ├── heldout_per_query_comparison.csv
│   ├── heldout_rm3_results.csv
│   └── rm3_parameter_tuning.csv
├── src/
│   ├── __init__.py
│   ├── config.py       # dataset ids, BM25 / RM3 settings, tuning grid
│   ├── dataset.py      # loading data, qrels, title+abstract records
│   ├── indexing.py     # BM25 index and RM3 (docvector) index
│   ├── retrieval.py    # BM25 / BM25+RM3 searchers, running queries
│   └── tuning.py       # 27-config RM3 grid search
├── README.md
└── requirements.txt
```

## Setup

Python 3.13 and a JDK (needed by Lucene) are required. Then:

```bash
pip install -r requirements.txt
```

To reproduce the experiments, open `Notebook/LongEval_Sci_2026_Project.ipynb` in Google Colab and run the cells in order.

The notebook contains the complete experimental workflow, including dataset loading, indexing, BM25 retrieval, RM3 implementation, parameter tuning, held-out evaluation, and result analysis.

The `src/` directory contains the modular Python implementation, refactored from the notebook. The metric module was checked against the saved held-out CSVs; the Pyserini-dependent modules (`indexing`, `retrieval`, `tuning`) were syntax-checked but have not been executed end to end independently, so run the notebook once in Colab before submitting.

Indexing takes about 2.5 min (BM25) and 3.7 min (RM3, built with `-storeDocvectors`); tuning the 27 RM3 configs takes about 2 min.

## Experiment summary

- Documents: 869,902, title + abstract. BM25 k1=0.9, b=0.4. Top 100 retrieved per query.
- RM3 grid: fb_docs {3,5,10} x fb_terms {5,10,20} x original_query_weight {0.3,0.5,0.7}, selected on 100 training queries. Best: 10 / 5 / 0.7.
- Training (100 queries): nDCG@10 BM25 0.3033, tuned RM3 0.2942.
- Held-out (200 judged queries of 381 returned): nDCG@10 BM25 0.2754, tuned RM3 0.2498; Recall@100 0.6429 vs 0.6344; MRR 0.4185 vs 0.3958.
- RM3 improved 46 queries, hurt 73, tied 81. It did not beat BM25 overall.

## Caveats

- The task description mentions 338 test queries but the installed Snapshot 1 data returned 381 (200 with qrels). The held-out score is a local evaluation, not a verified leaderboard score.
- Click-based qrels are likely incomplete; unjudged documents are treated as non-relevant.
- Metrics are implemented manually in the notebook, not verified against the official tool.
- Training per-query outputs and the indexes are not included (indexes are large and rebuilt by the notebook).
