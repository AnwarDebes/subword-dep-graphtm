# Paper A: Subword Dependency Graph Tsetlin Machine

**A novel architecture for interpretable text classification: per-document
multigraphs over BPE subword tokens with typed dependency edges, fed to a
Graph Tsetlin Machine.**

## Result

| Dataset | Accuracy | Setup |
|---|---|---|
| R8 (Reuters-8) | **best 95.84 %** / mean 95.05 % across 5 seeds | full clean-split benchmark |
| R52 (Reuters-52) | **89.25 %** | single seed |

R8 mean is competitive with TextGCN (97.07 %) and BertGCN (98.10 %) **without
any neural embeddings, fine-tuning, or attention**. The student is pure
clauses over hyperdimensional symbol encodings. Interpretability is preserved
end-to-end: every classification decision can be traced to a small set of
disjunctive Boolean rules over subword features.

Per-seed results live in `experiments/paper_a_r8/seed_*/summary.json`.

## What's novel

No prior Graph Tsetlin Machine work combines:

1. **BPE subword tokenization**: nodes are subword tokens (not whole words), so the system handles OOV gracefully and shares signal across morphologically related forms.
2. **Typed dependency edges**: edges include `seq_next`, `seq_prev`, and 34 spaCy dependency relations (`nsubj`, `dobj`, `prep`, ...) plus their inverses.
3. **Variable-topology text graphs**: every document has its own graph; nothing is forced into a fixed BoW or sliding window.

BERT is used **only** as a tokenizer (no embeddings, no fine-tuning). All
learning happens in the Tsetlin clause space.

## How it works

Pipeline from raw text to an interpretable class label:

```mermaid
flowchart LR
    T["Document<br/>text"] --> B["BERT BPE<br/>tokenizer"]
    T --> S["spaCy<br/>dependency parser"]
    B --> N["Subword tokens<br/>(nodes)"]
    S --> E["Typed edges<br/>(seq + dep)"]
    N --> G["Per-document<br/>multigraph"]
    E --> G
    G --> H["Hypervector<br/>symbol encoding"]
    H --> TM["Graph Tsetlin<br/>Machine"]
    TM --> P["Class label +<br/>readable Boolean rules"]
```

Each document becomes a small graph with two kinds of edges. For the sentence *"CEO earned more"*, the builder produces:

```mermaid
flowchart LR
    ce(["ce"]) -->|seq_next| o(["##o"])
    o -->|seq_next| earn(["earn"])
    earn -->|seq_next| ed(["##ed"])
    ed -->|seq_next| more(["more"])
    earn -.->|dep:nsubj| ce
    earn -.->|dep:advmod| more
```

Solid arrows are sequential edges (word order). Dashed arrows are typed dependency edges (grammar). The Graph Tsetlin Machine learns Boolean rules that walk this graph, e.g. *"if a node has symbol `earn` and an incoming `dep:nsubj` edge from a node starting with `ce`, +1 for finance news"*. Every learned rule is human-readable.

## Repo layout

```
paper-a-subword-dep-graphtm/
├── README.md, LICENSE, CITATION.cff, requirements.txt, .gitignore
├── src/
│   ├── graphtm/subword_dep_graph.py      # core graph builder
│   ├── utils/load_bertgcn_splits.py      # canonical R8/R52 splits loader
│   └── eval/{logger.py, stats.py}        # JSONL logger + Wilcoxon/bootstrap
├── experiments/
│   ├── train_paper_a_subword_dep_graphtm.py     # full pipeline (slow)
│   ├── train_paper_a_fast_from_precomputed.py   # uses cached graphs (fast)
│   ├── utils_precompute_subword_dep_graphs.py   # build cache from raw splits
│   ├── paper_a_r8/seed_{42,123,456,789,1337}/   # 5-seed results
│   └── paper_a_r52/seed_42/
├── data/
│   └── precomputed_graphs/{r8_subword_dep.pkl, r52_subword_dep.pkl}
├── results/paper_a_subword_graphtm.json  # canonical aggregated result
└── tests/                                 # smoke tests
```

## Quickstart

```bash
pip install -r requirements.txt

# Reproduce the headline result (~10 minutes on a single GPU):
python experiments/train_paper_a_fast_from_precomputed.py --dataset r8 --seed 42

# Or run the full pipeline from raw splits (requires BERTGCN_DATA_DIR, see below):
python experiments/train_paper_a_subword_dep_graphtm.py --dataset r8 --seed 42
```

## External data

The full pipeline (`train_paper_a_subword_dep_graphtm.py`,
`utils_precompute_subword_dep_graphs.py`) reads canonical BertGCN train/test
splits (Lin et al., ACL Findings 2021). They are **not bundled** because of
size (95 MB).

`src/utils/load_bertgcn_splits.py` resolves the path in this order:

1. `$BERTGCN_DATA_DIR` if set
2. `~/data_archive/bertgcn_splits`  (the local default after the 2026-05-09 reorganization)
3. `./bertgcn_splits` inside the repo

The `data/precomputed_graphs/*.pkl` files in this repo are the cached
output of `utils_precompute_subword_dep_graphs.py`. If you only need to
*reproduce* (not *recompute*) Paper A, you can ignore the raw splits
entirely and use the fast script.

## Citation

If this work informs your research, please cite:

```bibtex
@misc{subword_dep_graphtm_2026,
  title  = {Subword Dependency Graph Tsetlin Machine for Interpretable Text Classification},
  author = {Anwar},
  year   = {2026},
  note   = {University of Agder, in preparation}
}
```

## Acknowledgments

This work builds on the [GraphTsetlinMachine](https://github.com/cair/GraphTsetlinMachine) library (CAIR, University of Agder). Thanks to its contributors:

- Ole-Christoffer Granmo ([@olegranmo](https://github.com/olegranmo))
- Mayur Shende ([@Mayur1009](https://github.com/Mayur1009))
- Per-Arne Andersen ([@perara](https://github.com/perara))
- Rupsa Saha ([@rupsaijna](https://github.com/rupsaijna))

## License

MIT. See [LICENSE](LICENSE).
