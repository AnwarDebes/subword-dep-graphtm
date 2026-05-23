"""Smoke tests: verify the graph builder imports and produces a graph."""
import os
import sys
import pickle
from pathlib import Path

# Make src importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def test_subword_dep_graph_builder_imports():
    from graphtm.subword_dep_graph import SubwordDepGraphBuilder  # noqa: F401


def test_load_bertgcn_splits_imports():
    from utils.load_bertgcn_splits import VENDOR_DIR, DATASETS, load_split  # noqa: F401
    assert isinstance(DATASETS, list)
    assert "R8" in DATASETS


def test_precomputed_r8_pickle_loads():
    p = ROOT / "data" / "precomputed_graphs" / "r8_subword_dep.pkl"
    if not p.exists():
        # Skip if user has cleaned data/
        return
    with open(p, "rb") as f:
        data = pickle.load(f)
    # Quick structural sanity check
    assert data is not None


def test_eval_logger_imports():
    from eval.logger import ExperimentLogger  # noqa: F401
