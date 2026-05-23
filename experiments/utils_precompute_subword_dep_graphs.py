#!/usr/bin/env python3
"""Pre-compute subword dependency graphs for R8 dataset.

This is CPU-only and can run while GPU is occupied by other experiments.
Saves the processed node/edge lists to disk so the training script
can build Graphs objects quickly without re-parsing.
"""

import os, sys, json, time, pickle
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, PROJECT_ROOT)

from graphtm.subword_dep_graph import SubwordDepGraphBuilder
from utils.load_bertgcn_splits import load_split

DATASET = "R8"
MAX_SUBWORDS = 128
MAX_VOCAB = 5000

print(f"Pre-computing subword dependency graphs for {DATASET}...")

# Load data
data = load_split(DATASET)
print(f"Train: {data['n_train']}, Test: {data['n_test']}, Classes: {data['n_classes']}")

# Build graph constructor
builder = SubwordDepGraphBuilder(
    tokenizer_name="bert-base-uncased",
    spacy_model="en_core_web_sm",
    max_subwords=MAX_SUBWORDS,
)

# Build vocab
print("\nBuilding vocabulary...")
t0 = time.time()
vocab = builder.get_vocab(data["train_texts"], min_freq=2, max_vocab=MAX_VOCAB)
print(f"Vocab: {len(vocab)} tokens ({time.time()-t0:.1f}s)")

# Process training documents
print(f"\nProcessing {data['n_train']} training documents...")
t0 = time.time()
train_nodes, train_edges = builder.process_documents(data["train_texts"], set(vocab))
t_train = time.time() - t0
print(f"Done in {t_train:.1f}s ({t_train/data['n_train']*1000:.1f}ms/doc)")

# Stats
avg_nodes = np.mean([len(n) for n in train_nodes])
avg_edges = np.mean([len(e) for e in train_edges])
print(f"Avg nodes/doc: {avg_nodes:.1f}, Avg edges/doc: {avg_edges:.1f}")

# Process test documents
print(f"\nProcessing {data['n_test']} test documents...")
t0 = time.time()
test_nodes, test_edges = builder.process_documents(data["test_texts"], set(vocab))
t_test = time.time() - t0
print(f"Done in {t_test:.1f}s")

# Save
out_dir = os.path.join(PROJECT_ROOT, "data", "precomputed_graphs")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f"{DATASET.lower()}_subword_dep.pkl")

data_to_save = {
    "dataset": DATASET,
    "vocab": vocab,
    "edge_types": builder.get_edge_types(),
    "train_nodes": train_nodes,
    "train_edges": train_edges,
    "test_nodes": test_nodes,
    "test_edges": test_edges,
    "train_labels": data["train_labels"],
    "test_labels": data["test_labels"],
    "config": {
        "max_subwords": MAX_SUBWORDS,
        "max_vocab": MAX_VOCAB,
        "tokenizer": "bert-base-uncased",
        "spacy_model": "en_core_web_sm",
    },
}

with open(out_path, "wb") as f:
    pickle.dump(data_to_save, f)

print(f"\nSaved: {out_path} ({os.path.getsize(out_path)/1024/1024:.1f} MB)")
print("Ready for GPU training when available.")
