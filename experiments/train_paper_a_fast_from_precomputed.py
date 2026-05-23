#!/usr/bin/env python3
"""Paper A: Train subword GraphTM from pre-computed graphs.

Loads pre-computed node/edge lists and builds GraphTM Graphs objects.
Much faster than re-parsing all documents with spaCy.

Usage:
    python experiments/paper_a_from_precomputed.py --dataset R8 --seed 42
    python experiments/paper_a_from_precomputed.py --dataset mr --seed 42 --clauses 10000
"""

import os, sys, json, time, argparse, pickle
import numpy as np
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, PROJECT_ROOT)

from GraphTsetlinMachine.graphs import Graphs
from GraphTsetlinMachine.tm import MultiClassGraphTsetlinMachine
from eval.logger import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["R8", "r8", "R52", "r52", "20ng", "mr", "ohsumed"])
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--epochs", default=60, type=int)
    parser.add_argument("--clauses", default=5000, type=int)
    parser.add_argument("--T", default=2500, type=int)
    parser.add_argument("--s", default=5.0, type=float)
    parser.add_argument("--depth", default=2, type=int)
    parser.add_argument("--hv_size", default=1024, type=int)
    parser.add_argument("--hv_bits", default=4, type=int)
    parser.add_argument("--msg_size", default=512, type=int)
    parser.add_argument("--msg_bits", default=4, type=int)
    parser.add_argument("--max_literals", default=64, type=int)
    return parser.parse_args()


def build_graphs_from_precomputed(doc_nodes, doc_edges, vocab_symbols,
                                   hv_size, hv_bits, init_with=None):
    """Build Graphs object from pre-computed node/edge lists.

    Filters nodes to only include symbols in vocab_symbols (handles OOV).
    """
    num_graphs = len(doc_nodes)
    vocab_set = set(vocab_symbols)

    # Filter nodes and edges to only include vocab symbols
    filtered_nodes = []
    filtered_edges = []
    for did in range(num_graphs):
        valid_names = set()
        fnodes = []
        for name, symbol in doc_nodes[did]:
            if symbol in vocab_set:
                fnodes.append((name, symbol))
                valid_names.add(name)
        if not fnodes:
            # Fallback: use first vocab symbol
            fnodes = [(f"{vocab_symbols[0]}_0", vocab_symbols[0])]
            valid_names = {fnodes[0][0]}

        fedges = [(s, d, e) for s, d, e in doc_edges[did]
                  if s in valid_names and d in valid_names]
        filtered_nodes.append(fnodes)
        filtered_edges.append(fedges)

    if init_with is not None:
        graphs = Graphs(num_graphs, init_with=init_with)
    else:
        graphs = Graphs(
            num_graphs,
            symbols=list(vocab_symbols),
            hypervector_size=hv_size,
            hypervector_bits=hv_bits,
        )

    for did in range(num_graphs):
        graphs.set_number_of_graph_nodes(did, len(filtered_nodes[did]))

    graphs.prepare_node_configuration()

    for did in range(num_graphs):
        ec = Counter()
        for src, dst, etype in filtered_edges[did]:
            ec[src] += 1
        for name, symbol in filtered_nodes[did]:
            graphs.add_graph_node(did, name, ec.get(name, 0))

    graphs.prepare_edge_configuration()

    for did in range(num_graphs):
        for src, dst, etype in filtered_edges[did]:
            graphs.add_graph_node_edge(did, src, dst, etype)

    for did in range(num_graphs):
        for name, symbol in filtered_nodes[did]:
            graphs.add_graph_node_property(did, name, symbol)

    graphs.encode()
    return graphs


def main():
    args = parse_args()
    ds_key = args.dataset.lower()

    # Load pre-computed graphs
    pkl_path = os.path.join(PROJECT_ROOT, "data", "precomputed_graphs",
                            f"{ds_key}_subword_dep.pkl")
    print(f"Loading pre-computed graphs from {pkl_path}...")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    vocab = data["vocab"]
    train_nodes = data["train_nodes"]
    train_edges = data["train_edges"]
    test_nodes = data["test_nodes"]
    test_edges = data["test_edges"]
    Y_train = np.array(data["train_labels"], dtype=np.uint32)
    Y_test = np.array(data["test_labels"], dtype=np.uint32)

    n_classes = len(set(Y_train))
    print(f"Dataset: {args.dataset}, Train: {len(train_nodes)}, Test: {len(test_nodes)}, "
          f"Classes: {n_classes}, Vocab: {len(vocab)}")

    # Setup logging
    exp_name = f"paper_a_{ds_key}"
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", exp_name, f"seed_{args.seed}")
    os.makedirs(exp_dir, exist_ok=True)
    logger = ExperimentLogger(os.path.join(exp_dir, "log.jsonl"))
    logger.log_config(vars(args))

    # Build Graphs objects
    print("\nBuilding GraphTM training graphs...")
    t0 = time.time()
    graphs_train = build_graphs_from_precomputed(
        train_nodes, train_edges, vocab, args.hv_size, args.hv_bits
    )
    t_train_build = time.time() - t0
    print(f"  Training graphs: {t_train_build:.1f}s")

    print("Building GraphTM test graphs...")
    t0 = time.time()
    graphs_test = build_graphs_from_precomputed(
        test_nodes, test_edges, vocab, args.hv_size, args.hv_bits,
        init_with=graphs_train,
    )
    t_test_build = time.time() - t0
    print(f"  Test graphs: {t_test_build:.1f}s")

    # Train
    print(f"\nTraining: clauses={args.clauses}, T={args.T}, s={args.s}, depth={args.depth}")

    tm = MultiClassGraphTsetlinMachine(
        args.clauses,
        args.T,
        args.s,
        depth=args.depth,
        message_size=args.msg_size,
        message_bits=args.msg_bits,
        max_included_literals=args.max_literals,
    )

    best_acc = 0.0
    for epoch in range(args.epochs):
        t0 = time.time()
        tm.fit(graphs_train, Y_train, epochs=1, incremental=True)
        t_train = time.time() - t0

        preds = tm.predict(graphs_test)
        acc = 100 * (preds == Y_test).mean()

        if acc > best_acc:
            best_acc = acc

        logger.log_epoch(epoch, {
            "accuracy": float(acc),
            "best_accuracy": float(best_acc),
            "train_time": float(t_train),
        })

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"  E{epoch:3d}: acc={acc:.2f}% (best={best_acc:.2f}%) time={t_train:.1f}s")

    print(f"\n=== RESULT: {args.dataset} best = {best_acc:.2f}% ===")

    summary = {
        "experiment": exp_name,
        "dataset": args.dataset,
        "seed": args.seed,
        "best_test_accuracy": float(best_acc),
        "graph_build_time": float(t_train_build + t_test_build),
        "vocab_size": len(vocab),
        "n_classes": n_classes,
    }

    logger.log_summary(summary)
    logger.close()

    with open(os.path.join(exp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {exp_dir}/summary.json")


if __name__ == "__main__":
    main()
