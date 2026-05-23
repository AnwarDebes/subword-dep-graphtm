#!/usr/bin/env python3
"""Paper A: Subword Hypervector GraphTM on Dependency Multigraphs.

Full experiment: train on BertGCN canonical splits (R8, R52, 20NG, MR)
with the SubwordDepGraphBuilder. Compare against vanilla TM baseline.

Usage:
    python experiments/paper_a_subword_graphtm.py --dataset R8 --seed 42
    python experiments/paper_a_subword_graphtm.py --dataset R8 --seed 42 --ablation no_deps
"""

import os, sys, json, time, argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, PROJECT_ROOT)

from graphtm.subword_dep_graph import SubwordDepGraphBuilder
from GraphTsetlinMachine.tm import MultiClassGraphTsetlinMachine
from utils.load_bertgcn_splits import load_split
from eval.logger import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="R8", choices=["R8", "R52", "20ng", "ohsumed", "mr"])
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
    parser.add_argument("--max_subwords", default=128, type=int)
    parser.add_argument("--max_vocab", default=5000, type=int)
    parser.add_argument("--max_literals", default=64, type=int)
    # Ablations
    parser.add_argument("--ablation", default=None,
                        choices=[None, "no_deps", "no_seq", "word_level", "depth1", "hv_half"])
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    ablation_tag = f"_abl_{args.ablation}" if args.ablation else ""
    exp_name = f"paper_a_{args.dataset.lower()}{ablation_tag}"
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", exp_name, f"seed_{args.seed}")
    os.makedirs(exp_dir, exist_ok=True)

    logger = ExperimentLogger(os.path.join(exp_dir, "log.jsonl"))
    logger.log_config(vars(args))

    print(f"=== Paper A: Subword GraphTM on {args.dataset} (seed={args.seed}) ===")
    if args.ablation:
        print(f"  Ablation: {args.ablation}")

    # Load data
    data = load_split(args.dataset)
    print(f"Train: {data['n_train']}, Test: {data['n_test']}, Classes: {data['n_classes']}")

    train_texts = data["train_texts"]
    test_texts = data["test_texts"]
    Y_train = np.array(data["train_labels"], dtype=np.uint32)
    Y_test = np.array(data["test_labels"], dtype=np.uint32)

    # Configure builder based on ablation
    use_deps = True
    use_seq = True
    use_subword = True
    depth = args.depth
    hv_size = args.hv_size

    if args.ablation == "no_deps":
        use_deps = False
    elif args.ablation == "no_seq":
        use_seq = False
    elif args.ablation == "word_level":
        use_subword = False  # TODO: implement word-level fallback
    elif args.ablation == "depth1":
        depth = 1
    elif args.ablation == "hv_half":
        hv_size = args.hv_size // 2

    # Build graph constructor
    print("\nBuilding SubwordDepGraphBuilder...")
    builder = SubwordDepGraphBuilder(
        tokenizer_name="bert-base-uncased",
        spacy_model="en_core_web_sm",
        max_subwords=args.max_subwords,
        use_sequential_edges=use_seq,
        use_dep_edges=use_deps,
    )

    # Build vocabulary
    print("Building vocabulary...")
    vocab = builder.get_vocab(train_texts, min_freq=2, max_vocab=args.max_vocab)
    print(f"Vocab: {len(vocab)} subword tokens")

    # Build graphs
    print(f"\nBuilding training graphs ({len(train_texts)} docs)...")
    t0 = time.time()
    graphs_train = builder.build_graphtm_graphs(
        train_texts, vocab,
        hypervector_size=hv_size,
        hypervector_bits=args.hv_bits,
    )
    t_build_train = time.time() - t0
    print(f"Training graphs: {t_build_train:.1f}s ({t_build_train/len(train_texts)*1000:.1f}ms/doc)")

    print(f"Building test graphs ({len(test_texts)} docs)...")
    t0 = time.time()
    graphs_test = builder.build_graphtm_graphs(
        test_texts, vocab,
        init_with=graphs_train,
    )
    t_build_test = time.time() - t0
    print(f"Test graphs: {t_build_test:.1f}s")

    # Train
    print(f"\nTraining: clauses={args.clauses}, T={args.T}, s={args.s}, depth={depth}")
    print(f"  HV: {hv_size}, Msg: {args.msg_size}, max_literals: {args.max_literals}")

    tm = MultiClassGraphTsetlinMachine(
        args.clauses,
        args.T,
        args.s,
        depth=depth,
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
        "ablation": args.ablation,
        "best_test_accuracy": float(best_acc),
        "graph_build_time": float(t_build_train + t_build_test),
        "vocab_size": len(vocab),
        "config": {
            "clauses": args.clauses, "T": args.T, "s": args.s,
            "depth": depth, "hv_size": hv_size, "hv_bits": args.hv_bits,
            "max_subwords": args.max_subwords,
        },
    }

    logger.log_summary(summary)
    logger.close()

    with open(os.path.join(exp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {exp_dir}/summary.json")


if __name__ == "__main__":
    main()
