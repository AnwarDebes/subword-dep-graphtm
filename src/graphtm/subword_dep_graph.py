"""Subword-Tokenized Dependency Multigraph Constructor for GraphTM.

Paper A's core novelty: Build per-document directed multigraphs where:
- Nodes = BPE subword tokens (from HuggingFace tokenizer)
- Edges = {seq_next, seq_prev, dep:<reltype>, dep:<reltype>_inv}
- Each node carries a property = its subword token string

This is genuinely novel: no prior GraphTM work combines subword tokenization
with typed dependency-parse edges on variable-topology text graphs.

Architecture:
1. Tokenize with BERT BPE tokenizer (only tokenizer, no embeddings)
2. Parse original text with spaCy for dependency relations
3. Align dependency edges to subword tokens
4. Build GraphTM-compatible Graphs object

The final classifier is pure TM clauses over HV-encoded subword symbols.
BERT is used ONLY for tokenization, interpretability is preserved.
"""

import numpy as np
import spacy
from transformers import AutoTokenizer
from collections import Counter, defaultdict


# Dependency relation types we track (most informative for text classification)
DEP_TYPES = [
    "nsubj", "obj", "iobj",         # core arguments
    "amod", "advmod", "compound",    # modifiers
    "prep", "pobj",                  # prepositional
    "det", "aux",                    # function words
    "conj", "cc",                    # coordination
    "mark", "advcl", "relcl",       # clausal
    "ROOT",                          # root
]

# Edge types for the multigraph
SEQUENTIAL_EDGE_TYPES = ["seq_next", "seq_prev"]
DEP_EDGE_TYPES = [f"dep:{d}" for d in DEP_TYPES] + [f"dep:{d}_inv" for d in DEP_TYPES]
ALL_EDGE_TYPES = SEQUENTIAL_EDGE_TYPES + DEP_EDGE_TYPES


class SubwordDepGraphBuilder:
    """Build subword dependency multigraphs for GraphTM.

    Usage:
        builder = SubwordDepGraphBuilder(max_subwords=128)
        symbols, edge_types = builder.get_symbols_and_edges(train_texts)

        # Build graphs using GraphTsetlinMachine.graphs.Graphs API
        graphs = builder.build_graphs(texts, num_graphs, symbols, edge_types, ...)
    """

    def __init__(
        self,
        tokenizer_name="bert-base-uncased",
        spacy_model="en_core_web_sm",
        max_subwords=128,
        use_sequential_edges=True,
        use_dep_edges=True,
        dep_types=None,
    ):
        """
        Args:
            tokenizer_name: HuggingFace tokenizer (ONLY tokenizer, no model weights used)
            spacy_model: spaCy model for dependency parsing
            max_subwords: max subword tokens per document
            use_sequential_edges: if True, add seq_next/seq_prev edges
            use_dep_edges: if True, add dependency-typed edges
            dep_types: list of dependency types to track (None = use defaults)
        """
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.nlp = spacy.load(spacy_model)
        self.max_subwords = max_subwords
        self.use_sequential = use_sequential_edges
        self.use_deps = use_dep_edges
        self.dep_types = dep_types or DEP_TYPES

    def _tokenize_and_align(self, text):
        """Tokenize text and align spaCy dependency edges to subword tokens.

        Returns:
            subword_tokens: list of subword strings (max_subwords)
            edges: list of (src_idx, dst_idx, edge_type) tuples
        """
        # 1. spaCy parse on original text
        doc = self.nlp(text)

        # 2. BPE tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_subwords,
            return_offsets_mapping=True,
            add_special_tokens=False,
        )

        token_ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"]
        subword_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)

        if not subword_tokens:
            subword_tokens = [self.tokenizer.unk_token or "[UNK]"]
            offsets = [(0, 0)]

        n_subwords = len(subword_tokens)

        # 3. Map spaCy tokens to subword indices via character offsets
        # For each spaCy token, find which subword(s) cover its character span
        spacy_to_subword = {}  # spacy_token_idx -> list of subword indices
        for sp_idx, sp_token in enumerate(doc):
            sp_start, sp_end = sp_token.idx, sp_token.idx + len(sp_token.text)
            matched = []
            for sw_idx, (sw_start, sw_end) in enumerate(offsets):
                if sw_end <= sp_start or sw_start >= sp_end:
                    continue
                matched.append(sw_idx)
            if matched:
                spacy_to_subword[sp_idx] = matched

        # 4. Build edges
        edges = []

        # Sequential edges
        if self.use_sequential:
            for i in range(n_subwords - 1):
                edges.append((i, i + 1, "seq_next"))
                edges.append((i + 1, i, "seq_prev"))

        # Dependency edges (aligned to subwords)
        if self.use_deps:
            for sp_token in doc:
                dep_label = sp_token.dep_
                if dep_label not in self.dep_types:
                    continue

                # Get subword indices for this token and its head
                child_sws = spacy_to_subword.get(sp_token.i, [])
                head_sws = spacy_to_subword.get(sp_token.head.i, [])

                if not child_sws or not head_sws:
                    continue

                # Connect first subword of child to first subword of head
                # (using first subword avoids edge explosion with ##subwords)
                c_idx = child_sws[0]
                h_idx = head_sws[0]

                if c_idx != h_idx:  # skip self-loops (ROOT)
                    edges.append((h_idx, c_idx, f"dep:{dep_label}"))
                    edges.append((c_idx, h_idx, f"dep:{dep_label}_inv"))

        return subword_tokens, edges

    def get_vocab(self, texts, min_freq=2, max_vocab=10000):
        """Build subword vocabulary from training texts.

        Returns:
            vocab_symbols: list of unique subword strings (sorted by frequency)
        """
        counts = Counter()
        for text in texts:
            encoding = self.tokenizer(
                text, truncation=True, max_length=self.max_subwords,
                add_special_tokens=False,
            )
            tokens = self.tokenizer.convert_ids_to_tokens(encoding["input_ids"])
            counts.update(tokens)

        vocab = [tok for tok, c in counts.most_common(max_vocab) if c >= min_freq]
        return vocab

    def get_edge_types(self):
        """Return list of edge type strings for this builder configuration."""
        types = []
        if self.use_sequential:
            types.extend(SEQUENTIAL_EDGE_TYPES)
        if self.use_deps:
            for d in self.dep_types:
                types.append(f"dep:{d}")
                types.append(f"dep:{d}_inv")
        return types

    def process_documents(self, texts, vocab_set=None):
        """Process all documents, returning per-doc node/edge lists.

        Args:
            texts: list of text strings
            vocab_set: set of allowed subword tokens (None = allow all)

        Returns:
            doc_nodes: list of lists of (node_name, subword_token) per doc
            doc_edges: list of lists of (src_name, dst_name, edge_type) per doc
        """
        all_nodes = []
        all_edges = []

        for doc_id, text in enumerate(texts):
            subwords, raw_edges = self._tokenize_and_align(text)

            # Filter to vocab if specified
            if vocab_set:
                valid_indices = set()
                for i, sw in enumerate(subwords):
                    if sw in vocab_set:
                        valid_indices.add(i)
            else:
                valid_indices = set(range(len(subwords)))

            # Build node list with unique names
            nodes = []
            idx_map = {}  # original index -> new index
            for orig_idx in sorted(valid_indices):
                new_idx = len(nodes)
                idx_map[orig_idx] = new_idx
                node_name = f"{subwords[orig_idx]}_{new_idx}"
                nodes.append((node_name, subwords[orig_idx]))

            # Remap edges
            edges = []
            for src, dst, etype in raw_edges:
                if src in idx_map and dst in idx_map:
                    src_name = nodes[idx_map[src]][0]
                    dst_name = nodes[idx_map[dst]][0]
                    edges.append((src_name, dst_name, etype))

            # Ensure at least one node
            if not nodes:
                fallback = subwords[0] if subwords else "[UNK]"
                nodes = [(f"{fallback}_0", fallback)]
                edges = []

            all_nodes.append(nodes)
            all_edges.append(edges)

            if doc_id % 5000 == 0 and doc_id > 0:
                print(f"  Processed {doc_id}/{len(texts)} documents")

        return all_nodes, all_edges

    def build_graphtm_graphs(
        self,
        texts,
        vocab_symbols,
        hypervector_size=1024,
        hypervector_bits=4,
        init_with=None,
    ):
        """Build GraphTM-compatible Graphs object from texts.

        Args:
            texts: list of text strings
            vocab_symbols: list of subword token strings (the HV symbol space)
            hypervector_size: HV dimension
            hypervector_bits: active bits per HV
            init_with: existing Graphs object (for test set; copies config)

        Returns:
            Graphs object ready for GraphTM training
        """
        from GraphTsetlinMachine.graphs import Graphs

        num_graphs = len(texts)
        vocab_set = set(vocab_symbols)
        edge_types = self.get_edge_types()

        # Process all documents
        print(f"Processing {num_graphs} documents...")
        doc_nodes, doc_edges = self.process_documents(texts, vocab_set)

        # Initialize Graphs
        symbols = list(vocab_symbols)
        if init_with is not None:
            graphs = Graphs(num_graphs, init_with=init_with)
        else:
            graphs = Graphs(
                num_graphs,
                symbols=symbols,
                hypervector_size=hypervector_size,
                hypervector_bits=hypervector_bits,
            )

        # Set node counts
        for doc_id in range(num_graphs):
            graphs.set_number_of_graph_nodes(doc_id, len(doc_nodes[doc_id]))

        graphs.prepare_node_configuration()

        # Add nodes with outgoing edge counts
        for doc_id in range(num_graphs):
            edge_count = Counter()
            for src, dst, etype in doc_edges[doc_id]:
                edge_count[src] += 1

            for node_name, subword in doc_nodes[doc_id]:
                n_out = edge_count.get(node_name, 0)
                graphs.add_graph_node(doc_id, node_name, n_out)

        graphs.prepare_edge_configuration()

        # Add edges
        for doc_id in range(num_graphs):
            for src, dst, etype in doc_edges[doc_id]:
                graphs.add_graph_node_edge(doc_id, src, dst, etype)

        # Add node properties (subword symbol)
        for doc_id in range(num_graphs):
            for node_name, subword in doc_nodes[doc_id]:
                graphs.add_graph_node_property(doc_id, node_name, subword)

        # Encode
        print("Encoding graphs...")
        graphs.encode()

        return graphs
