"""Advanced uncertainty estimators for code generation experiments.

The functions in this module are model-agnostic and operate on cached
candidate data. Methods whose original formulation requires a learned model
or task-specific training are explicitly named ``adapted`` or ``proxy``.
"""

from __future__ import annotations

import ast
import difflib
import functools
import keyword
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np


EPS = 1e-12


def _probabilities(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    array = np.clip(array, 0.0, None)
    total = float(array.sum())
    if total <= 0 or not np.isfinite(total):
        return np.full(array.shape, 1.0 / max(array.size, 1), dtype=np.float64)
    return array / total


def shannon_entropy(values: Sequence[float]) -> float:
    probs = _probabilities(values)
    nonzero = probs[probs > 0]
    return float(-(nonzero * np.log2(nonzero)).sum())


def kl_divergence(left: Sequence[float], right: Sequence[float]) -> float:
    p = _probabilities(left)
    q = np.clip(_probabilities(right), EPS, None)
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def jensen_shannon_divergence(
    left: Sequence[float], right: Sequence[float]
) -> float:
    p = _probabilities(left)
    q = _probabilities(right)
    middle = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, middle) + 0.5 * kl_divergence(q, middle)


def ensemble_distribution_uncertainty(
    probability_samples: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Exact MI/EPKL/RMI for aligned predictive distributions.

    All samples must use the same vocabulary and ordering. This is suitable
    for MC dropout or same-tokenizer ensembles, not cross-model token logits.
    """

    if not probability_samples:
        return {
            "mutual_information": 0.0,
            "epkl": 0.0,
            "reverse_mutual_information": 0.0,
        }
    samples = np.stack([_probabilities(item) for item in probability_samples])
    mean = samples.mean(axis=0)
    mutual_information = shannon_entropy(mean) - float(
        np.mean([shannon_entropy(item) for item in samples])
    )
    reverse_mi = float(np.mean([kl_divergence(mean, item) for item in samples]))
    pairwise = [
        kl_divergence(samples[i], samples[j])
        for i in range(len(samples))
        for j in range(len(samples))
    ]
    return {
        "mutual_information": max(0.0, mutual_information),
        "epkl": float(np.mean(pairwise)),
        "reverse_mutual_information": reverse_mi,
    }


def code_token_relevance(token_text: str) -> float:
    """Cheap code-specific relevance weight used by the SAR adaptation."""

    stripped = token_text.strip()
    if not stripped:
        return 0.15
    if stripped in keyword.kwlist:
        return 1.5
    if any(char.isalpha() or char == "_" for char in stripped):
        return 1.2
    if any(char in "=<>+-*/%@&|^~" for char in stripped):
        return 1.0
    if stripped in {":", ",", ".", "(", ")", "[", "]", "{", "}"}:
        return 0.45
    return 0.7


def sar_code_uncertainty_adapted(
    token_nlls: Sequence[float], token_texts: Sequence[str]
) -> float:
    """SAR-inspired relevance-weighted sequence uncertainty.

    This is an adaptation: lexical code relevance replaces SAR's learned
    semantic relevance model.
    """

    if not token_nlls:
        return 0.0
    weights = np.asarray(
        [code_token_relevance(text) for text in token_texts], dtype=np.float64
    )
    values = np.asarray(token_nlls, dtype=np.float64)
    length = min(len(values), len(weights))
    if length == 0:
        return float(values.mean())
    return float(np.average(values[:length], weights=weights[:length]))


def ccp_code_decision_entropy_proxy(
    token_entropies: Sequence[float], token_texts: Sequence[str]
) -> float:
    """CCP-inspired proxy restricted to code decision tokens."""

    selected = [
        float(value)
        for value, text in zip(token_entropies, token_texts)
        if code_token_relevance(text) >= 1.0
    ]
    return float(np.mean(selected)) if selected else 0.0


class _NormalizeIdentifiers(ast.NodeTransformer):
    def __init__(self) -> None:
        self.names: Dict[str, str] = {}

    def _name(self, value: str) -> str:
        if value not in self.names:
            self.names[value] = f"v{len(self.names)}"
        return self.names[value]

    def visit_Name(self, node: ast.Name):  # noqa: N802
        node.id = self._name(node.id)
        return node

    def visit_arg(self, node: ast.arg):  # noqa: N802
        node.arg = self._name(node.arg)
        return node


def normalized_ast_dump(code: str) -> str:
    try:
        tree = ast.parse(code)
    except (SyntaxError, MemoryError, RecursionError):
        return "<syntax-error>"
    tree = _NormalizeIdentifiers().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.dump(tree, annotate_fields=False, include_attributes=False)


def ast_feature_counts(code: str) -> Counter:
    try:
        tree = ast.parse(code)
    except (SyntaxError, MemoryError, RecursionError):
        return Counter({"SyntaxError": 1})
    tree = _NormalizeIdentifiers().visit(tree)
    features: Counter = Counter()
    for node in ast.walk(tree):
        features[type(node).__name__] += 1
        if isinstance(node, ast.Name):
            features[f"Name:{node.id}"] += 1
        elif isinstance(node, ast.Constant):
            features[f"Constant:{type(node.value).__name__}"] += 1
        elif isinstance(node, ast.operator):
            features[f"Operator:{type(node).__name__}"] += 1
    return features


def _aligned_counter_vectors(counters: Sequence[Counter]) -> List[np.ndarray]:
    keys = sorted({key for counter in counters for key in counter})
    if not keys:
        return [np.ones(1, dtype=np.float64) for _ in counters]
    return [np.asarray([counter[key] for key in keys], dtype=np.float64) for counter in counters]


def ast_structural_jsd(codes: Sequence[str]) -> float:
    if len(codes) < 2:
        return 0.0
    vectors = _aligned_counter_vectors([ast_feature_counts(code) for code in codes])
    distances = [
        jensen_shannon_divergence(vectors[i], vectors[j])
        for i in range(len(vectors))
        for j in range(i + 1, len(vectors))
    ]
    return float(np.mean(distances))


def execution_semantic_entropy(
    behavior_signatures: Sequence[str], weights: Optional[Sequence[float]] = None
) -> float:
    if not behavior_signatures:
        return 0.0
    if weights is None:
        weights = [1.0] * len(behavior_signatures)
    masses: Dict[str, float] = defaultdict(float)
    for signature, weight in zip(behavior_signatures, weights):
        masses[str(signature)] += float(weight)
    return shannon_entropy(list(masses.values()))


def likelihood_weighted_execution_entropy(
    behavior_signatures: Sequence[str],
    mean_nlls: Sequence[float],
    temperature: float = 1.0,
) -> float:
    """Length-normalized semantic entropy weighted by candidate likelihood.

    Mean token NLL is used instead of raw sequence probability so that this
    diagnostic is not dominated by candidate length. The method remains an
    adaptation because behavior equivalence is defined by the public probes.
    """

    if not behavior_signatures:
        return 0.0
    if len(behavior_signatures) != len(mean_nlls):
        raise ValueError("behavior signatures and NLLs must have equal length")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    log_weights = -np.asarray(mean_nlls, dtype=np.float64) / temperature
    log_weights -= float(np.max(log_weights))
    weights = np.exp(log_weights)
    return execution_semantic_entropy(behavior_signatures, weights)


def semantic_variation_ratio(behavior_signatures: Sequence[str]) -> float:
    if not behavior_signatures:
        return 0.0
    modal = max(Counter(behavior_signatures).values())
    return 1.0 - modal / len(behavior_signatures)


def per_test_execution_entropy(behavior_signatures: Sequence[str]) -> float:
    """Average output entropy per public input instead of per output vector."""

    if not behavior_signatures:
        return 0.0
    split = [str(signature).split("|") for signature in behavior_signatures]
    width = max(len(items) for items in split)
    entropies = []
    for index in range(width):
        counts = Counter(
            items[index] if index < len(items) else "<missing>" for items in split
        )
        entropies.append(shannon_entropy(list(counts.values())))
    return float(np.mean(entropies))


def first_functional_set_uncertainty(
    behavior_signatures: Sequence[str],
) -> float:
    """Functional-equivalence uncertainty of the first sampled program.

    This is one minus the fraction of sampled programs that share the first
    program's execution signature.  Unlike pool entropy, it directly asks how
    much functional support the program that would normally be returned has.
    """

    if not behavior_signatures:
        return 0.0
    first = str(behavior_signatures[0])
    support = sum(str(signature) == first for signature in behavior_signatures)
    return 1.0 - support / len(behavior_signatures)


def soft_nearest_neighbor_execution_uncertainty(
    behavior_signatures: Sequence[str],
    temperature: float = 0.25,
    epsilon: float = EPS,
) -> float:
    """SNNE-style contrastive uncertainty over execution behaviors.

    Pairwise behavior similarity is contrasted against support from the same
    exact functional-equivalence class.  Singleton functional sets therefore
    receive high uncertainty instead of being hidden by a coarse pool entropy.
    """

    size = len(behavior_signatures)
    if size < 2:
        return 0.0
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    labels = [str(value) for value in behavior_signatures]
    similarity = 1.0 - semantic_distance_matrix(labels)
    losses = []
    for index, label in enumerate(labels):
        logits = np.delete(similarity[index], index) / temperature
        peers = [j for j, other in enumerate(labels) if j != index and other == label]
        maximum = float(np.max(logits))
        denominator = float(np.exp(logits - maximum).sum()) * math.exp(maximum)
        numerator = sum(
            math.exp(float(similarity[index, peer]) / temperature) for peer in peers
        )
        losses.append(-math.log(max(numerator, epsilon) / max(denominator, epsilon)))
    return float(np.mean(losses))


def evidential_execution_entropy_adapted(
    behavior_signatures: Sequence[str],
) -> float:
    """Evidence-theory entropy with Good-Turing unobserved-behavior mass.

    Observed functional sets receive covered empirical mass.  Singleton
    frequency estimates the mass assigned to the whole (unknown) behavior
    frame, so small candidate pools expose partial ignorance explicitly.
    """

    if not behavior_signatures:
        return 0.0
    counts = Counter(str(value) for value in behavior_signatures)
    sample_size = len(behavior_signatures)
    singleton_count = sum(count == 1 for count in counts.values())
    ignorance = min(max(singleton_count / sample_size, 0.0), 1.0)
    coverage = 1.0 - ignorance
    masses = [coverage * count / sample_size for count in counts.values()]
    entropy = -sum(mass * math.log2(max(mass, EPS)) for mass in masses if mass > 0)
    if ignorance > 0:
        frame_size = max(len(counts) + 1, 2)
        entropy -= ignorance * math.log2(
            ignorance / max((2**frame_size) - 1, 1)
        )
    return float(entropy)


def _set_partitions(size: int):
    """Yield canonical set partitions; practical for our six-candidate pools."""

    if size <= 0:
        yield []
        return
    blocks: List[List[int]] = []

    def visit(index: int):
        if index == size:
            yield [list(block) for block in blocks]
            return
        for block_index in range(len(blocks)):
            block = blocks[block_index]
            block.append(index)
            yield from visit(index + 1)
            block.pop()
        blocks.append([index])
        yield from visit(index + 1)
        blocks.pop()

    yield from visit(0)


def execution_structural_entropy_adapted(
    behavior_signatures: Sequence[str],
) -> float:
    """Minimum two-level structural entropy of a behavior-disagreement graph.

    Edge weights are normalized execution distances.  Exact partition search
    is cheap for the six-candidate pilot and avoids a clustering heuristic.
    """

    size = len(behavior_signatures)
    if size < 2:
        return 0.0
    adjacency = semantic_distance_matrix(behavior_signatures)
    np.fill_diagonal(adjacency, 0.0)
    degrees = adjacency.sum(axis=1)
    volume = float(degrees.sum())
    if volume <= EPS:
        return 0.0
    best = float("inf")
    all_nodes = set(range(size))
    for partition in _set_partitions(size):
        entropy = 0.0
        for block in partition:
            block_set = set(block)
            block_volume = float(degrees[block].sum())
            if block_volume <= EPS:
                continue
            outside = list(all_nodes - block_set)
            cut = float(adjacency[np.ix_(block, outside)].sum()) if outside else 0.0
            if cut > EPS:
                entropy -= (cut / volume) * math.log2(block_volume / volume)
            for node in block:
                degree = float(degrees[node])
                if degree > EPS:
                    entropy -= (degree / volume) * math.log2(degree / block_volume)
        best = min(best, entropy)
    return float(best)


def binary_outcome_entropy(outcomes: Sequence[bool]) -> float:
    if not outcomes:
        return 0.0
    passed = sum(bool(value) for value in outcomes)
    return shannon_entropy([passed, len(outcomes) - passed])


@functools.lru_cache(maxsize=65536)
def normalized_edit_distance(left: str, right: str) -> float:
    if left == right:
        return 0.0
    if not left or not right:
        return 1.0
    # Execution signatures are vectors separated by ``|``.  Component-wise
    # disagreement is both more meaningful and much cheaper than character
    # edit distance for long serialized outputs and error messages.
    if "|" in left or "|" in right:
        left_items = left.split("|")
        right_items = right.split("|")
        width = max(len(left_items), len(right_items))
        matches = sum(
            index < len(left_items)
            and index < len(right_items)
            and left_items[index] == right_items[index]
            for index in range(width)
        )
        return 1.0 - matches / max(width, 1)
    if max(len(left), len(right)) > 256:
        return 1.0 - difflib.SequenceMatcher(
            None, left.split(), right.split(), autojunk=False
        ).ratio()
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1] / max(len(left), len(right))


def semantic_distance_matrix(signatures: Sequence[str]) -> np.ndarray:
    size = len(signatures)
    distances = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(i + 1, size):
            distance = normalized_edit_distance(str(signatures[i]), str(signatures[j]))
            distances[i, j] = distances[j, i] = distance
    return distances


def semantic_distance_entropy(signatures: Sequence[str]) -> float:
    if len(signatures) < 2:
        return 0.0
    distances = semantic_distance_matrix(signatures)
    return float(distances[np.triu_indices(len(signatures), 1)].mean())


def density_sensitive_distance_entropy(
    signatures: Sequence[str], bandwidth: float = 0.35
) -> float:
    if len(signatures) < 2:
        return 0.0
    distances = semantic_distance_matrix(signatures)
    similarities = np.exp(-np.square(distances) / max(2.0 * bandwidth**2, EPS))
    density = similarities.mean(axis=1)
    distance_term = distances.mean(axis=1)
    return float(np.mean(distance_term / np.clip(density, EPS, None)))


def semantic_density_scores(
    signatures: Sequence[str], bandwidth: float = 0.35
) -> np.ndarray:
    if not signatures:
        return np.zeros(0, dtype=np.float64)
    distances = semantic_distance_matrix(signatures)
    similarities = np.exp(-np.square(distances) / max(2.0 * bandwidth**2, EPS))
    return similarities.mean(axis=1)


def _kernel_entropy_from_distances(
    distances: np.ndarray, bandwidth: float = 0.35
) -> float:
    if distances.shape[0] < 2:
        return 0.0
    kernel = np.exp(-np.square(distances) / max(2.0 * bandwidth**2, EPS))
    kernel = 0.5 * (kernel + kernel.T)
    density_matrix = kernel / max(float(np.trace(kernel)), EPS)
    eigenvalues = np.linalg.eigvalsh(density_matrix)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    eigenvalues = eigenvalues / max(float(eigenvalues.sum()), EPS)
    nonzero = eigenvalues[eigenvalues > EPS]
    return float(-(nonzero * np.log2(nonzero)).sum())


def _renyi2_kernel_entropy_from_distances(
    distances: np.ndarray, bandwidth: float = 0.35
) -> float:
    """Order-2 matrix Renyi entropy of an RBF similarity kernel."""

    if distances.shape[0] < 2:
        return 0.0
    kernel = np.exp(-np.square(distances) / max(2.0 * bandwidth**2, EPS))
    kernel = 0.5 * (kernel + kernel.T)
    density_matrix = kernel / max(float(np.trace(kernel)), EPS)
    purity = float(np.trace(density_matrix @ density_matrix))
    return float(-np.log2(max(purity, EPS)))


def _rbf_kernel(distances: np.ndarray, bandwidth: float) -> np.ndarray:
    if distances.size == 0:
        return np.zeros_like(distances, dtype=np.float64)
    kernel = np.exp(-np.square(distances) / max(2.0 * bandwidth**2, EPS))
    return 0.5 * (kernel + kernel.T)


def _kernel_entropy_from_kernel(kernel: np.ndarray) -> float:
    if kernel.shape[0] < 2:
        return 0.0
    density_matrix = kernel / max(float(np.trace(kernel)), EPS)
    eigenvalues = np.linalg.eigvalsh(0.5 * (density_matrix + density_matrix.T))
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    eigenvalues /= max(float(eigenvalues.sum()), EPS)
    nonzero = eigenvalues[eigenvalues > EPS]
    return float(-(nonzero * np.log2(nonzero)).sum())


def _density_from_distances(
    distances: np.ndarray, bandwidth: float = 0.35
) -> np.ndarray:
    if distances.size == 0:
        return np.zeros(0, dtype=np.float64)
    similarities = np.exp(-np.square(distances) / max(2.0 * bandwidth**2, EPS))
    return similarities.mean(axis=1)


def semantic_density_uncertainty(
    signatures: Sequence[str], bandwidth: float = 0.35
) -> float:
    density = semantic_density_scores(signatures, bandwidth)
    return float(np.mean(-np.log(np.clip(density, EPS, None)))) if density.size else 0.0


def kernel_language_entropy(
    signatures: Sequence[str], bandwidth: float = 0.35
) -> float:
    """Von Neumann entropy of an RBF semantic kernel."""

    return _kernel_entropy_from_distances(
        semantic_distance_matrix(signatures), bandwidth
    )


def lexical_kernel_entropy(codes: Sequence[str], bandwidth: float = 0.35) -> float:
    normalized = [" ".join(code.split()) for code in codes]
    return _kernel_entropy_from_distances(
        semantic_distance_matrix(normalized), bandwidth
    )


def lexical_density_scores(
    codes: Sequence[str], bandwidth: float = 0.35
) -> np.ndarray:
    normalized = [" ".join(code.split()) for code in codes]
    return _density_from_distances(semantic_distance_matrix(normalized), bandwidth)


def ast_distance_matrix(codes: Sequence[str]) -> np.ndarray:
    counters = [ast_feature_counts(code) for code in codes]
    vectors = _aligned_counter_vectors(counters)
    distances = np.zeros((len(codes), len(codes)), dtype=np.float64)
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            distance = jensen_shannon_divergence(vectors[i], vectors[j])
            distances[i, j] = distances[j, i] = distance
    return distances


def ast_kernel_entropy(codes: Sequence[str], bandwidth: float = 0.35) -> float:
    return _kernel_entropy_from_distances(ast_distance_matrix(codes), bandwidth)


def ast_density_scores(codes: Sequence[str], bandwidth: float = 0.35) -> np.ndarray:
    return _density_from_distances(ast_distance_matrix(codes), bandwidth)


def hidden_cosine_distance_matrix(
    hidden_embeddings: Sequence[Sequence[float]],
) -> np.ndarray:
    embeddings = np.asarray(hidden_embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) == 0:
        return np.zeros((0, 0), dtype=np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.clip(norms, EPS, None)
    similarities = np.clip(normalized @ normalized.T, -1.0, 1.0)
    distances = np.clip(1.0 - similarities, 0.0, 2.0) / 2.0
    np.fill_diagonal(distances, 0.0)
    return distances


def hidden_kernel_entropy(
    hidden_embeddings: Sequence[Sequence[float]], bandwidth: float = 0.2
) -> float:
    return _kernel_entropy_from_distances(
        hidden_cosine_distance_matrix(hidden_embeddings), bandwidth
    )


def hidden_density_scores(
    hidden_embeddings: Sequence[Sequence[float]], bandwidth: float = 0.2
) -> np.ndarray:
    return _density_from_distances(
        hidden_cosine_distance_matrix(hidden_embeddings), bandwidth
    )


def hidden_dispersion(hidden_embeddings: Sequence[Sequence[float]]) -> float:
    distances = hidden_cosine_distance_matrix(hidden_embeddings)
    if distances.shape[0] < 2:
        return 0.0
    return float(distances[np.triu_indices(distances.shape[0], 1)].mean())


def execution_renyi2_kernel_entropy(
    behavior_signatures: Sequence[str], bandwidth: float = 0.35
) -> float:
    return _renyi2_kernel_entropy_from_distances(
        semantic_distance_matrix(behavior_signatures), bandwidth
    )


def hidden_renyi2_kernel_entropy(
    hidden_embeddings: Sequence[Sequence[float]], bandwidth: float = 0.2
) -> float:
    return _renyi2_kernel_entropy_from_distances(
        hidden_cosine_distance_matrix(hidden_embeddings), bandwidth
    )


def multiview_kernel_entropy_adapted(
    behavior_signatures: Sequence[str],
    codes: Sequence[str],
    hidden_embeddings: Sequence[Sequence[float]],
) -> float:
    """Fuse execution, AST, lexical, and hidden similarity kernels.

    Kernels are averaged before matrix entropy is computed. This preserves a
    common candidate index while allowing disagreement visible in any view to
    contribute to the pool-level uncertainty.
    """

    size = len(behavior_signatures)
    if size < 2 or len(codes) != size or len(hidden_embeddings) != size:
        return 0.0
    kernels = [
        _rbf_kernel(semantic_distance_matrix(behavior_signatures), 0.35),
        _rbf_kernel(ast_distance_matrix(codes), 0.35),
        _rbf_kernel(
            semantic_distance_matrix([" ".join(code.split()) for code in codes]),
            0.35,
        ),
        _rbf_kernel(hidden_cosine_distance_matrix(hidden_embeddings), 0.2),
    ]
    fused = np.mean(kernels, axis=0)
    return _kernel_entropy_from_kernel(fused)


def multiview_kernel_disagreement_adapted(
    behavior_signatures: Sequence[str],
    codes: Sequence[str],
    hidden_embeddings: Sequence[Sequence[float]],
) -> float:
    """Average normalized disagreement between uncertainty views."""

    size = len(behavior_signatures)
    if size < 2 or len(codes) != size or len(hidden_embeddings) != size:
        return 0.0
    kernels = [
        _rbf_kernel(semantic_distance_matrix(behavior_signatures), 0.35),
        _rbf_kernel(ast_distance_matrix(codes), 0.35),
        _rbf_kernel(
            semantic_distance_matrix([" ".join(code.split()) for code in codes]),
            0.35,
        ),
        _rbf_kernel(hidden_cosine_distance_matrix(hidden_embeddings), 0.2),
    ]
    disagreements = []
    denominator = max(float(size * size), 1.0)
    for left in range(len(kernels)):
        for right in range(left + 1, len(kernels)):
            disagreements.append(
                float(np.square(kernels[left] - kernels[right]).sum() / denominator)
            )
    return float(np.mean(disagreements)) if disagreements else 0.0


def multiview_density_scores_adapted(
    behavior_signatures: Sequence[str],
    codes: Sequence[str],
    hidden_embeddings: Sequence[Sequence[float]],
) -> np.ndarray:
    """Geometric-mean candidate density across four complementary views."""

    size = len(behavior_signatures)
    if size == 0 or len(codes) != size or len(hidden_embeddings) != size:
        return np.zeros(0, dtype=np.float64)
    densities = np.stack(
        [
            semantic_density_scores(behavior_signatures),
            ast_density_scores(codes),
            lexical_density_scores(codes),
            hidden_density_scores(hidden_embeddings),
        ],
        axis=0,
    )
    return np.exp(np.mean(np.log(np.clip(densities, EPS, None)), axis=0))


def eigenscore(hidden_embeddings: Sequence[Sequence[float]], ridge: float = 1e-4) -> float:
    """EigenScore-style log-volume of candidate hidden-state covariance."""

    embeddings = np.asarray(hidden_embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) < 2:
        return 0.0
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    gram = centered @ centered.T / max(embeddings.shape[1], 1)
    eigenvalues = np.linalg.eigvalsh(0.5 * (gram + gram.T))
    return float(np.mean(np.log(np.clip(eigenvalues + ridge, EPS, None))))


def ensemble_semantic_entropy(
    model_signatures: Mapping[str, Sequence[str]],
) -> Dict[str, float]:
    """Behavior-space ensemble entropy for models with different tokenizers."""

    if not model_signatures:
        return {
            "ensemble_semantic_entropy": 0.0,
            "model_disagreement_jsd": 0.0,
            "model_behavior_mutual_information": 0.0,
        }
    labels = sorted(
        {signature for signatures in model_signatures.values() for signature in signatures}
    )
    if not labels:
        return {
            "ensemble_semantic_entropy": 0.0,
            "model_disagreement_jsd": 0.0,
            "model_behavior_mutual_information": 0.0,
        }
    distributions = []
    pooled = Counter()
    for signatures in model_signatures.values():
        counts = Counter(signatures)
        pooled.update(signatures)
        distributions.append([counts[label] for label in labels])
    disagreements = [
        jensen_shannon_divergence(distributions[i], distributions[j])
        for i in range(len(distributions))
        for j in range(i + 1, len(distributions))
    ]
    total_entropy = shannon_entropy([pooled[label] for label in labels])
    within_model_entropy = float(
        np.mean([shannon_entropy(distribution) for distribution in distributions])
    )
    return {
        "ensemble_semantic_entropy": total_entropy,
        "model_disagreement_jsd": float(np.mean(disagreements)) if disagreements else 0.0,
        "model_behavior_mutual_information": max(
            0.0, total_entropy - within_model_entropy
        ),
    }


@dataclass
class LogisticFusion:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    def predict_proba(self, features: Sequence[Sequence[float]]) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        normalized = (values - self.mean) / self.scale
        logits = np.clip(normalized @ self.weights + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))


def fit_neurosym_calibrated_fusion_adapted(
    features: Sequence[Sequence[float]],
    labels: Sequence[int],
    learning_rate: float = 0.05,
    steps: int = 800,
    l2: float = 1e-2,
) -> LogisticFusion:
    """NeuroSym-style calibrated fusion using a transparent logistic model."""

    values = np.asarray(features, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(targets) or len(values) < 2:
        raise ValueError("Fusion calibration requires at least two labeled feature rows")
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < EPS] = 1.0
    normalized = (values - mean) / scale
    weights = np.zeros(values.shape[1], dtype=np.float64)
    prior = float(np.clip(targets.mean(), 1e-4, 1.0 - 1e-4))
    bias = math.log(prior / (1.0 - prior))
    for _ in range(steps):
        logits = np.clip(normalized @ weights + bias, -30.0, 30.0)
        predictions = 1.0 / (1.0 + np.exp(-logits))
        error = predictions - targets
        weights -= learning_rate * (normalized.T @ error / len(values) + l2 * weights)
        bias -= learning_rate * float(error.mean())
    return LogisticFusion(mean=mean, scale=scale, weights=weights, bias=bias)


def extract_uncertain_ast_regions_adapted(
    code: str,
    line_scores: Mapping[int, float],
    coverage: float = 0.8,
) -> List[Dict[str, float]]:
    """RisCoSet-inspired AST region extraction from calibrated line scores."""

    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    try:
        tree = ast.parse(code)
    except (SyntaxError, MemoryError, RecursionError):
        return []
    regions = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt) or not hasattr(node, "lineno"):
            continue
        end = int(getattr(node, "end_lineno", node.lineno))
        score = max(float(line_scores.get(line, 0.0)) for line in range(node.lineno, end + 1))
        regions.append(
            {
                "node_type": type(node).__name__,
                "start_line": int(node.lineno),
                "end_line": end,
                "score": score,
            }
        )
    regions.sort(
        key=lambda item: (
            -item["score"],
            item["end_line"] - item["start_line"],
            item["start_line"],
        )
    )
    total = sum(max(item["score"], 0.0) for item in regions)
    if total <= 0:
        return regions[:1]
    selected = []
    mass = 0.0
    for region in regions:
        selected.append(region)
        mass += max(region["score"], 0.0)
        if mass / total >= coverage:
            break
    return selected


def conformal_quantile(scores: Sequence[float], alpha: float = 0.1) -> float:
    """Finite-sample split-conformal upper quantile."""

    values = np.sort(np.asarray(scores, dtype=np.float64))
    if values.size == 0:
        raise ValueError("Calibration scores must not be empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rank = int(math.ceil((values.size + 1) * (1.0 - alpha))) - 1
    return float(values[min(max(rank, 0), values.size - 1)])


def gps_conformal_budget_adapted(
    uncertainty: float,
    calibration_scores: Sequence[float],
    min_budget: int,
    max_budget: int,
    alpha: float = 0.1,
) -> int:
    """GPS-inspired adaptive candidate budget with split-conformal thresholds."""

    if min_budget < 1 or max_budget < min_budget:
        raise ValueError("Require 1 <= min_budget <= max_budget")
    threshold = conformal_quantile(calibration_scores, alpha)
    if threshold <= EPS:
        return max_budget if uncertainty > threshold else min_budget
    ratio = min(max(uncertainty / threshold, 0.0), 1.0)
    return int(round(min_budget + ratio * (max_budget - min_budget)))

