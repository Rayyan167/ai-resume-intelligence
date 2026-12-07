"""
Embedding constants and similarity maths.

EMBEDDING_DIMENSIONS is a constant (not an env var) because it is baked into the database
column type vector(768) by the migrations. 768 is one of the sizes Google recommends for
gemini-embedding-001 (default 3072); it keeps storage small and stays under pgvector's
2000-dimension limit for HNSW indexes on the `vector` type. Reduced-size vectors from
gemini-embedding-001 are not unit length, so GeminiClient.embed() L2-normalises them.
"""
import math
from collections.abc import Sequence

EMBEDDING_DIMENSIONS = 768

# gemini-embedding-001 task types (optimise the vector for how it will be used)
TASK_SIMILARITY = "SEMANTIC_SIMILARITY"  # skill <-> requirement comparison (symmetric)
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"  # resume chunks that will be searched
TASK_QUERY = "RETRIEVAL_QUERY"  # requirement used as a search query


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """cos(a, b) = (a . b) / (|a| * |b|). Range -1..1; 1 = same direction. 0 for zero vectors."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("Vectors must have the same number of dimensions.")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """pgvector's `<=>` operator: 1 - cosine similarity (0 = identical, 2 = opposite)."""
    return 1.0 - cosine_similarity(a, b)
