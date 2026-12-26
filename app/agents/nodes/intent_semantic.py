"""Optional in-process intent vote. It can never authorize an operation.

Reuse an already local encoder. Cache domain prototypes only, never a user query.
Nearest exemplar plus label centroid reduces brittle nearest-neighbour matches.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from app.agents.nodes.intent_examples import EXAMPLES
from app.core.enums import IntentLabel
from app.providers.embeddings import BgeM3EmbeddingProvider

logger = logging.getLogger(__name__)
LABELS = tuple(x.value for x in IntentLabel)
SAFE_HINTS = frozenset(
    {
        IntentLabel.GREETING,
        IntentLabel.CHITCHAT,
        IntentLabel.FAQ_POLICY,
        IntentLabel.COMPLAINT,
        IntentLabel.COUPON,
        IntentLabel.RECOMMENDATION,
        IntentLabel.PRODUCT_CONSULT,
        IntentLabel.LOGISTICS,
        IntentLabel.ORDER_INQUIRY,
        IntentLabel.HUMAN_HANDOFF,
        IntentLabel.OUT_OF_SCOPE,
    }
)
BROAD = {
    IntentLabel.GREETING,
    IntentLabel.CHITCHAT,
    IntentLabel.FAQ_POLICY,
    IntentLabel.PRODUCT_CONSULT,
    IntentLabel.ORDER_INQUIRY,
}


def clean(q: str) -> str:
    return re.sub(r"(?:ORD|SKU)[\-_\dA-Z]+", "编号", q.upper()).strip()


def sparse(q: str) -> Counter[str]:
    q = clean(q)
    return Counter(q[i : i + k] for k in [1, 2] for i in range(len(q) - k + 1))


def cosine(a: Counter[str], b: Counter[str]) -> float:
    dot = sum(w * b.get(k, 0) for k, w in a.items())
    return dot / max(1, (sum(x * x for x in a.values()) * sum(x * x for x in b.values())) ** 0.5)


@dataclass(frozen=True)
class Evidence:
    nearest: IntentLabel
    center: IntentLabel
    lexical: IntentLabel
    similarity: float
    margin: float


def decide(
    result: IntentLabel,
    fallback: IntentLabel,
    evidence: Evidence,
    *,
    offline: bool,
    unclassified: bool,
) -> IntentLabel:
    if offline:
        if (
            unclassified
            and result == IntentLabel.FAQ_POLICY
            and evidence.similarity >= 0.55
            and evidence.center == evidence.nearest
            and evidence.center in SAFE_HINTS
        ):
            return evidence.center
        return result
    if result not in BROAD:
        return result
    # Two votes for the model. Preserve its decision on ties. A secondary
    # signal can request another read path, but never create a financial goal.
    votes = Counter([result, result, fallback, evidence.lexical, evidence.nearest, evidence.center])
    leader, count = votes.most_common(1)[0]
    if count >= 3 and leader in SAFE_HINTS and evidence.similarity >= 0.55:
        return leader
    return result


class LocalVote:
    def __init__(self, embedder: BgeM3EmbeddingProvider):
        self.encoder = embedder
        self._lock = asyncio.Lock()
        self._anchors = tuple(q for k in LABELS for q in EXAMPLES[k])
        self._lexical = tuple(sparse(q) for q in self._anchors)
        self._matrix: Any = None
        self._centers: Any = None
        self._disabled = False

    async def _load(self) -> None:
        if self._matrix is None:
            async with self._lock:
                if self._matrix is None:
                    import numpy as np

                    vecs = await self.encoder.embed(list(map(clean, self._anchors)))
                    matrix = np.asarray(vecs, dtype=np.float32)
                    groups = matrix.reshape(len(LABELS), -1, matrix.shape[1])
                    centers = groups.mean(axis=1)
                    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
                    self._centers, self._matrix = centers, matrix

    async def match(self, q: str) -> Evidence | None:
        if self._disabled or len(q) > 256:
            return None
        try:
            import numpy as np

            await self._load()
            vec = np.asarray((await self.encoder.embed([clean(q)]))[0], dtype=np.float32)
            nearest = (self._matrix @ vec).reshape(len(LABELS), -1).max(axis=1)
            centers = self._centers @ vec
            words = sparse(q)
            lexical = [cosine(words, a) for a in self._lexical]
            ordered = sorted(map(float, nearest), reverse=True)
            if not np.isfinite(nearest).all() or not np.isfinite(centers).all():
                return None
            return Evidence(
                IntentLabel(LABELS[int(nearest.argmax())]),
                IntentLabel(LABELS[int(centers.argmax())]),
                IntentLabel(LABELS[int(np.argmax(lexical)) // (len(lexical) // len(LABELS))]),
                ordered[0],
                ordered[0] - ordered[1],
            )
        except Exception as exc:
            # The local hint is optional. Do not send the text to a remote
            # embedder when local inference is unavailable.
            self._disabled = True
            logger.warning("intent_vote_disabled", extra={"cause": type(exc).__name__})
            return None
