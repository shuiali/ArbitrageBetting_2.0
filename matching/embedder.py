"""
matching/embedder.py

BGE-M3 sentence embedding wrapper via sentence-transformers.

Maintains a dual-layer cache:
  _vec_cache: OrderedDict[title_str → np.ndarray]
  _id_map:    Dict[market_id → title_str]

Only calls the model for titles not already in the cache.
Supports persistent pkl cache on disk.
"""

import logging
import os
import pickle
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from config import settings
from models.market import UnifiedMarket

logger = logging.getLogger(__name__)

_MODEL_NAME = "BAAI/bge-m3"


class Embedder:
    def __init__(self) -> None:
        self._model = None
        self._device: Optional[str] = None
        self._vec_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._id_map: Dict[str, str] = {}  # market_id → title
        self._last_save: float = 0.0
        self._cache_dirty: bool = False
        self._load_cache()

    # ── Public API ────────────────────────────────────────────────

    def embed_strings(
        self, texts: List[str], *, batch_size: int = 0,
    ) -> Dict[str, np.ndarray]:
        """
        Embed a batch of strings. Returns {text → normalised vector}.
        Cached texts are served from cache; only new texts hit the model.
        """
        if not texts:
            return {}

        # Split into cached and uncached
        uncached = [t for t in texts if t not in self._vec_cache]
        if uncached:
            self._ensure_model()
            bs = batch_size or self._auto_batch_size()
            logger.info(
                "Embedding %d new strings (batch_size=%d, device=%s)",
                len(uncached), bs, self._device,
            )
            vectors = self._model.encode(
                uncached,
                batch_size=bs,
                show_progress_bar=len(uncached) > 200,
                normalize_embeddings=True,
            )
            for text, vec in zip(uncached, vectors):
                self._vec_cache[text] = vec.astype(np.float32)
            self._cache_dirty = True
            self._maybe_save_cache()

        return {t: self._vec_cache[t] for t in texts if t in self._vec_cache}

    def embed_markets(
        self, markets: List[UnifiedMarket], *, batch_size: int = 0,
    ) -> Dict[str, np.ndarray]:
        """
        Embed market titles. Returns {market_id → normalised vector}.
        Uses the id_map to check if a market has already been embedded.
        """
        if not markets:
            return {}

        # Separate into known and unknown
        titles_to_embed: List[str] = []
        for m in markets:
            if m.market_id not in self._id_map or m.title not in self._vec_cache:
                titles_to_embed.append(m.title)
                self._id_map[m.market_id] = m.title
            else:
                self._id_map[m.market_id] = m.title

        if titles_to_embed:
            unique_titles = list(set(titles_to_embed))
            self.embed_strings(unique_titles, batch_size=batch_size)

        result: Dict[str, np.ndarray] = {}
        for m in markets:
            title = self._id_map.get(m.market_id, m.title)
            vec = self._vec_cache.get(title)
            if vec is not None:
                result[m.market_id] = vec
        return result

    def get_vector(self, market_id: str) -> Optional[np.ndarray]:
        """Look up a previously embedded market."""
        title = self._id_map.get(market_id)
        if title is None:
            return None
        return self._vec_cache.get(title)

    # ── Model management ─────────────────────────────────────────

    def _ensure_model(self) -> None:
        if self._model is not None:
            return

        import torch
        from sentence_transformers import SentenceTransformer

        if torch.cuda.is_available():
            self._device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"

        logger.info("Loading %s on device=%s", _MODEL_NAME, self._device)
        self._model = SentenceTransformer(_MODEL_NAME, device=self._device)
        logger.info("Model loaded (dim=%d).", self._model.get_sentence_embedding_dimension())

    def _auto_batch_size(self) -> int:
        override = settings.embedding_batch_size_override
        if override > 0:
            return override
        if self._device == "cuda":
            try:
                import torch
                vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
                return max(4, int(vram_gb * settings.embedding_batch_vram_factor))
            except Exception:
                return 64
        if self._device == "mps":
            return 32
        return 16

    # ── Cache persistence ─────────────────────────────────────────

    def _cache_path(self) -> Optional[Path]:
        if not settings.embedding_cache_enabled:
            return None
        return Path(settings.embedding_cache_path)

    def _load_cache(self) -> None:
        path = self._cache_path()
        if path is None or not path.exists():
            return
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                loaded_vecs = data.get("vec_cache", {})
                loaded_ids = data.get("id_map", {})
                if isinstance(loaded_vecs, dict):
                    self._vec_cache = OrderedDict(loaded_vecs)
                if isinstance(loaded_ids, dict):
                    self._id_map = loaded_ids
                logger.info(
                    "Loaded embedding cache: %d vectors, %d id mappings",
                    len(self._vec_cache), len(self._id_map),
                )
        except Exception as exc:
            logger.warning("Failed to load embedding cache: %s", exc)

    def _maybe_save_cache(self) -> None:
        if not self._cache_dirty:
            return
        now = time.time()
        if (now - self._last_save) < settings.embedding_cache_save_interval_seconds:
            return
        self._save_cache()

    def _save_cache(self) -> None:
        path = self._cache_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "vec_cache": dict(self._vec_cache),
                "id_map": self._id_map,
            }
            with open(path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            self._last_save = time.time()
            self._cache_dirty = False
            logger.debug(
                "Saved embedding cache: %d vectors", len(self._vec_cache),
            )
        except Exception as exc:
            logger.warning("Failed to save embedding cache: %s", exc)

    def flush_cache(self) -> None:
        """Force save the cache to disk."""
        if self._cache_dirty:
            self._save_cache()
