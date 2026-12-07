"""Universal zero-leakage MTG Oracle-text semantic encoder (TF-IDF + Truncated SVD-16).

Fit strictly on Forge's full ~28,000-card universal MTG rules corpus (NEVER on deck splits)
with card proper names masked to `~`, producing a compact (~150 KB) frozen JSON projection
that both Python and Java evaluate identically (< 1e-6 diff) for ANY card — seen or unseen.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from .forge_env import REPO_ROOT, resolve_forge_dir

TEXT_EMB_DIM = 16
DEFAULT_TEXT_ENCODER_PATH = REPO_ROOT / "checkpoints" / "oracle_text_svd16.json"

_MANA_PAT = re.compile(r"\{([^}]+)\}")
_PAREN_PAT = re.compile(r"\([^)]*\)")
_TOKEN_PAT = re.compile(r"[a-z0-9_~]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "and", "or", "in", "on", "at", "by", "for",
        "with", "as", "is", "are", "be", "this", "that", "it", "its", "if", "then",
        "from", "into", "their", "your", "you", "may", "can", "have", "has", "was",
    }
)


def normalize_oracle_text(card_name: str, type_line: str, oracle_text: str) -> str:
    """Normalize MTG type + Oracle text with proper card names masked to `~`."""
    text = (oracle_text or "").replace("\\n", " ").replace("\n", " ").replace("\r", " ")
    text = _PAREN_PAT.sub(" ", text)
    if card_name:
        text = re.sub(re.escape(card_name), " ~ ", text, flags=re.IGNORECASE)
        if "," in card_name:
            nick = card_name.split(",", 1)[0].strip()
            if len(nick) >= 3:
                text = re.sub(r"\b" + re.escape(nick) + r"\b", " ~ ", text, flags=re.IGNORECASE)

    def _mana_sub(m: re.Match[str]) -> str:
        raw = m.group(1).strip().upper()
        if raw == "T":
            return " sym_tap "
        if raw == "Q":
            return " sym_untap "
        if raw == "X":
            return " mana_x "
        if raw in ("W", "U", "B", "R", "G", "C"):
            return f" mana_{raw.lower()} "
        if raw.isdigit():
            return " mana_num "
        return " mana_hybrid "

    text = _MANA_PAT.sub(_mana_sub, text)
    combined = f"{type_line or ''} {text}".lower()
    return combined


def tokenize_rules_text(normalized_text: str) -> list[str]:
    """Extract MTG rules unigrams + filtered bigrams (identical to Java OracleTextEncoder)."""
    raw_tokens = _TOKEN_PAT.findall(normalized_text)
    tokens = [t for t in raw_tokens if t and t not in _STOPWORDS]
    out = list(tokens)
    for i in range(len(tokens) - 1):
        out.append(f"{tokens[i]}_{tokens[i + 1]}")
    return out


def parse_forge_cardsfolder(cardsfolder: Path) -> list[tuple[str, str, str]]:
    """Read (name, types, oracle) tuples from all Forge card script files."""
    cards: list[tuple[str, str, str]] = []
    for path in sorted(cardsfolder.rglob("*.txt")):
        name = ""
        types = ""
        oracle_parts: list[str] = []
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("Name:") and not name:
                name = line[5:].strip()
            elif line.startswith("Types:") and not types:
                types = line[6:].strip()
            elif line.startswith("Oracle:"):
                oracle_parts.append(line[7:].strip())
        if name and (types or oracle_parts):
            cards.append((name, types, " ".join(oracle_parts)))
    return cards


def build_universal_oracle_svd(
    forge_dir: Path | None = None,
    out_path: Path = DEFAULT_TEXT_ENCODER_PATH,
    emb_dim: int = TEXT_EMB_DIM,
    max_vocab: int = 1200,
    min_df: int = 25,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Fit a frozen TF-IDF + Truncated SVD-16 projection on Forge's full universal MTG card corpus."""
    forge = resolve_forge_dir(forge_dir)
    cardsfolder = forge / "forge-gui" / "res" / "cardsfolder"
    if not cardsfolder.is_dir():
        raise FileNotFoundError(f"Forge cardsfolder not found: {cardsfolder}")

    cards = parse_forge_cardsfolder(cardsfolder)
    if len(cards) < 1000:
        raise RuntimeError(f"Unexpectedly small Forge card corpus: {len(cards)}")

    doc_tokens: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for name, types, oracle in cards:
        norm = normalize_oracle_text(name, types, oracle)
        toks = tokenize_rules_text(norm)
        cnt = Counter(toks)
        doc_tokens.append(cnt)
        for tok in cnt:
            df[tok] += 1

    n_docs = len(cards)
    max_df = int(0.85 * n_docs)
    # Rank vocabulary by informative corpus frequency (preferring moderate-to-high DF MTG mechanics)
    candidates = [(tok, c) for tok, c in df.items() if min_df <= c <= max_df and len(tok) >= 2]
    candidates.sort(key=lambda kv: (-kv[1], kv[0]))
    vocab = [tok for tok, _ in candidates[:max_vocab]]
    tok_to_idx = {tok: i for i, tok in enumerate(vocab)}
    n_vocab = len(vocab)

    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok in vocab], dtype=np.float32)

    # Build L2-normalized TF-IDF matrix [N_docs, V]
    mat = np.zeros((n_docs, n_vocab), dtype=np.float32)
    for row_idx, cnt in enumerate(doc_tokens):
        for tok, c in cnt.items():
            vi = tok_to_idx.get(tok)
            if vi is not None:
                mat[row_idx, vi] = (1.0 + math.log(float(c))) * idf[vi]
    row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = np.divide(mat, np.maximum(row_norms, 1e-8))

    # Deterministic Truncated SVD via PyTorch
    torch.manual_seed(seed)
    x_t = torch.from_numpy(mat)
    # Center slightly? Keep uncentered LSA so zero-text cards map cleanly to 0-vector!
    _, s_vals, v_mat = torch.svd_lowrank(x_t, q=emb_dim + 8, niter=6)
    proj = v_mat[:, :emb_dim].numpy().astype(np.float64)  # [V, emb_dim]
    # Canonicalize column signs deterministically (largest magnitude element positive)
    for d in range(emb_dim):
        j = int(np.argmax(np.abs(proj[:, d])))
        if proj[j, d] < 0.0:
            proj[:, d] = -proj[:, d]

    # Store combined idf * proj weight per vocabulary term for O(tokens) inference in Java & Python!
    # Raw dot product sum_t tf(t) * w[t, d] -> L2 normalize -> exact 16-dim semantic vector!
    weighted_proj = (idf[:, None].astype(np.float64) * proj)
    # Round to 4 decimals for compact ~150 KB JSON while preserving <1e-5 parity between Python & Java
    weights_dict = {
        tok: [round(float(val), 4) for val in weighted_proj[i]]
        for i, tok in enumerate(vocab)
    }

    payload = {
        "format": "mtg_oracle_svd16_v1",
        "emb_dim": emb_dim,
        "corpus_cards": n_docs,
        "vocab_size": n_vocab,
        "weights": weights_dict,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return {
        "out_path": str(out_path),
        "corpus_cards": n_docs,
        "vocab_size": n_vocab,
        "emb_dim": emb_dim,
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "top_singular_values": [round(float(v), 2) for v in s_vals[:emb_dim].tolist()],
    }


import struct

V5_TEXT_EMB_DIM = 32
DEFAULT_TEXT_ENCODER_V5_PATH = REPO_ROOT / "checkpoints" / "oracle_text_svd32.json"
DEFAULT_DENSE_TABLE_V5_PATH = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"
DENSE_TABLE_MAGIC = b"MTGD32V1"


def fnv1a_64_signed(text: str) -> int:
    """Deterministic 64-bit signed FNV-1a hash over UTF-8 bytes (matches Java OracleTextEncoder)."""
    h = 0xCBF29CE484222325
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    if h >= (1 << 63):
        h -= 1 << 64
    return h


def build_universal_oracle_svd32(
    forge_dir: Path | None = None,
    out_path: Path = DEFAULT_TEXT_ENCODER_V5_PATH,
    max_vocab: int = 2400,
    min_df: int = 15,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Fit a frozen V5 TF-IDF + Truncated SVD-32 projection on Forge's full universal MTG card corpus."""
    info = build_universal_oracle_svd(
        forge_dir=forge_dir,
        out_path=out_path,
        emb_dim=V5_TEXT_EMB_DIM,
        max_vocab=max_vocab,
        min_df=min_df,
        seed=seed,
    )
    obj = json.loads(Path(out_path).read_text(encoding="utf-8"))
    obj["format"] = "mtg_oracle_svd32_v1"
    Path(out_path).write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    return info


def write_dense_oracle_table(
    out_path: Path | str,
    normalized_texts: list[str],
    embeddings: np.ndarray,
    ridge_align: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write sorted big-endian MTGD32V1 int8 dense lookup table + optional 32x32 Ridge SVD alignment."""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(normalized_texts):
        raise ValueError(f"Expected embeddings [N, D] matching {len(normalized_texts)} texts, got {emb.shape}")
    emb_dim = int(emb.shape[1])

    # Deduplicate by signed 64-bit FNV-1a hash of stripped normalized text
    by_hash: dict[int, bytes] = {}
    for text, row in zip(normalized_texts, emb, strict=True):
        key = text.strip()
        if not key:
            continue
        nrm = float(np.linalg.norm(row))
        unit = row / nrm if nrm > 1e-8 else np.zeros(emb_dim, dtype=np.float32)
        q = np.clip(np.rint(unit * 127.0), -127, 127).astype(np.int8)
        by_hash[fnv1a_64_signed(key)] = q.tobytes()

    sorted_items = sorted(by_hash.items(), key=lambda kv: kv[0])
    has_ridge = 1 if ridge_align is not None else 0
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as fh:
        fh.write(DENSE_TABLE_MAGIC)
        fh.write(struct.pack(">iii", emb_dim, len(sorted_items), has_ridge))
        if ridge_align is not None:
            r = np.asarray(ridge_align, dtype=">f4")
            if r.shape != (emb_dim, emb_dim):
                raise ValueError(f"ridge_align must be ({emb_dim}, {emb_dim}), got {r.shape}")
            fh.write(r.tobytes())
        for h_val, q_bytes in sorted_items:
            fh.write(struct.pack(">q", h_val))
            fh.write(q_bytes)
    return {
        "out_path": str(out_p),
        "rows": len(sorted_items),
        "emb_dim": emb_dim,
        "has_ridge": bool(has_ridge),
        "size_kb": round(out_p.stat().st_size / 1024.0, 1),
    }


def build_dense_oracle_table(
    forge_dir: Path | None = None,
    svd32_path: Path = DEFAULT_TEXT_ENCODER_V5_PATH,
    out_path: Path = DEFAULT_DENSE_TABLE_V5_PATH,
    model_name: str = "BAAI/bge-small-en-v1.5",
    emb_dim: int = V5_TEXT_EMB_DIM,
    batch_size: int = 256,
    ridge_lambda: float = 1e-2,
) -> dict[str, Any]:
    """Encode Forge's universal name-masked card corpus via SentenceTransformer -> PCA-32 int8 + Ridge SVD alignment.

    Requires optional `sentence-transformers` extra (runs in ~25s on Colab L4/A100 GPU).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Building dense language embeddings requires `pip install sentence-transformers`."
        ) from exc

    forge = resolve_forge_dir(forge_dir)
    cardsfolder = forge / "forge-gui" / "res" / "cardsfolder"
    cards = parse_forge_cardsfolder(cardsfolder)
    if len(cards) < 1000:
        raise RuntimeError(f"Unexpectedly small Forge card corpus: {len(cards)}")

    if not Path(svd32_path).is_file():
        build_universal_oracle_svd32(forge_dir=forge, out_path=svd32_path)
    svd_enc = OracleTextEncoder.load(svd32_path)

    norm_texts = [normalize_oracle_text(name, types, oracle).strip() for name, types, oracle in cards]
    st_model = SentenceTransformer(model_name)
    raw = st_model.encode(norm_texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
    raw_np = np.asarray(raw, dtype=np.float32)

    # Center + PCA to emb_dim via deterministic PyTorch SVD
    mean_vec = raw_np.mean(axis=0, keepdims=True)
    centered = torch.from_numpy(raw_np - mean_vec)
    torch.manual_seed(20261205)
    _, _, v_mat = torch.svd_lowrank(centered, q=emb_dim + 8, niter=6)
    proj = v_mat[:, :emb_dim].numpy().astype(np.float32)
    for d in range(emb_dim):
        j = int(np.argmax(np.abs(proj[:, d])))
        if proj[j, d] < 0.0:
            proj[:, d] = -proj[:, d]
    dense_low = (raw_np - mean_vec) @ proj
    norms = np.linalg.norm(dense_low, axis=1, keepdims=True)
    dense_unit = np.divide(dense_low, np.maximum(norms, 1e-8))

    # Fit Ridge regression aligning TF-IDF SVD-32 fallback vectors directly into PCA-32 dense space
    svd_mat = np.stack([svd_enc.encode(n, t, o) for n, t, o in cards], axis=0).astype(np.float64)
    y_mat = dense_unit.astype(np.float64)
    xtx = svd_mat.T @ svd_mat + ridge_lambda * np.eye(emb_dim, dtype=np.float64)
    xty = svd_mat.T @ y_mat
    w_ridge = np.linalg.solve(xtx, xty).T.astype(np.float32)  # [emb_dim, emb_dim]

    meta = write_dense_oracle_table(out_path, norm_texts, dense_unit, ridge_align=w_ridge)
    meta["model_name"] = model_name
    meta["corpus_cards"] = len(cards)
    return meta


class OracleTextEncoder:
    """Fast frozen Oracle-text encoder matching java/OracleTextEncoder.java (< 1e-6 diff)."""

    def __init__(self, weights: dict[str, list[float]], emb_dim: int = TEXT_EMB_DIM) -> None:
        self.emb_dim = emb_dim
        self.weights = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}

    @classmethod
    def load(cls, path: Path | str = DEFAULT_TEXT_ENCODER_PATH) -> "OracleTextEncoder":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(obj["weights"], emb_dim=int(obj.get("emb_dim", TEXT_EMB_DIM)))

    def encode(self, card_name: str, type_line: str, oracle_text: str) -> np.ndarray:
        norm = normalize_oracle_text(card_name, type_line, oracle_text)
        toks = tokenize_rules_text(norm)
        if not toks:
            return np.zeros(self.emb_dim, dtype=np.float32)
        cnt = Counter(toks)
        vec = np.zeros(self.emb_dim, dtype=np.float64)
        for tok, c in cnt.items():
            w = self.weights.get(tok)
            if w is not None:
                vec += (1.0 + math.log(float(c))) * w
        norm_v = float(np.linalg.norm(vec))
        if norm_v > 1e-8:
            vec /= norm_v
        return vec.astype(np.float32)


class OracleTextEncoderV5:
    """Hybrid V5 32-dim Oracle-text encoder (dense int8 lookup + Ridge-aligned SVD-32 fallback).

    Matches java/OracleTextEncoder.encodeV5 (< 1e-5 diff) across both dense hits and SVD fallback.
    """

    def __init__(
        self,
        svd_encoder: OracleTextEncoder | None = None,
        dense_hashes: np.ndarray | None = None,
        dense_vectors: np.ndarray | None = None,
        ridge_align: np.ndarray | None = None,
        emb_dim: int = V5_TEXT_EMB_DIM,
    ) -> None:
        self.emb_dim = emb_dim
        self.svd_encoder = svd_encoder
        self.dense_hashes = dense_hashes
        self.dense_vectors = dense_vectors
        self.ridge_align = ridge_align

    @classmethod
    def load(
        cls,
        svd32_path: Path | str | None = DEFAULT_TEXT_ENCODER_V5_PATH,
        dense_path: Path | str | None = DEFAULT_DENSE_TABLE_V5_PATH,
    ) -> "OracleTextEncoderV5":
        svd_enc: OracleTextEncoder | None = None
        if svd32_path is not None and Path(svd32_path).is_file():
            svd_enc = OracleTextEncoder.load(svd32_path)
        dense_hashes = None
        dense_vectors = None
        ridge_align = None
        emb_dim = svd_enc.emb_dim if svd_enc is not None else V5_TEXT_EMB_DIM

        if dense_path is not None and Path(dense_path).is_file():
            data = Path(dense_path).read_bytes()
            if data[:8] != DENSE_TABLE_MAGIC:
                raise ValueError(f"Invalid dense table magic in {dense_path}")
            emb_dim, n_rows, has_ridge = struct.unpack_from(">iii", data, 8)
            off = 20
            if has_ridge:
                ridge_bytes = emb_dim * emb_dim * 4
                ridge_align = np.frombuffer(data, dtype=">f4", count=emb_dim * emb_dim, offset=off).astype(
                    np.float64
                ).reshape(emb_dim, emb_dim)
                off += ridge_bytes
            row_stride = 8 + emb_dim
            hashes = np.empty(n_rows, dtype=np.int64)
            vecs = np.empty((n_rows, emb_dim), dtype=np.int8)
            for i in range(n_rows):
                hashes[i] = struct.unpack_from(">q", data, off)[0]
                vecs[i] = np.frombuffer(data, dtype=np.int8, count=emb_dim, offset=off + 8)
                off += row_stride
            dense_hashes = hashes
            dense_vectors = vecs
        return cls(
            svd_encoder=svd_enc,
            dense_hashes=dense_hashes,
            dense_vectors=dense_vectors,
            ridge_align=ridge_align,
            emb_dim=emb_dim,
        )

    def encode(self, card_name: str, type_line: str, oracle_text: str) -> np.ndarray:
        norm = normalize_oracle_text(card_name, type_line, oracle_text).strip()
        if self.dense_hashes is not None and self.dense_vectors is not None and norm:
            h = fnv1a_64_signed(norm)
            idx = int(np.searchsorted(self.dense_hashes, h))
            if 0 <= idx < len(self.dense_hashes) and int(self.dense_hashes[idx]) == h:
                vec = self.dense_vectors[idx].astype(np.float64) / 127.0
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-8:
                    vec /= nrm
                return vec.astype(np.float32)

        if self.svd_encoder is None:
            return np.zeros(self.emb_dim, dtype=np.float32)
        base = self.svd_encoder.encode(card_name, type_line, oracle_text).astype(np.float64)
        if self.ridge_align is not None and base.shape[0] == self.ridge_align.shape[1]:
            vec = self.ridge_align @ base
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-8:
                vec /= nrm
            return vec.astype(np.float32)
        return base.astype(np.float32)


if __name__ == "__main__":
    info16 = build_universal_oracle_svd()
    info32 = build_universal_oracle_svd32()
    print(json.dumps({"svd16": info16, "svd32": info32}, indent=2))

