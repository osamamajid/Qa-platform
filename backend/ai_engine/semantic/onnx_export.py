"""Export trained Siamese encoders to ONNX (+ INT8 dynamic quantization) and build ONNX model bundles.

Needs PyTorch (export time only). The exported bundle runs with onnxruntime alone.
"""
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _quantize(src: Path, dst: Path, op_types: list[str]) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=op_types)


class _HashingForExport(nn.Module):
    """Same math as EmbeddingBag(mean) + MLP + L2 norm, written with padded ids and a mask (ONNX-friendly)."""

    def __init__(self, enc):
        super().__init__()
        self.weight = nn.Parameter(enc.emb.weight.detach().clone())
        self.mlp = enc.mlp

    def forward(self, ids, mask):
        e = F.embedding(ids, self.weight) * mask.unsqueeze(-1)
        mean = e.sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)
        return F.normalize(self.mlp(mean), dim=-1)


def export_hashing(model, out_dir, quantize: bool = True) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = _HashingForExport(model.net).eval()
    ids, mask = torch.zeros((2, 5), dtype=torch.long), torch.ones((2, 5))
    torch.onnx.export(m, (ids, mask), str(out / "encoder.onnx"), input_names=["ids", "mask"], output_names=["emb"],
                      dynamic_axes={"ids": {0: "b", 1: "n"}, "mask": {0: "b", 1: "n"}, "emb": {0: "b"}},
                      opset_version=17, dynamo=False)
    if quantize:
        _quantize(out / "encoder.onnx", out / "encoder.int8.onnx", ["MatMul", "Gemm", "Gather"])
    return out


def export_transformer(st_dir, out_dir, max_len: int = 64, quantize: bool = True) -> Path:
    """sentence-transformers model dir (Transformer + mean Pooling) → ONNX encoder + tokenizer.json."""
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(str(st_dir), device="cpu")
    word, pool = st[0], st[1]
    mode = getattr(pool, "pooling_mode", None)
    if mode is None and getattr(pool, "pooling_mode_mean_tokens", False):  # sentence-transformers < 6
        mode = "mean"
    if mode != "mean":
        raise ValueError("only mean-pooling sentence-transformers models are supported")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = word.auto_model.eval()

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    ids = torch.ones((2, 8), dtype=torch.long)
    torch.onnx.export(Wrap(model), (ids, torch.ones_like(ids)), str(out / "encoder.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["hidden"],
                      dynamic_axes={"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}, "hidden": {0: "b", 1: "n"}},
                      opset_version=17, dynamo=False)
    tok = word.tokenizer
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "encoder_config.json").write_text(json.dumps({
        "max_len": max_len, "dim": word.get_word_embedding_dimension(), "pad_id": tok.pad_token_id,
        "pad_token": tok.pad_token, "pooling": "mean", "source": str(st_dir)}, indent=2), encoding="utf-8")
    if quantize:
        _quantize(out / "encoder.onnx", out / "encoder.int8.onnx", ["MatMul", "Gemm"])
    return out


def export_bundle(src, dst, quantize: bool = True, max_len: int = 64) -> dict:
    """Convert a trained bundle (siamese.pt or sbert/ + lambdamart.txt) into an ONNX bundle."""
    src, dst = Path(src), Path(dst)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    dst.mkdir(parents=True, exist_ok=True)
    if meta["backend"] == "hashing":
        from ai_engine.semantic.torch_models import HashingSiamese
        export_hashing(HashingSiamese.load(src), dst, quantize)
        backend = "onnx-hashing"
    elif meta["backend"] == "sbert":
        export_transformer(src / "sbert", dst, max_len, quantize)
        backend = "onnx-transformer"
    else:
        raise ValueError(f"cannot export backend {meta['backend']}")
    shutil.copy(src / "lambdamart.txt", dst / "lambdamart.txt")
    suffix = "-onnx-int8" if quantize else "-onnx"
    meta.update(backend=backend, encoder_file="encoder.int8.onnx" if quantize else "encoder.onnx",
                version=meta["version"] + suffix, exported_from=meta["version"],
                metrics={**meta.get("metrics", {}), "holdout_measured_on": "float source model (re-run export with --data to measure this file)"})
    (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
