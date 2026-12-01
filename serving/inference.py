"""
SageMaker PyTorch inference handler. The same module is reused inside
the Lambda container — it only depends on torch + the standard library.

Input  (JSON): {"sessions": [[item_id, item_id, ...], ...]}
Output (JSON): {"top_k": [[id, id, ...], ...], "elapsed_ms": float}
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

MAX_LEN = 32

_MODEL: torch.jit.ScriptModule | None = None


def _load_model(model_dir: str) -> torch.jit.ScriptModule:
    path = Path(model_dir) / "model.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    threads = int(os.environ.get("TORCH_NUM_THREADS", "0"))
    if threads:
        torch.set_num_threads(threads)
    mod = torch.jit.load(str(path), map_location=device).eval()
    return mod


def model_fn(model_dir: str) -> torch.jit.ScriptModule:
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model(model_dir)
    return _MODEL


def input_fn(request_body: str | bytes, content_type: str = "application/json"):
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    payload = json.loads(request_body)
    sessions = payload["sessions"]
    batch = []
    for s in sessions:
        s = list(s)[-MAX_LEN:]
        s = [0] * (MAX_LEN - len(s)) + s
        batch.append(s)
    return torch.tensor(batch, dtype=torch.long)


def predict_fn(input_tensor: torch.Tensor, model: torch.jit.ScriptModule) -> dict:
    device = next(model.parameters()).device
    x = input_tensor.to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        _, top_k = model(x)
    elapsed = (time.perf_counter() - t0) * 1000.0
    return {"top_k": top_k.cpu().tolist(), "elapsed_ms": elapsed}


def output_fn(prediction: dict, accept: str = "application/json") -> str:
    return json.dumps(prediction)
