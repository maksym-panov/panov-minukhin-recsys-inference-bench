from __future__ import annotations

from pathlib import Path

import torch

from niser_proxy import build_default

SEED = 0


def main() -> None:
    torch.manual_seed(SEED)
    model = build_default().eval()
    example = torch.randint(low=0, high=10_000, size=(1, 16), dtype=torch.long)
    example[:, -3:] = 0
    with torch.no_grad():
        scripted = torch.jit.trace(model, example, strict=False)
    out = Path(__file__).resolve().parent / "model.pt"
    torch.jit.save(scripted, str(out))
    params = sum(p.numel() for p in model.parameters())
    print(f"{out} params={params} size={out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
