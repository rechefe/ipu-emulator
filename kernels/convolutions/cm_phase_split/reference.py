import torch


def reference(x: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """The same tensor: only the stored layout changes (pack.py phase_split)."""
    return {"y": x.clone()}
