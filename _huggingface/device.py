import torch

def pick_device(prefer: str | None = None) -> str:
    """
    prefer: "cuda"|"mps"|"cpu"|None
    Returns: "cuda" or "mps" or "cpu"
    """
    if prefer:
        prefer = prefer.lower()
        if prefer == "cuda" and torch.cuda.is_available():
            return "cuda"
        if prefer == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if prefer == "cpu":
            return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
