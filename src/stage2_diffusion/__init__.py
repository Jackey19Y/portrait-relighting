"""Member B: implement the refiner interface for IC-Light FC/FBC."""


def mock_refine(prior, foreground, normal, background, meta, config):
    """Pass through the prior to exercise the disk contract without weights."""
    return prior.copy()


def control_weight(step, total_steps, config):
    """Return the ControlNet weight for a zero-indexed active denoising step."""
    if not 0 <= step < total_steps:
        raise ValueError("Step must be inside the active denoising schedule")
    return config["control_scale"] if step / total_steps < config["control_end_step"] else 0.0
