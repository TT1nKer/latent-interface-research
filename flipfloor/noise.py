"""Build perturbed copies of a torch module that change its outputs by a chosen amount."""
import torch


def _floating(state):
    return [k for k, v in state.items() if torch.is_floating_point(v)]


def function_size(module, forward, state, base_state=None):
    """Root mean square change in forward(module) when `state` replaces the module's weights.

    forward(module) must return a tensor computed on fixed reference inputs, for a policy its
    deterministic actions on states the unchanged policy visits. The module is left unchanged.
    """
    keep = {k: v.clone() for k, v in module.state_dict().items()}
    base_state = keep if base_state is None else base_state
    try:
        with torch.inference_mode():
            module.load_state_dict(base_state, strict=True)
            original = forward(module).clone()
            module.load_state_dict(state, strict=True)
            return float(torch.sqrt(torch.mean((forward(module) - original) ** 2)))
    finally:
        module.load_state_dict(keep, strict=True)


def matched_noise(module, forward, like=None, target_size=None, seed=0, tolerance=0.01):
    """A Gaussian perturbation of `module` whose effect on forward(module) has a chosen size.

    like: state dict of an updated copy. The noise then gives every tensor the same share of the
          total change as the update did, and matches the update's function size.
    target_size: use instead of, or to override, the size taken from `like`. Without `like`, each
          tensor's noise is proportional to that tensor's own norm.
    Returns (state_dict, info). The module itself is left unchanged.
    """
    base = {k: v.clone() for k, v in module.state_dict().items()}
    names = _floating(base)
    if like is None and target_size is None:
        raise ValueError("Give an updated state dict to imitate, a target size, or both")
    if like is not None:
        scale = {k: float(torch.linalg.norm(like[k].to(base[k].dtype) - base[k])) for k in names}
        if target_size is None:
            target_size = function_size(module, forward, like, base)
    else:
        scale = {k: float(torch.linalg.norm(base[k])) for k in names}
    if target_size <= 0 or not any(scale.values()):
        raise ValueError("Nothing to match: the target size or every layer scale is zero")
    generator = torch.Generator().manual_seed(seed)
    direction = {}
    for k in names:
        z = torch.randn(base[k].shape, generator=generator, dtype=base[k].dtype)
        norm = float(torch.linalg.norm(z))
        direction[k] = z * (scale[k] / norm) if norm else z

    def along(c):
        return {k: (base[k] + c * direction[k] if k in direction else base[k].clone()) for k in base}

    def size(c):
        return function_size(module, forward, along(c), base)

    low, high = 0.0, 1.0
    while size(high) < target_size:
        high *= 2
        if high > 1e9:
            raise ValueError("forward(module) does not respond to this perturbation")
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if size(middle) < target_size else (low, middle)
    c = (low + high) / 2
    achieved = size(c)
    if abs(achieved / target_size - 1) > tolerance:
        raise ValueError(f"Reached function size {achieved:.3g}, wanted {target_size:.3g}")
    state = along(c)
    change = torch.sqrt(sum(((state[k] - base[k]) ** 2).sum() for k in names))
    weight = torch.sqrt(sum((base[k] ** 2).sum() for k in names))
    return state, {"seed": seed, "coefficient": c, "function_size": achieved, "target_size": float(target_size),
                   "relative_weight_change": float(change / weight)}
