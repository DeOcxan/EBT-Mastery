"""Evaluation under torch.no_grad() (method.md section 5.2)."""

import torch

from equipoise.config import InferenceConfig, ThinkingConfig
from support import TanhEnergy, float64_loop


def test_inference_works_inside_no_grad():
    """The failure mode of evaluating inside torch.no_grad(): gradients must still be available."""
    model = TanhEnergy(context_dim=2, candidate_dim=3, hidden=6, seed=8).double()
    generator = torch.Generator().manual_seed(9)
    context = torch.randn(3, 4, 2, dtype=torch.float64, generator=generator)
    initial = torch.randn(3, 4, 3, dtype=torch.float64, generator=generator) * 2
    loop = float64_loop(ThinkingConfig(step_size=0.3))
    config = InferenceConfig(steps=2)
    reference = loop.infer(model, context, initial, config)
    with torch.no_grad():
        trajectory = loop.infer(model, context, initial, config, final_energy=True)
    assert torch.equal(trajectory.candidates[-1], reference.candidates[-1])
    assert not trajectory.candidates[-1].requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())
