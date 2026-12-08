import math

import pytest
import torch

from vloop.gate import StopGate, boundary_features, continues
from vloop.prompting import first_valid_box, label_options, option_letters, user_text


def test_boundary_features_shapes_and_values():
    logp = torch.log(torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]]))
    first, second = boundary_features(logp)
    assert first.shape == (4,) and second.shape == (8,)
    assert math.isclose(float(first[0]), 0.7, rel_tol=1e-6)
    assert float(first[3]) == 0.0
    assert float(second[3]) == 0.0                      # top option unchanged
    assert math.isclose(float(second[4]), 0.6 - 0.7, abs_tol=1e-6)
    assert float(second[7]) >= 0.0                      # Jensen-Shannon divergence


def test_single_option_uses_residual_margin():
    (first,) = boundary_features(torch.log(torch.tensor([[0.9]])))
    assert math.isclose(float(first[2]), math.tanh(math.log(0.9 / 0.1) / 4), rel_tol=1e-5)


def test_gate_starts_at_its_bias_and_rule_ties_stop():
    gate = StopGate()
    torch.nn.init.zeros_(gate.output.weight)
    logits = gate(boundary_features(torch.log(torch.tensor([[0.5, 0.5], [0.9, 0.1]]))))
    assert torch.equal(logits, torch.zeros(2))
    assert not continues(0.5) and continues(0.5001)


def test_prompting():
    assert option_letters(["A. x", "B) y", "C: z"]) == ["A", "B", "C"]
    assert label_options(["red", "blue"]) == ["A. red", "B. blue"]
    assert first_valid_box("so \\boxed{Z} then \\boxed{ B }", ["A", "B"]) == "B"
    assert user_text(" Q? ", ["A. a", "B. b"]).endswith("B. b\nGive the final answer as the option letter in \\boxed{}.")
    with pytest.raises(ValueError):
        option_letters(["A. x", "A. y"])
    with pytest.raises(ValueError):
        user_text("Q?", [])
