import copy

import torch

from surrogate_model.config import Config
from surrogate_model.cli.train_incremental import _parser, _resolve_slot_selection
from surrogate_model.models.blocks import (
    TargetMultifidelityMFDNN,
    initialize_selected_slot_weights,
)
from surrogate_model.models.checkpoint_utils import build_model_from_checkpoint


def _config():
    cfg = Config()
    cfg.independent_slots = True
    cfg.model_target_names = ["sin_theta", "cos_theta"]
    cfg.low_hidden = [8, 8]
    cfg.adapt_hidden = [8]
    cfg.embed_excitation_num = 6
    cfg.embed_channel_num = 34
    return cfg


def test_slot_selector_accepts_single_multiple_and_repeated_values():
    args = _parser().parse_args(["--slot", "2"])
    assert _resolve_slot_selection(args.slot) == [2]

    args = _parser().parse_args(["--slots", "1,3", "--slot", "2"])
    assert _resolve_slot_selection(args.slot) == [1, 2, 3]

    args = _parser().parse_args([])
    assert _resolve_slot_selection(args.slot) is None


def test_slot_selector_rejects_invalid_values():
    for value in ("0", "4", "1,4"):
        args = _parser().parse_args(["--slot", value])
        try:
            _resolve_slot_selection(args.slot)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid slot selector accepted: {}".format(value))


def test_slot_trainability_is_isolated_to_selected_slot():
    model = TargetMultifidelityMFDNN(_config())
    from surrogate_model.models.blocks import set_slotwise_trainable
    for group in (model.low, model.lin, model.adaptation):
        set_slotwise_trainable(group, [2])
        for slot_index, slot in enumerate(group.slots):
            expected = slot_index == 1
            assert all(parameter.requires_grad == expected for parameter in slot.parameters())


def test_selected_slot_initialization_preserves_other_slots_and_checkpoint_compatibility():
    torch.manual_seed(11)
    parent = TargetMultifidelityMFDNN(_config()).eval()
    parent_state = copy.deepcopy(parent.state_dict())
    inputs = (
        torch.randn(5, 1),
        torch.randn(5, 1),
        torch.tensor([0, 1, 2, 3, 4]),
        torch.tensor([8, 9, 10, 11, 12]),
    )
    with torch.no_grad():
        parent_output = parent(*inputs)

    torch.manual_seed(1234)
    corrected = TargetMultifidelityMFDNN(_config()).eval()
    selected = initialize_selected_slot_weights(corrected, parent_state, [2])
    assert selected == (2,)

    for key, value in corrected.state_dict().items():
        if any(key.startswith(prefix) for prefix in (
            "low.slots.0.", "low.slots.2.",
            "lin.slots.0.", "lin.slots.2.",
            "adaptation.slots.0.", "adaptation.slots.2.",
        )) or key.startswith(("emb_exc.", "emb_ch.")):
            assert torch.equal(value, parent_state[key]), key

    with torch.no_grad():
        corrected_output = corrected(*inputs)
    for old_branch, new_branch in zip(parent_output, corrected_output):
        for name in ("sin_theta", "cos_theta"):
            torch.testing.assert_close(
                old_branch[name][:, [0, 2]],
                new_branch[name][:, [0, 2]],
                rtol=0,
                atol=0,
            )

    checkpoint = {
        "model_type": "TargetMultifidelityMFDNN",
        "target_component": "residue_phase",
        "target_names": ["sin_theta", "cos_theta"],
        "model_target_names": ["sin_theta", "cos_theta"],
        "model_state_dict": corrected.state_dict(),
        "K_max": 3,
        "independent_slots": True,
        "low_hidden": [8, 8],
        "adapt_hidden": [8],
        "dropout_prob": 0.0,
        "use_lora": False,
        "use_modulation": False,
        "mod_gamma": 0.0,
        "embed_excitation_num": 6,
        "embed_excitation_dim": _config().embed_excitation_dim,
        "embed_channel_num": 34,
        "embed_channel_dim": _config().embed_channel_dim,
        "pole_target": "freq_damping",
        "residue_target": "polar",
        "fidelity_mode": "multifidelity",
    }
    restored = build_model_from_checkpoint(checkpoint).eval()
    with torch.no_grad():
        restored_output = restored(*inputs)
    for branch_a, branch_b in zip(corrected_output, restored_output):
        for name in ("sin_theta", "cos_theta"):
            torch.testing.assert_close(branch_a[name], branch_b[name], rtol=0, atol=0)
