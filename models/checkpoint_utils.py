from __future__ import annotations

import warnings
import re
from pathlib import Path
from typing import List, Mapping, Optional, Tuple, Union

import torch

from surrogate_model.config import Config
from surrogate_model.models.blocks import (
    MFDNN,
    TargetMFDNN,
    TargetMultifidelityMFDNN,
)


STRUCTURE_FIELDS = (
    "K_max", "embed_excitation_num", "embed_excitation_dim", "embed_channel_num",
    "embed_channel_dim", "low_hidden", "dropout_prob", "use_lora", "lora_rank",
    "lora_alpha", "lora_dropout", "lora_target_hidden_indices", "use_modulation",
    "mod_gamma", "pole_target", "residue_target", "adapt_hidden",
    "model_type", "model_target_names", "target_component",
    "multifidelity_real_loss_weight", "multifidelity_sim_loss_weight",
)


def checkpoint_state_dict(checkpoint: Mapping) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Checkpoint must be a mapping, got {type(checkpoint).__name__}")
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, Mapping) or not state:
        raise RuntimeError("Checkpoint does not contain a non-empty model state dictionary")
    return state


def checkpoint_uses_lora(checkpoint: Mapping, state: Optional[Mapping] = None) -> bool:
    state = checkpoint_state_dict(checkpoint) if state is None else state
    state_uses_lora = any(".A.weight" in key or ".B.weight" in key or ".base.weight" in key for key in state)
    if "use_lora" in checkpoint and bool(checkpoint["use_lora"]) != state_uses_lora:
        raise RuntimeError(
            f"Checkpoint LoRA metadata conflict: use_lora={checkpoint['use_lora']!r}, "
            f"but state_uses_lora={state_uses_lora}"
        )
    return state_uses_lora


def infer_lora_target_hidden_indices(state: Mapping) -> Tuple[int, ...]:
    """Infer logical hidden-layer indices from sequential module positions in a LoRA state."""
    linear_pattern = re.compile(r"^low\.mlp\.net\.(\d+)\.(?:base\.)?weight$")
    lora_pattern = re.compile(r"^low\.mlp\.net\.(\d+)\.A\.weight$")
    linear_modules = sorted(
        {int(match.group(1)) for key in state for match in [linear_pattern.match(key)] if match}
    )
    lora_modules = sorted(
        {int(match.group(1)) for key in state for match in [lora_pattern.match(key)] if match}
    )
    if not lora_modules:
        return ()
    logical_index = {module_index: index for index, module_index in enumerate(linear_modules[:-1])}
    unknown = [module_index for module_index in lora_modules if module_index not in logical_index]
    if unknown:
        raise RuntimeError(f"Cannot map checkpoint LoRA module positions to hidden layers: {unknown}")
    return tuple(logical_index[module_index] for module_index in lora_modules)


def _restore_lora_structure(cfg: Config, checkpoint: Mapping, state: Mapping) -> None:
    detected_targets = infer_lora_target_hidden_indices(state)
    metadata_targets = checkpoint.get("lora_target_hidden_indices")
    if metadata_targets is not None:
        metadata_targets = tuple(int(index) for index in metadata_targets)
        if metadata_targets != detected_targets:
            raise RuntimeError(
                "Checkpoint LoRA target metadata conflicts with state dictionary: "
                f"metadata={metadata_targets}, detected={detected_targets}"
            )
    cfg.lora_target_hidden_indices = detected_targets

    ranks = {
        int(tensor.shape[0])
        for key, tensor in state.items()
        if key.endswith(".A.weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 2
    }
    if len(ranks) != 1:
        raise RuntimeError(f"Checkpoint LoRA layers do not share one rank: {sorted(ranks)}")
    detected_rank = next(iter(ranks))
    if "lora_rank" in checkpoint and int(checkpoint["lora_rank"]) != detected_rank:
        raise RuntimeError(
            f"Checkpoint lora_rank={checkpoint['lora_rank']} conflicts with state rank={detected_rank}"
        )
    cfg.lora_rank = detected_rank


def _state_modulation_kind(state: Mapping) -> bool:
    legacy = any(key.startswith("low.mod.") or (key.startswith("low.slots.") and ".mod." in key) for key in state)
    conditional_parts = {
        "hm_mod": any(key.startswith("low.hm_mod.") for key in state),
        "exc_gate": any(key.startswith("low.exc_gate.") for key in state),
        "ch_gate": any(key.startswith("low.ch_gate.") for key in state),
    }
    if any(conditional_parts.values()):
        raise RuntimeError(
            "This checkpoint uses the deprecated conditional modulation architecture "
            "and cannot be loaded by the restored single-layer model."
        )
    return legacy


def _restore_embedding_shape(cfg: Config, checkpoint: Mapping, state: Mapping, key: str, num_attr: str, dim_attr: str):
    tensor = state.get(key)
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise RuntimeError(f"Cannot restore embedding shape: missing or invalid {key}")
    actual = (int(tensor.shape[0]), int(tensor.shape[1]))
    metadata = (checkpoint.get(num_attr), checkpoint.get(dim_attr))
    if all(value is not None for value in metadata) and tuple(map(int, metadata)) != actual:
        warnings.warn(
            f"Checkpoint metadata {num_attr}/{dim_attr}={metadata} conflicts with {key} shape={actual}; using state shape",
            RuntimeWarning,
        )
    setattr(cfg, num_attr, actual[0])
    setattr(cfg, dim_attr, actual[1])


def restore_model_config_from_checkpoint(
    checkpoint: Mapping, *, use_lora: Optional[bool] = None
) -> Config:
    state = checkpoint_state_dict(checkpoint)
    cfg = Config()
    slot_state = any(key.startswith("low.slots.") for key in state)
    cfg.independent_slots = bool(checkpoint.get("independent_slots", slot_state))
    if cfg.independent_slots != slot_state:
        raise RuntimeError("independent_slots metadata conflicts with checkpoint weights")
    for field in STRUCTURE_FIELDS:
        if field in checkpoint:
            setattr(cfg, field, checkpoint[field])
    if "slot_support" in checkpoint:
        cfg._slot_support_metadata = dict(checkpoint.get("slot_support") or {})

    legacy = _state_modulation_kind(state)
    metadata_mode = checkpoint.get("modulation_mode")
    metadata_use_modulation = checkpoint.get("use_modulation")
    if metadata_mode is not None and str(metadata_mode) != "legacy":
        raise RuntimeError(
            "This checkpoint uses the deprecated conditional modulation architecture "
            "and cannot be loaded by the restored single-layer model."
        )
    if metadata_use_modulation is False and legacy:
        raise RuntimeError("use_modulation=False conflicts with modulation parameters present in the state dictionary")
    if legacy:
        cfg.modulation_mode, cfg.use_modulation = "legacy", True
    elif metadata_use_modulation is False:
        cfg.modulation_mode = "legacy"
        cfg.use_modulation = False
    else:
        raise RuntimeError("Cannot infer modulation structure: no legacy/conditional state keys and use_modulation is not False")

    if "K_max" not in checkpoint:
        gain = state.get("online_gain")
        if not isinstance(gain, torch.Tensor) or gain.ndim != 3:
            raise RuntimeError("Cannot restore K_max from metadata or online_gain buffer")
        cfg.K_max = int(gain.shape[1])
    _restore_embedding_shape(cfg, checkpoint, state, "emb_exc.weight", "embed_excitation_num", "embed_excitation_dim")
    _restore_embedding_shape(cfg, checkpoint, state, "emb_ch.weight", "embed_channel_num", "embed_channel_dim")

    detected_lora = checkpoint_uses_lora(checkpoint, state)
    if detected_lora:
        _restore_lora_structure(cfg, checkpoint, state)
    if use_lora is None:
        cfg.use_lora = detected_lora
    else:
        cfg.use_lora = bool(use_lora)
    return cfg



_SLOT_PARAMETER_KEY = re.compile(r"^(low|lin|adaptation)\.slots\.(\d+)\.")
_SLOT_PARAMETER_GROUPS = frozenset({"low", "lin", "adaptation"})
SLOT_CHECKPOINT_FORMAT = "independent_slot_v1"


def _load_checkpoint_file(path: Union[str, Path]):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_slot_checkpoint_bundle(
    checkpoint: Mapping, component_dir: Union[str, Path]
) -> List[Path]:
    """Save one checkpoint per independent slot, retaining shared embeddings in each file."""
    if not bool(checkpoint.get("independent_slots", False)):
        raise RuntimeError("Per-slot checkpoint saving requires independent_slots=True")
    state = checkpoint_state_dict(checkpoint)
    slot_count = int(checkpoint.get("K_max", 0))
    if slot_count != 3:
        raise RuntimeError(
            "The FDR checkpoint layout requires exactly three slots, got K_max={}".format(
                slot_count
            )
        )

    component_dir = Path(component_dir)
    component_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for slot_index in range(slot_count):
        slot_state = {}
        found_groups = set()
        for key, value in state.items():
            match = _SLOT_PARAMETER_KEY.match(str(key))
            if match is None:
                slot_state[key] = value
                continue
            if int(match.group(2)) == slot_index:
                slot_state[key] = value
                found_groups.add(match.group(1))
        if found_groups != _SLOT_PARAMETER_GROUPS:
            raise RuntimeError(
                "Cannot split checkpoint slot {}: expected slot parameter groups {}, got {}".format(
                    slot_index + 1, sorted(_SLOT_PARAMETER_GROUPS), sorted(found_groups)
                )
            )
        slot_payload = dict(checkpoint)
        slot_payload["model_state_dict"] = slot_state
        slot_payload["slot_number"] = slot_index + 1
        slot_payload["slot_checkpoint_format"] = SLOT_CHECKPOINT_FORMAT
        path = component_dir / "model_slot{}.pth".format(slot_index + 1)
        torch.save(slot_payload, path)
        paths.append(path)
    return paths


def load_slot_checkpoint_bundle(paths) -> dict:
    """Merge shared parameters and the matching slot parameters from a complete slot bundle."""
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("At least one slot checkpoint path is required")

    loaded = [_load_checkpoint_file(path) for path in paths]
    first = loaded[0]
    if not isinstance(first, Mapping):
        raise TypeError("Slot checkpoint must contain a mapping")
    slot_count = int(first.get("K_max", 0))
    if slot_count != 3 or len(loaded) != slot_count:
        raise RuntimeError(
            "The FDR slot checkpoint bundle requires three files matching K_max=3: "
            "files={}, K_max={}".format(len(loaded), slot_count)
        )

    metadata_fields = (
        "model_type", "target_component", "target_names", "K_max",
        "independent_slots", "use_lora", "use_modulation", "modulation_mode",
        "embed_excitation_num", "embed_excitation_dim",
        "embed_channel_num", "embed_channel_dim",
        "low_hidden", "adapt_hidden", "dropout_prob",
        "pole_target", "residue_target", "fidelity_mode", "prediction_output",
        "excitation_id", "channel_id",
    )
    shared_state = None
    merged_state = {}
    seen_slots = set()
    for path, checkpoint in zip(paths, loaded):
        if not isinstance(checkpoint, Mapping):
            raise TypeError("Slot checkpoint {} must contain a mapping".format(path))
        if checkpoint.get("slot_checkpoint_format") != SLOT_CHECKPOINT_FORMAT:
            raise RuntimeError("Unsupported slot checkpoint format: {}".format(path))
        slot_number = int(checkpoint.get("slot_number", 0))
        if slot_number < 1 or slot_number > slot_count or slot_number in seen_slots:
            raise RuntimeError(
                "Invalid or duplicate slot_number={} in {}".format(slot_number, path)
            )
        seen_slots.add(slot_number)
        for field in metadata_fields:
            if checkpoint.get(field) != first.get(field):
                raise RuntimeError(
                    "Slot checkpoint metadata mismatch for {} in {}".format(field, path)
                )

        state = checkpoint_state_dict(checkpoint)
        current_shared = {}
        current_slot = {}
        found_groups = set()
        for key, value in state.items():
            match = _SLOT_PARAMETER_KEY.match(str(key))
            if match is None:
                current_shared[key] = value
                continue
            if int(match.group(2)) != slot_number - 1:
                raise RuntimeError(
                    "Slot checkpoint {} contains weights for another slot: {}".format(
                        path, key
                    )
                )
            current_slot[key] = value
            found_groups.add(match.group(1))
        if found_groups != _SLOT_PARAMETER_GROUPS:
            raise RuntimeError(
                "Slot checkpoint {} has incomplete slot groups: {}".format(
                    path, sorted(found_groups)
                )
            )

        if shared_state is None:
            shared_state = current_shared
        else:
            if set(current_shared) != set(shared_state):
                raise RuntimeError("Shared model parameter keys differ between slot checkpoints")
            for key, value in current_shared.items():
                reference = shared_state[key]
                if torch.is_tensor(reference) and torch.is_tensor(value):
                    equal = torch.equal(reference, value)
                else:
                    equal = reference == value
                if not equal:
                    raise RuntimeError(
                        "Shared model parameter {!r} differs between slot checkpoints".format(key)
                    )
        merged_state.update(current_slot)

    expected_slots = set(range(1, slot_count + 1))
    if seen_slots != expected_slots:
        raise RuntimeError(
            "Slot checkpoint bundle is incomplete: expected={}, got={}".format(
                sorted(expected_slots), sorted(seen_slots)
            )
        )
    merged_state.update(shared_state or {})
    merged = dict(first)
    merged.pop("slot_number", None)
    merged.pop("slot_checkpoint_format", None)
    merged["model_state_dict"] = merged_state
    return merged


def build_model_from_checkpoint(
    checkpoint: Mapping,
    *,
    device=None,
    checkpoint_path: Union[str, Path] = "<memory>",
) -> Union[MFDNN, TargetMFDNN, TargetMultifidelityMFDNN]:
    state = checkpoint_state_dict(checkpoint)
    cfg = restore_model_config_from_checkpoint(checkpoint)
    model_type = str(checkpoint.get("model_type", getattr(cfg, "model_type", "MFDNN")))
    if model_type in {"TargetMFDNN", "TargetMultifidelityMFDNN"}:
        target_names = checkpoint.get("target_names", getattr(cfg, "model_target_names", None))
        if not target_names:
            raise RuntimeError(f"Target checkpoint {checkpoint_path} has no target_names metadata")
        cfg.model_target_names = [str(name) for name in target_names]
        cfg.target_component = str(checkpoint.get("target_component", getattr(cfg, "target_component", "")))
        model = (
            TargetMultifidelityMFDNN(cfg)
            if model_type == "TargetMultifidelityMFDNN"
            else TargetMFDNN(cfg)
        )
    elif model_type in {"MFDNN", "MFDNN_fixed_single_fidelity"}:
        model = MFDNN(cfg)
    else:
        raise RuntimeError(f"Unsupported model_type={model_type!r} in checkpoint {checkpoint_path}")
    if device is not None:
        model = model.to(device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to load checkpoint {checkpoint_path} with modulation_mode={cfg.modulation_mode!r}; "
            f"strict loading reported missing/unexpected or shape-mismatched keys: {exc}. "
            "Possible deprecated conditional or LoRA metadata conflict."
        ) from exc
    model.eval()
    return model
