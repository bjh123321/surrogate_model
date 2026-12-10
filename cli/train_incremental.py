from __future__ import annotations

import argparse
import copy
import configparser
import csv
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from surrogate_model.config import Config
from surrogate_model.data.OE_BATCH_PROCESS import batch_process_split, parse_HM_from_filename
from surrogate_model.data.io import parse_rows_to_struct, read_real_dataset
from surrogate_model.data.normalizer import canonical_pole_target, canonical_residue_target
from surrogate_model.models.checkpoint_utils import (
    load_slot_checkpoint_bundle,
    restore_model_config_from_checkpoint,
)
from surrogate_model.cli.train import (
    _apply_component_training_cli,
    _resolve_component_selection,
    _resolve_id_selection,
    _terminate_completed_windows_workers,
    _train_component_worker,
)
from surrogate_model.train.dataloaders import split_single_fidelity_rows
from surrogate_model.utils.argparse_compat import BooleanOptionalAction
from surrogate_model.utils.exe_runtime import run_executable, split_user_input_arg
from surrogate_model.data.sim_dataset import generation_user_input, prepare_sim_dataset
from surrogate_model.utils.model_artifacts import (
    atomic_write_json,
    build_dataset_manifest,
    build_dataset_snapshot,
    group_key_from_parsed,
    group_rows,
    load_json,
    merge_dataset_rows,
    resolve_parent_dataset,
    validate_new_version_directory,
)
from surrogate_model.utils.channel_schema import (
    LEGACY_CHANNEL_NAMES,
    channel_detail_path_from_ini,
    channel_names_present,
    load_channel_schema,
    load_saved_channel_schema,
    print_remap_reports,
    remap_dataset_rows,
    save_channel_schema,
    source_channel_names_for_dataset,
)
from surrogate_model.utils.excitation_channel_models import (
    CHANNEL_NAMES,
    EXCITATION_NAMES,
    FDR_COMPONENT_TARGETS,
    channel_name,
    configure_channel_names,
    copy_parent_model_directories_remapped,
    excitation_name,
    load_model_inventory,
    model_entry,
    write_model_inventory,
)


def get_exe_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


def _path_from_ini(cp: configparser.ConfigParser, paths_ini_path: Path, section: str) -> Path:
    key = f"path_{section}".lower()
    try:
        return Path(cp[section][key]).expanduser()
    except KeyError:
        raise KeyError(f"{paths_ini_path} is missing [{section}] / {key}") from None


def _parse_int_list(raw: str) -> List[int]:
    values = [int(part.strip()) for part in str(raw).replace(";", ",").split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected comma-separated integers")
    return values


def _run_incremental_component_tasks(
    tasks: List[dict], parallel_workers: int, *, worker=None
):
    """Yield component-worker results; each task writes one staged component."""
    worker = _train_component_worker if worker is None else worker
    worker_count = int(parallel_workers)
    if worker_count <= 0:
        raise ValueError("parallel_workers must be positive")
    if worker_count == 1:
        for task in tasks:
            yield worker(task)
        return
    if not tasks:
        return

    context = mp.get_context("spawn")
    future_tasks = {}
    retry_tasks = []
    with ProcessPoolExecutor(
        max_workers=min(worker_count, len(tasks)),
        mp_context=context,
    ) as executor:
        for task in tasks:
            future_tasks[executor.submit(worker, task)] = task
        for future in as_completed(future_tasks):
            task = future_tasks[future]
            try:
                yield future.result()
            except BrokenProcessPool:
                retry_tasks.append(task)
            except Exception as exc:
                yield {
                    "ok": False,
                    "excitation_id": task["excitation_id"],
                    "channel_id": task["channel_id"],
                    "component": task["component"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
        terminated_workers = _terminate_completed_windows_workers(executor)
        if terminated_workers:
            print(
                "[PARALLEL] all task results received; stopped {} idle "
                "Windows worker process(es).".format(terminated_workers),
                flush=True,
            )
    if retry_tasks:
        print(
            "[PARALLEL-RECOVERY] process pool stopped unexpectedly; retrying "
            "{} component task(s) sequentially.".format(len(retry_tasks)),
            flush=True,
        )
        for task in retry_tasks:
            yield worker(task)


def _replace_selected_component_directories(
    staging_dir: Path, final_dir: Path, components
) -> None:
    """Replace only selected component directories, rolling back commit failures."""
    staging_dir = Path(staging_dir)
    final_dir = Path(final_dir)
    selected = tuple(str(component) for component in components)
    missing = [component for component in selected if not (staging_dir / component).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Staged component directories are missing: {missing} in {staging_dir}"
        )

    final_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = final_dir.parent / f".{final_dir.name}.component_backup"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for component in selected:
            staged = staging_dir / component
            target = final_dir / component
            backup = backup_dir / component
            had_previous = target.exists()
            if had_previous:
                os.replace(target, backup)
            records.append((target, backup, had_previous))
            os.replace(staged, target)
    except Exception:
        for target, backup, had_previous in reversed(records):
            if target.exists():
                shutil.rmtree(target)
            if had_previous and backup.exists():
                os.replace(backup, target)
        raise
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir)


def _restore_parent_configuration(
    base_version_dir: Path, parent_inventory: Optional[dict] = None
) -> Tuple[Config, Optional[dict]]:
    cfg = Config()
    training_path = base_version_dir / "training_config.json"
    checkpoint_path = base_version_dir / f"{base_version_dir.name}.pth"
    checkpoint_paths = None
    if parent_inventory is not None and parent_inventory.get("models"):
        representative = parent_inventory["models"][0]
        frequency = representative.get("components", {}).get("frequency")
        if not frequency:
            raise RuntimeError("Parent model inventory has no FDR frequency component")
        training_path = base_version_dir / frequency["training_config"]
        slot_values = frequency.get("slot_checkpoints")
        if slot_values:
            checkpoint_paths = [base_version_dir / value for value in slot_values]
            checkpoint_path = checkpoint_paths[0]
        else:
            checkpoint_path = base_version_dir / frequency["checkpoint"]
    if training_path.is_file():
        parent_training = load_json(training_path)
        model = parent_training.get("model", {})
        training = parent_training.get("training", {})
        targets = parent_training.get("targets", {})
        for name in (
            "K_max", "low_hidden", "adapt_hidden", "dropout_prob", "embed_excitation_num",
            "embed_excitation_dim", "embed_channel_num", "embed_channel_dim",
            "use_modulation", "mod_gamma",
        ):
            if name in model:
                setattr(cfg, name, model[name])
        cfg.pole_target = canonical_pole_target(targets.get("pole_target", cfg.pole_target))
        cfg.residue_target = canonical_residue_target(targets.get("residue_target", cfg.residue_target))
        mapping = {
            "learning_rate": "lr_low_adam",
            "learning_rate_high": "lr_high_adam",
            "weight_decay": "weight_decay",
            "batch_size": "batch_real",
            "batch_sim": "batch_sim",
            "epochs": "epochs_stage1",
            "epochs_stage2": "epochs_stage2",
            "num_workers": "num_workers",
            "prefetch": "prefetch",
            "early_stop_patience": "early_stop_patience_s1",
            "early_stop_patience_stage2": "early_stop_patience_s2",
            "early_stop_min_delta": "early_stop_min_delta",
        }
        for source, destination in mapping.items():
            if source in training:
                setattr(cfg, destination, training[source])
        validation = training.get("validation_split", {})
        if "strategy" in validation:
            cfg.val_split_strategy = validation["strategy"]
        if "ratio" in validation:
            cfg.val_ratio = validation["ratio"]
        if "seed" in validation:
            cfg.val_seed = validation["seed"]
        if parent_inventory is not None and parent_inventory.get("models"):
            representative = parent_inventory["models"][0]
            for component, component_entry in representative.get("components", {}).items():
                component_training_path = base_version_dir / component_entry.get(
                    "training_config", ""
                )
                if not component_training_path.is_file():
                    continue
                component_training = load_json(component_training_path).get("training", {})
                multifidelity = dict(component_training.get("multifidelity", {}) or {})
                if "real_loss_weight_stage2" in multifidelity:
                    cfg.fdr_component_real_loss_weight[component] = float(
                        multifidelity["real_loss_weight_stage2"]
                    )
                if "sim_loss_weight_stage2" in multifidelity:
                    cfg.fdr_component_sim_loss_weight[component] = float(
                        multifidelity["sim_loss_weight_stage2"]
                    )
        return cfg, parent_training

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Parent checkpoint does not exist: {checkpoint_path}")
    if checkpoint_paths:
        checkpoint = load_slot_checkpoint_bundle(checkpoint_paths)
    else:
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        cfg = restore_model_config_from_checkpoint(checkpoint, use_lora=False)
    cfg.use_lora = False
    return cfg, None


def _parent_component_train_losses(
    base_version_dir: Path, parent_entry: dict
) -> Dict[str, float]:
    losses = {}
    components = parent_entry.get("components", {})
    for component in FDR_COMPONENT_TARGETS:
        component_entry = components.get(component)
        if not component_entry:
            raise RuntimeError(f"Parent inventory is missing FDR component {component!r}")
        training = load_json(base_version_dir / component_entry["training_config"])
        value = training.get("selection", {}).get("final_train_loss")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise RuntimeError(
                f"Parent FDR component {component!r} has no numeric selection.final_train_loss"
            ) from None
        if not math.isfinite(value) or value < 0:
            raise RuntimeError(
                f"Parent FDR component {component!r} final_train_loss must be finite and "
                f"non-negative, got {value!r}"
            )
        losses[component] = value
    return losses


def _apply_cli_overrides(cfg: Config, args) -> None:
    mapping = {
        "epochs": "epochs_stage1",
        "batch_real": "batch_real",
        "lr": "lr_low_adam",
        "weight_decay": "weight_decay",
        "early_stop_patience": "early_stop_patience_s1",
        "early_stop_min_delta": "early_stop_min_delta",
        "checkpoint_selection": "checkpoint_selection",
        "low_hidden": "low_hidden",
        "dropout_prob": "dropout_prob",
        "use_modulation": "use_modulation",
        "mod_gamma": "mod_gamma",
        "num_workers": "num_workers",
        "prefetch": "prefetch",
    }
    for source, destination in mapping.items():
        value = getattr(args, source, None)
        if value is not None:
            setattr(cfg, destination, value)
    if args.epochs is not None:
        cfg.epochs_stage2 = int(args.epochs)
    if getattr(args, "epochs_s2", None) is not None:
        cfg.epochs_stage2 = int(args.epochs_s2)
    if getattr(args, "lr_high", None) is not None:
        cfg.lr_high_adam = float(args.lr_high)
    if getattr(args, "batch_sim", None) is not None:
        cfg.batch_sim = int(args.batch_sim)
    if args.pole_target is not None:
        cfg.pole_target = canonical_pole_target(args.pole_target)
    if args.residue_target is not None:
        cfg.residue_target = canonical_residue_target(args.residue_target)
    _apply_component_training_cli(cfg, args)
    cfg.use_lora = False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--epochs_s2", type=int, default=None)
    parser.add_argument("--lr_high", type=float, default=None)
    parser.add_argument("--batch_sim", type=int, default=None)
    parser.add_argument("--batch_real", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--early_stop_patience", type=int, default=None)
    parser.add_argument("--early_stop_min_delta", type=float, default=None)
    parser.add_argument("--epochs_after_parent_loss", type=int, default=50)
    parser.add_argument("--checkpoint_selection", choices=["validation", "training"], default=None)
    parser.add_argument("--component_checkpoint_selection", action="append", default=None)
    parser.add_argument("--real_loss_weight", type=float, default=None)
    parser.add_argument("--sim_loss_weight", type=float, default=None)
    parser.add_argument("--component_real_loss_weight", action="append", default=None)
    parser.add_argument("--component_sim_loss_weight", action="append", default=None)
    parser.add_argument("--low_hidden", type=_parse_int_list, default=None)
    parser.add_argument("--dropout_prob", type=float, default=None)
    parser.add_argument("--use_modulation", action=BooleanOptionalAction, default=None)
    parser.add_argument("--mod_gamma", type=float, default=None)
    parser.add_argument("--pole_target", choices=["alpha_omega", "freq_damping", "pole", "modal"], default=None)
    parser.add_argument("--residue_target", choices=["polar", "cartesian", "fixed"], default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--prefetch", type=int, default=None)
    parser.add_argument(
        "--parallel_workers",
        type=int,
        default=1,
        help="Number of independent correction component networks to retrain concurrently.",
    )
    parser.add_argument("--history_dataset", type=str, default=None)
    parser.add_argument(
        "--excitation",
        "--excitations",
        action="append",
        default=None,
        help=(
            "Retrain only correction-data networks for selected excitation names or IDs; "
            "repeat or separate with commas."
        ),
    )
    parser.add_argument(
        "--channel",
        "--channels",
        action="append",
        default=None,
        help=(
            "Retrain only correction-data networks for selected channel names or IDs; "
            "repeat or separate with commas."
        ),
    )
    parser.add_argument(
        "--component",
        "--components",
        action="append",
        default=None,
        help=(
            "Retrain only selected FDR components in place in the new version. "
            "Available: frequency, damping, residue_magnitude, residue_phase."
        ),
    )
    return parser


def _resolve_sim_dataset_path(paths_ini_path: Path) -> Path:
    return prepare_sim_dataset(generation_user_input(paths_ini_path))


def _resolve_error_directory(base_dir: Path) -> Path:
    error_input_path = Path(base_dir).parent / "test" / "user_input_error.dat"
    if not error_input_path.is_file():
        raise FileNotFoundError(
            "ERROR_user.py input file does not exist: {}".format(error_input_path)
        )
    with error_input_path.open("r", encoding="utf-8") as handle:
        error_lines = [line.strip() for line in handle]
    if len(error_lines) < 2 or not all(error_lines[:2]):
        raise ValueError(
            "test/user_input_error.dat must contain paths.ini and the prediction output folder name"
        )
    error_paths_ini = Path(error_lines[0]).expanduser()
    if not error_paths_ini.is_absolute():
        error_paths_ini = (error_input_path.parent / error_paths_ini).resolve()
    error_cp = configparser.ConfigParser()
    if not error_cp.read(error_paths_ini, encoding="utf-8"):
        raise FileNotFoundError(
            "ERROR_user.py path configuration INI does not exist: {}".format(
                error_paths_ini
            )
        )
    prediction_folder = error_lines[1]
    prediction_root = _path_from_ini(error_cp, error_paths_ini, "PR_XGD")
    return prediction_root / prediction_folder / "ERROR_PR_XGD"


def _resolve_target_mach(base_dir: Path) -> float:
    """Read the current prediction Mach from test/user_input_error.dat line 2."""
    error_input_path = Path(base_dir).parent / "test" / "user_input_error.dat"
    if not error_input_path.is_file():
        raise FileNotFoundError(
            "ERROR_user.py input file does not exist: {}".format(error_input_path)
        )
    with error_input_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    if len(lines) < 2 or not lines[1]:
        raise ValueError(
            "test/user_input_error.dat must contain a prediction output folder name on line 2"
        )
    prediction_folder = lines[1]
    match = re.search(r"(?:^|_)slot_(\d+)_predict$", prediction_folder, flags=re.IGNORECASE)
    if match is None:
        match = re.search(r"(?:^|_)(\d{3})(?:_predict)?$", prediction_folder, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(
            "Cannot determine target Mach from prediction folder name: {}".format(
                prediction_folder
            )
        )
    return int(match.group(1)) / 100.0


def _read_error_selection(
    error_dir: Path, schema, target_mach: float
) -> Tuple[Dict[Tuple[int, int], Dict[str, set]], int]:
    thresholds = {"VF": 10.0, "VG": 50.0, "VA": 50.0}
    component_map = {
        "VF": ("frequency",),
        "VG": ("damping",),
        "VA": ("residue_magnitude", "residue_phase"),
    }
    excitation_ids = {
        name: int(identifier) for identifier, name in EXCITATION_NAMES.items()
    }
    selection: Dict[Tuple[int, int], Dict[str, set]] = {}
    files_by_type = {
        scan_type: sorted(
            Path(error_dir).glob("ERROR_{}_*.dat".format(scan_type))
        )
        for scan_type in ("VF", "VG", "VA")
    }
    missing_types = [
        scan_type for scan_type, paths in files_by_type.items() if not paths
    ]
    if missing_types:
        raise FileNotFoundError(
            "Missing ERROR file(s) for {} in {}".format(
                ", ".join(missing_types), error_dir
            )
        )
    files = [
        error_path
        for scan_type in ("VF", "VG", "VA")
        for error_path in files_by_type[scan_type]
    ]
    matched_rows = 0
    for error_path in files:
        parts = error_path.stem.split("_")
        if len(parts) < 5 or parts[0].upper() != "ERROR":
            continue
        excitation_name_value = "_".join(parts[-2:]).upper()
        excitation_id = excitation_ids.get(excitation_name_value)
        if excitation_id is None:
            continue
        scan_type = parts[1].upper()
        with error_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "M" not in reader.fieldnames:
                raise ValueError(
                    "ERROR file must contain an M column for strict target-Mach filtering: {}".format(
                        error_path
                    )
                )
            for row in reader:
                try:
                    row_mach = float(row.get("M", ""))
                except (TypeError, ValueError):
                    continue
                if not math.isclose(
                    row_mach, float(target_mach), rel_tol=0.0, abs_tol=1e-9
                ):
                    continue
                matched_rows += 1
                channel_value = str(row.get("ch", "")).strip()
                channel_id = schema.id_by_name.get(channel_value)
                if channel_id is None:
                    try:
                        channel_id = int(float(channel_value))
                    except (TypeError, ValueError):
                        continue
                if not 0 <= int(channel_id) < len(schema.channel_names):
                    continue
                for slot_index in range(3):
                    try:
                        error_value = float(row.get("err{}".format(slot_index + 1), ""))
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(error_value) or error_value <= thresholds[scan_type]:
                        continue
                    key = (int(excitation_id), int(channel_id))
                    component_selection = selection.setdefault(key, {})
                    for component in component_map[scan_type]:
                        component_selection.setdefault(component, set()).add(slot_index)
    if matched_rows == 0:
        raise ValueError(
            "No ERROR rows match the current target Mach {:.8g} in {}".format(
                target_mach, error_dir
            )
        )
    print(
        "[ERROR-MACH] target={:.8g} matched_rows={}".format(
            target_mach, matched_rows
        ),
        flush=True,
    )
    return selection, len(files)


def _filter_error_selection_by_real_slots(selection, correction_parsed):
    available_slots: Dict[Tuple[int, int], set] = {}
    for row in correction_parsed:
        key = (int(row.exc_id), int(row.ch_id))
        valid = available_slots.setdefault(key, set())
        for slot_index, mask_value in enumerate(row.mask):
            if float(mask_value) > 0.5:
                valid.add(int(slot_index))
    filtered: Dict[Tuple[int, int], Dict[str, set]] = {}
    for key, components in selection.items():
        valid_slots = available_slots.get(key, set())
        for component, slots in components.items():
            selected = set(slots) & valid_slots
            if selected:
                filtered.setdefault(key, {})[component] = selected
    return filtered


def _format_fixnn_text(selection: Dict[Tuple[int, int], Dict[str, set]]) -> str:
    """Render only real-data over-limit slots, grouped by excitation and channel."""
    parameter_slots: Dict[Tuple[int, int], Dict[str, set]] = {}
    for key, components in selection.items():
        labels: Dict[str, set] = {}
        if components.get("frequency"):
            labels["F"] = set(components["frequency"])
        if components.get("damping"):
            labels["G"] = set(components["damping"])
        residue_slots = set(components.get("residue_magnitude", set()))
        residue_slots.update(components.get("residue_phase", set()))
        if residue_slots:
            labels["A"] = residue_slots
        if labels:
            parameter_slots[(int(key[0]), int(key[1]))] = labels

    if not parameter_slots:
        return "无超限槽位。\n"

    lines = []
    excitation_ids = sorted({key[0] for key in parameter_slots})
    for excitation_id in excitation_ids:
        lines.append(excitation_name(excitation_id))
        channel_keys = sorted(
            key for key in parameter_slots if key[0] == excitation_id
        )
        for _, channel_id in channel_keys:
            lines.append("  {}:".format(channel_name(channel_id)))
            labels = parameter_slots[(excitation_id, channel_id)]
            for label in ("F", "G", "A"):
                slots = labels.get(label)
                if slots:
                    slot_text = ", ".join(
                        "Slot{}".format(slot + 1) for slot in sorted(slots)
                    )
                    lines.append("    {}: {}".format(label, slot_text))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    base_dir = get_exe_dir()
    user_input_path, runtime_args = split_user_input_arg(argv, base_dir)
    args = _parser().parse_args(runtime_args)
    if int(args.parallel_workers) <= 0:
        raise ValueError("--parallel_workers must be positive")
    with user_input_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    if len(lines) < 4 or not all(lines[:4]):
        raise ValueError(
            "user_input.dat needs 4 lines: paths.ini, base model version, "
            "new model version, selected_CG list path"
        )

    paths_ini_path = Path(lines[0]).expanduser()
    if not paths_ini_path.is_absolute():
        paths_ini_path = (user_input_path.parent / paths_ini_path).resolve()
    cp = configparser.ConfigParser()
    if not cp.read(paths_ini_path, encoding="utf-8"):
        raise FileNotFoundError(
            "Path configuration INI does not exist: {}".format(paths_ini_path)
        )
    data_dir = _path_from_ini(cp, paths_ini_path, "CG")
    model_dir = _path_from_ini(cp, paths_ini_path, "MX_XGD")
    base_model_version, new_model_version = lines[1], lines[2]
    base_version_dir = model_dir / base_model_version
    new_version_dir = model_dir / new_model_version
    if not base_version_dir.is_dir():
        raise FileNotFoundError(f"Parent model version does not exist: {base_version_dir}")
    validate_new_version_directory(base_version_dir, new_version_dir)
    parent_inventory = load_model_inventory(base_version_dir)
    if args.device is None:
        args.device = "auto"
    args.kfold = 0
    args.debug_overfit_n = 0
    args.debug_overfit_offset = 0

    parent_schema_path = base_version_dir / "channel_schema.json"
    parent_channel_names = (
        load_saved_channel_schema(parent_schema_path).channel_names
        if parent_schema_path.is_file()
        else tuple(LEGACY_CHANNEL_NAMES)
    )
    sim_dataset_path = _resolve_sim_dataset_path(paths_ini_path)
    print("[SIM-DATA] path={}".format(sim_dataset_path), flush=True)
    raw_sim_rows = read_real_dataset(sim_dataset_path, allow_duplicate_keys=True)
    sim_source_names = source_channel_names_for_dataset(sim_dataset_path)
    channel_detail_path = channel_detail_path_from_ini(paths_ini_path)
    schema = load_channel_schema(
        channel_detail_path,
        channel_names_present(raw_sim_rows, sim_source_names),
    )
    configure_channel_names(schema.channel_names)
    target_mach = _resolve_target_mach(base_dir)
    print("[TARGET-MACH] current correction Mach={:.8g}".format(target_mach), flush=True)
    error_dir = _resolve_error_directory(base_dir)
    if not error_dir.is_dir():
        raise FileNotFoundError(
            "ERROR_user.py output directory does not exist: {}".format(error_dir)
        )
    error_selection, error_file_count = _read_error_selection(
        error_dir, schema, target_mach
    )
    if error_file_count == 0:
        raise FileNotFoundError(
            "No ERROR_VF/ERROR_VG/ERROR_VA files were found in {}".format(error_dir)
        )
    sim_rows, sim_report = remap_dataset_rows(
        raw_sim_rows,
        schema,
        sim_source_names,
        include_sim_only_exceptions=True,
        source_label=str(sim_dataset_path),
    )
    print_remap_reports([sim_report])
    if not sim_rows:
        raise RuntimeError(
            "No simulation rows remain after applying the current channel detail workbook"
        )
    sim_parsed, sim_stats = parse_rows_to_struct(sim_rows)

    cfg, _representative_parent_training = _restore_parent_configuration(
        base_version_dir, parent_inventory
    )
    _apply_cli_overrides(cfg, args)
    if cfg.pole_target != "freq_damping" or cfg.residue_target != "polar":
        raise ValueError(
            "FDR split training requires pole_target='freq_damping' and residue_target='polar'"
        )

    def resolve_user_path(raw: str, relative_to: Optional[Path] = None) -> Path:
        candidate = Path(raw).expanduser()
        root = Path(relative_to) if relative_to is not None else base_dir
        return candidate if candidate.is_absolute() else (root / candidate).resolve()

    selected_cg_path = resolve_user_path(lines[3], user_input_path.parent)
    if not selected_cg_path.is_file():
        raise FileNotFoundError(
            "selected_CG list from user_input.dat line 4 does not exist: {}".format(
                selected_cg_path
            )
        )
    generated_dataset_tmp = tempfile.TemporaryDirectory(
        prefix="xgd_correction_dataset_"
    )
    generated_dataset_dir = Path(generated_dataset_tmp.name)

    # Restrict OE extraction itself to the current target Mach. The user's
    # selected_CG_path.txt remains untouched.
    target_selected_cg_path = generated_dataset_dir / "selected_CG_target_mach.txt"
    selected_cg_names = []
    with selected_cg_path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            name = line.strip()
            if not name:
                continue
            try:
                _, file_mach = parse_HM_from_filename(Path(name))
            except Exception as exc:
                raise ValueError(
                    "Cannot parse H/M from selected_CG entry at line {}: {}".format(
                        line_number, name
                    )
                ) from exc
            if math.isclose(
                float(file_mach), target_mach, rel_tol=0.0, abs_tol=1e-9
            ):
                selected_cg_names.append(name)

    if not selected_cg_names:
        raise ValueError(
            "selected_CG_path.txt contains no real-data file for target Mach {:.8g}".format(
                target_mach
            )
        )

    with target_selected_cg_path.open("w", encoding="utf-8") as handle:
        handle.write("\\n".join(selected_cg_names) + "\\n")

    print(
        "[CORRECTION-MACH] target={:.8g} selected_files={} (of selected_CG list)".format(
            target_mach, len(selected_cg_names)
        ),
        flush=True,
    )

    oe_channel_mapping = {
        item.name: (item.channel_id, item.excitation_position)
        for item in schema.channels
        if not item.sim_only_exception
    }
    correction_paths = list(
        batch_process_split(
            data_dir,
            generated_dataset_dir,
            target_selected_cg_path,
            reserved_names_dir=(base_version_dir / "dataset_snapshot"),
            modal_band_config_path=base_dir / "极点频段配置.xlsx",
            channel_mapping=oe_channel_mapping,
        )
    )
    print(
        "[CORRECTION] mode=cg_oe selected_list={} files={}".format(
            selected_cg_path, len(correction_paths)
                ),
                flush=True,
            )
    history_dataset = None
    if args.history_dataset:
        history_dataset = resolve_user_path(args.history_dataset)
    elif not (base_version_dir / "dataset_snapshot").is_dir():
        configured = str(getattr(cfg, "incremental_history_dataset_dir", "") or "").strip()
        history_dataset = resolve_user_path(configured) if configured else None
    parent_source, parent_manifest = resolve_parent_dataset(base_version_dir, history_dataset)
    if parent_source.is_dir() and not any(parent_source.iterdir()):
        raw_parent_rows = []
    else:
        raw_parent_rows = read_real_dataset(parent_source)
    parent_rows, parent_report = remap_dataset_rows(
        raw_parent_rows,
        schema,
        parent_channel_names,
        include_sim_only_exceptions=False,
        source_label=str(parent_source),
    )
    print_remap_reports([parent_report])
    correction_rows = []
    correction_group_owner: Dict[Tuple[int, int, int], Path] = {}
    for path in correction_paths:
        file_rows = read_real_dataset(path)
        unexpected_machs = sorted(
            {
                float(row[1])
                for row in file_rows
                if not math.isclose(
                    float(row[1]), target_mach, rel_tol=0.0, abs_tol=1e-9
                )
            }
        )
        if unexpected_machs:
            raise ValueError(
                "Correction dataset {} contains Mach values outside target {:.8g}: {}".format(
                    path, target_mach, unexpected_machs
                )
            )
        file_groups = group_rows(file_rows, source=str(path))
        for key in file_groups:
            previous = correction_group_owner.get(key)
            if previous is not None:
                raise ValueError(
                    f"Correction group {list(key)} is repeated across files: {previous} and {path}"
                )
            correction_group_owner[key] = path
        correction_rows.extend(file_rows)
    if generated_dataset_tmp is not None:
        generated_dataset_tmp.cleanup()
        generated_dataset_tmp = None
    group_rows(correction_rows, source="selected correction files")
    merged_rows, merge_info = merge_dataset_rows(parent_rows, correction_rows)
    parsed_rows, stats = parse_rows_to_struct(merged_rows)
    cfg.embed_channel_num = max(
        int(cfg.embed_channel_num), int(stats["channel_num"]), int(sim_stats["channel_num"])
    )
    cfg.embed_excitation_num = max(
        int(cfg.embed_excitation_num), int(stats["excitation_num"]), int(sim_stats["excitation_num"])
    )

    correction_keys = set(merge_info["correction_group_keys"])
    split_train, split_validation, _split_name = split_single_fidelity_rows(
        parsed_rows, cfg, 0, 0
    )
    split_validation_keys = {
        group_key_from_parsed(row) for row in split_validation
    }
    train_keys = {
        group_key_from_parsed(row) for row in split_train
    } | correction_keys
    validation_keys = split_validation_keys - correction_keys
    removed_from_validation = split_validation_keys & correction_keys
    all_keys = set(group_rows(merged_rows, source="merged dataset"))
    train_keys = (train_keys & all_keys) | correction_keys | (all_keys - train_keys - validation_keys)
    validation_keys &= all_keys
    if args.epochs_after_parent_loss < 0:
        raise ValueError("--epochs_after_parent_loss must be non-negative")

    build_dataset_snapshot(merged_rows, new_version_dir / "dataset_snapshot")
    replaced_records = [
        record for record in merge_info["change_records"] if "old_sha256" in record
    ]
    added_records = [
        record for record in merge_info["change_records"] if "old_sha256" not in record
    ]
    source_types = {
        key: ("corrected" if key in set(merge_info["replaced_group_keys"]) else "added")
        for key in correction_keys
    }
    manifest = build_dataset_manifest(
        rows=merged_rows,
        model_version=new_model_version,
        snapshot_dir=new_version_dir / "dataset_snapshot",
        train_group_keys=train_keys,
        validation_group_keys=validation_keys,
        correction_group_keys=correction_keys,
        parent_manifest=parent_manifest,
        parent_model_version=base_model_version,
        source_types=source_types,
        changes={
            "replaced_groups": replaced_records,
            "added_groups": added_records,
            "removed_groups": [],
        },
        split_strategy=(
            "all_data_training_parent_loss_early_stop"
            if not validation_keys
            else "inherited_parent_manifest"
        ),
    )
    manifest["split_changes"]["removed_from_validation"] = [
        list(key) for key in sorted(removed_from_validation)
    ]
    atomic_write_json(new_version_dir / "dataset_manifest.json", manifest)
    sim_snapshot_files = build_dataset_snapshot(
        sim_rows,
        new_version_dir / "sim_dataset_snapshot",
        allow_duplicate_keys=True,
        dataset_prefix="FZ",
    )
    sim_relative_files = {
        key: ["sim_dataset_snapshot/{}".format(path.name)]
        for key, path in sim_snapshot_files.items()
    }
    sim_keys = sorted({group_key_from_parsed(row) for row in sim_parsed})
    sim_manifest = build_dataset_manifest(
        rows=sim_rows,
        model_version=f"{new_model_version}_sim",
        snapshot_dir=new_version_dir / "sim_dataset_snapshot",
        train_group_keys=sim_keys,
        validation_group_keys=[],
        split_strategy="sim_all_rows",
        relative_files_by_group=sim_relative_files,
        allow_duplicate_keys=True,
    )
    atomic_write_json(new_version_dir / "sim_dataset_manifest.json", sim_manifest)
    save_channel_schema(schema, new_version_dir)

    current_channel_mapping = {
        item.name: {
            "channel_id": item.channel_id,
            "excitation_position": item.excitation_position,
        }
        for item in schema.channels
    }
    inherited_models, remapped_rebuild_combinations = (
        copy_parent_model_directories_remapped(
            base_version_dir,
            new_version_dir,
            parent_inventory,
            current_channel_mapping,
        )
    )
    result_models = {
        (int(item["excitation_id"]), int(item["channel_id"])): item
        for item in inherited_models
    }
    failures = []
    available_channel_ids = {
        int(row.ch_id) for row in list(sim_parsed) + list(parsed_rows)
    }
    for definition in schema.channels:
        if definition.channel_id in available_channel_ids:
            continue
        failure = {
            "channel_id": definition.channel_id,
            "channel_name": definition.name,
            "error_type": "NoChannelData",
            "error": (
                "The channel is configured in ChnTableHeader.xlsx but has no "
                "usable SIM or REAL rows; no model was created and prediction "
                "will output zero."
            ),
        }
        failures.append(failure)
        print(
            "[SKIP-CHANNEL] {}: {}".format(
                definition.name, failure["error"]
            ),
            flush=True,
        )
    correction_parsed, _ = parse_rows_to_struct(correction_rows)
    selection_by_combo = _filter_error_selection_by_real_slots(
        error_selection, correction_parsed
    )

    selected_excitations = _resolve_id_selection(
        args.excitation, EXCITATION_NAMES, "excitation"
    )
    selected_channels = _resolve_id_selection(
        args.channel,
        {index: name for index, name in enumerate(CHANNEL_NAMES)},
        "channel",
    )
    selected_components = _resolve_component_selection(args.component)
    if selected_excitations is not None or selected_channels is not None or selected_components is not None:
        filtered_selection = {}
        for key, component_slots in selection_by_combo.items():
            excitation_id, channel_id = key
            if selected_excitations is not None and excitation_id not in selected_excitations:
                continue
            if selected_channels is not None and channel_id not in selected_channels:
                continue
            selected = {
                component: slots
                for component, slots in component_slots.items()
                if selected_components is None or component in selected_components
            }
            if selected:
                filtered_selection[key] = selected
        selection_by_combo = filtered_selection

    print(
        "[ERROR-SELECTION] directory={} files={} combinations={} component_slot_pairs={}".format(
            error_dir,
            error_file_count,
            len(selection_by_combo),
            sum(len(slots) for components in selection_by_combo.values() for slots in components.values()),
        ),
        flush=True,
    )
    tasks: List[dict] = []
    combination_states: Dict[Tuple[int, int], dict] = {}
    affected_combinations = sorted(selection_by_combo)
    if not affected_combinations:
        print(
            "[SELECTION] no F/G/A slot exceeds its configured threshold; "
            "all parent model weights will be inherited.",
            flush=True,
        )

    for index, key in enumerate(affected_combinations, 1):
        excitation_id, channel_id = key
        combo_component_slots = selection_by_combo[key]
        parent_entry = result_models.get(key)
        label = f"{excitation_name(excitation_id)}/{channel_name(channel_id)}"
        if parent_entry is None:
            print(
                "[SKIP] {}: no parent model entry; no parent network weights to correct.".format(
                    label
                ),
                flush=True,
            )
            continue

        combo_sim_rows = [
            row for row in sim_parsed
            if int(row.exc_id) == excitation_id and int(row.ch_id) == channel_id
        ]
        combo_rows = [
            row for row in parsed_rows
            if int(row.exc_id) == excitation_id and int(row.ch_id) == channel_id
        ]
        final_combo_dir = new_version_dir / parent_entry["relative_dir"]
        staging_combo_dir = final_combo_dir.parent / (
            ".{}.incremental_staging".format(final_combo_dir.name)
        )
        if staging_combo_dir.exists():
            shutil.rmtree(staging_combo_dir)
        print(
            "========== Slot correction {}/{}: {} selected={} ==========".format(
                index,
                len(affected_combinations),
                label,
                {
                    component: [slot + 1 for slot in sorted(slots)]
                    for component, slots in combo_component_slots.items()
                },
            ),
            flush=True,
        )
        try:
            combo_cfg = copy.deepcopy(cfg)
            _apply_cli_overrides(combo_cfg, args)
            combo_cfg.validation_metric_scope = "all"
            available_keys = {group_key_from_parsed(row) for row in combo_rows}
            combo_train_keys = set(train_keys) & available_keys
            combo_validation_keys = set(validation_keys) & available_keys
            if not combo_sim_rows:
                raise RuntimeError("No simulation data is available for this combination")
            if not combo_rows or not combo_train_keys:
                raise RuntimeError("No merged real training data is available for this combination")
            if combo_validation_keys:
                combo_cfg.explicit_train_group_keys = sorted(combo_train_keys)
                combo_cfg.explicit_validation_group_keys = sorted(combo_validation_keys)
                combo_cfg.require_validation = True
            else:
                combo_cfg.checkpoint_selection = "training"
                combo_cfg.explicit_train_group_keys = sorted(available_keys)
                combo_cfg.explicit_validation_group_keys = []
                combo_cfg.require_validation = False
                if str(parent_entry.get("fidelity_mode", "multifidelity")) == "multifidelity":
                    parent_loss_targets = _parent_component_train_losses(
                        new_version_dir, parent_entry
                    )
                    combo_cfg.parent_train_loss_targets = parent_loss_targets
                    combo_cfg.epochs_after_parent_loss = int(args.epochs_after_parent_loss)

            combo_correction_keys = {
                group_key_from_parsed(row) for row in correction_parsed
                if int(row.exc_id) == excitation_id and int(row.ch_id) == channel_id
            }
            fidelity_mode = "multifidelity"
            prediction_output = "high"
            combination_states[key] = {
                "label": label,
                "staging_combo_dir": staging_combo_dir,
                "final_combo_dir": final_combo_dir,
                "has_parent": True,
                "row_count": len(combo_rows),
                "sim_row_count": len(combo_sim_rows),
                "real_row_count": len(combo_rows),
                "fidelity_mode": fidelity_mode,
                "prediction_output": prediction_output,
                "component_slots": {
                    component: sorted(slots)
                    for component, slots in combo_component_slots.items()
                },
                "results": {},
                "finalized": False,
            }

            for component, slot_indices in combo_component_slots.items():
                parent_component_entry = parent_entry.get("components", {}).get(component)
                if not parent_component_entry:
                    raise RuntimeError(
                        "Parent model inventory is missing FDR component {!r}".format(component)
                    )
                parent_slot_values = parent_component_entry.get("slot_checkpoints")
                if parent_slot_values:
                    parent_checkpoint_paths = [
                        base_version_dir / value for value in parent_slot_values
                    ]
                else:
                    parent_checkpoint = (
                        base_version_dir / parent_component_entry["checkpoint"]
                    )
                normalizer_paths = {
                    "input_sim": parent_component_entry.get("normalizer_input_sim")
                    or parent_component_entry.get("normalizer_input"),
                    "output_sim": parent_component_entry.get("normalizer_output_sim")
                    or parent_component_entry.get("normalizer_output"),
                    "input_real": parent_component_entry.get("normalizer_input_real")
                    or parent_component_entry.get("normalizer_input"),
                    "output_real": parent_component_entry.get("normalizer_output_real")
                    or parent_component_entry.get("normalizer_output"),
                }
                component_cfg = copy.deepcopy(combo_cfg)
                component_cfg._incremental_selected_slots = list(slot_indices)
                if parent_slot_values:
                    component_cfg._incremental_parent_checkpoints = [
                        str(path) for path in parent_checkpoint_paths
                    ]
                else:
                    component_cfg._incremental_parent_checkpoint = str(parent_checkpoint)
                component_cfg._incremental_parent_normalizers = {
                    name: str(base_version_dir / relative_path)
                    for name, relative_path in normalizer_paths.items()
                    if relative_path
                }
                dataset_metadata = {
                    "manifest": manifest,
                    "dataset_manifest_path": "../../../dataset_manifest.json",
                    "training_mode": "slot_selective_incremental_correction",
                    "sim_dataset_fingerprint": sim_manifest["dataset_fingerprint"],
                    "fidelity_mode": fidelity_mode,
                    "prediction_output": prediction_output,
                    "model_filename": "model_slot1.pth",
                    "model_filenames": ["model_slot1.pth", "model_slot2.pth", "model_slot3.pth"],
                    "parent_model_version": base_model_version,
                    "parent_dataset_fingerprint": (
                        None if parent_manifest is None
                        else parent_manifest.get("dataset_fingerprint")
                    ),
                    "excitation_id": excitation_id,
                    "excitation_name": excitation_name(excitation_id),
                    "channel_id": channel_id,
                    "corrected_group_keys": [
                        list(group_key) for group_key in sorted(combo_correction_keys)
                    ],
                    "replaced_group_keys": [
                        list(group_key) for group_key in merge_info["replaced_group_keys"]
                    ],
                    "added_group_keys": [
                        list(group_key) for group_key in merge_info["added_group_keys"]
                    ],
                    "selected_components": [component],
                    "selected_slots": [slot + 1 for slot in slot_indices],
                    "target_names": list(FDR_COMPONENT_TARGETS[component]),
                    "storage_directory": "{}/{}".format(
                        parent_entry["relative_dir"], component
                    ),
                }
                print(
                    "[CORRECTION-QUEUE] {} / {} slots={} storage={}".format(
                        label,
                        component,
                        [slot + 1 for slot in slot_indices],
                        staging_combo_dir / component,
                    ),
                    flush=True,
                )
                tasks.append(
                    {
                        "cfg": component_cfg,
                        "sim_parsed": combo_sim_rows,
                        "real_parsed": combo_rows,
                        "model_version": new_model_version,
                        "version_dir": str(staging_combo_dir),
                        "args": args,
                        "dataset_metadata": dataset_metadata,
                        "excitation_id": excitation_id,
                        "channel_id": channel_id,
                        "component": component,
                    }
                )
        except Exception as exc:
            failures.append(
                {
                    "excitation_id": excitation_id,
                    "excitation_name": excitation_name(excitation_id),
                    "channel_id": channel_id,
                    "components": sorted(combo_component_slots),
                    "selected_slots": {
                        component: [slot + 1 for slot in sorted(slots)]
                        for component, slots in combo_component_slots.items()
                    },
                    "row_count": len(combo_rows),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "parent_model_retained": True,
                }
            )
            print("[SKIP] {}: {}: {}".format(label, type(exc).__name__, exc), flush=True)

    def write_incremental_inventory():
        write_model_inventory(
            new_version_dir,
            model_version=new_model_version,
            parent_model_version=base_model_version,
            models=result_models.values(),
            failures=failures,
        )

    def finalize_combination(key: Tuple[int, int]):
        state = combination_states[key]
        if state["finalized"]:
            return
        state["finalized"] = True
        results = state["results"]
        failed_results = [
            result for result in results.values() if not result.get("ok")
        ]
        successful_components = {
            component for component, result in results.items() if result.get("ok")
        }

        # Failed workers only touch the isolated staging directory, so the
        # inherited component files in the new version remain unchanged.
        parent_entry = result_models[key]

        if failed_results:
            details = "; ".join(
                "{}: {}: {}".format(
                    result["component"],
                    result.get("error_type", "WorkerError"),
                    result.get("error", "unknown worker failure"),
                )
                for result in failed_results
            )
            failures.append(
                {
                    "excitation_id": key[0],
                    "excitation_name": excitation_name(key[0]),
                    "channel_id": key[1],
                    "components": [result["component"] for result in failed_results],
                    "selected_slots": {
                        component: [slot + 1 for slot in state["component_slots"][component]]
                        for component in state["component_slots"]
                    },
                    "row_count": state["row_count"],
                    "error_type": "ComponentTrainingError",
                    "error": details,
                    "traceback": "\n".join(
                        result.get("traceback", "") for result in failed_results
                    ),
                    "parent_model_retained": True,
                }
            )
            print(
                "[CORRECTION-PARTIAL] {} successful={} failed={}".format(
                    state["label"],
                    sorted(successful_components),
                    [result["component"] for result in failed_results],
                ),
                flush=True,
            )

        if not successful_components:
            if state["staging_combo_dir"].exists():
                shutil.rmtree(state["staging_combo_dir"])
            return

        _replace_selected_component_directories(
            state["staging_combo_dir"],
            state["final_combo_dir"],
            sorted(successful_components),
        )
        if state["staging_combo_dir"].exists():
            shutil.rmtree(state["staging_combo_dir"])

        updated_item = model_entry(
            excitation_id=key[0],
            channel_id=key[1],
            row_count=state["row_count"],
            status="corrected",
            source_model_version=base_model_version,
            fidelity_mode=state["fidelity_mode"],
            prediction_output=state["prediction_output"],
            sim_row_count=state["sim_row_count"],
            real_row_count=state["real_row_count"],
        )
        updated_item["relative_dir"] = parent_entry["relative_dir"]
        for component in FDR_COMPONENT_TARGETS:
            if component not in successful_components:
                updated_item["components"][component] = copy.deepcopy(
                    parent_entry["components"][component]
                )
                continue
            component_entry = updated_item["components"][component]
            component_entry["fidelity_mode"] = state["fidelity_mode"]
            component_entry["prediction_output"] = state["prediction_output"]

        result_models[key] = updated_item
        print(
            "[CORRECTION-OK] {} components={} storage={}".format(
                state["label"],
                sorted(successful_components),
                state["final_combo_dir"],
            ),
            flush=True,
        )

    write_incremental_inventory()
    print(
        f"[PARALLEL] workers={args.parallel_workers} "
        f"pending_components={len(tasks)} combinations={len(combination_states)}",
        flush=True,
    )
    completed_tasks = 0
    for result in _run_incremental_component_tasks(tasks, args.parallel_workers):
        key = (int(result["excitation_id"]), int(result["channel_id"]))
        component = str(result["component"])
        state = combination_states[key]
        state["results"][component] = result
        completed_tasks += 1
        if result.get("ok"):
            print(f"[TASK-OK] {state['label']}/{component}", flush=True)
        else:
            print(
                f"[TASK-FAIL] {state['label']}/{component}: "
                f"{result.get('error_type', 'WorkerError')}: "
                f"{result.get('error', 'unknown worker failure')}",
                flush=True,
            )
        if len(state["results"]) == len(state["component_slots"]):
            finalize_combination(key)
            write_incremental_inventory()
        print(
            f"[PROGRESS] components={completed_tasks}/{len(tasks)} "
            f"combinations={sum(item['finalized'] for item in combination_states.values())}/"
            f"{len(combination_states)}",
            flush=True,
        )

    fixnn_path = new_version_dir / "FixNN.txt"
    fixnn_path.write_text(
        _format_fixnn_text(selection_by_combo),
        encoding="utf-8",
    )

    write_incremental_inventory()
    print(
        f"[MODEL-INVENTORY] total={len(result_models)} corrected="
        f"{sum(item.get('status') == 'corrected' for item in result_models.values())} "
        f"skipped={len(failures)} path={new_version_dir / 'models_manifest.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    raise SystemExit(
        run_executable(main, "train_incremental", get_exe_dir())
    )
