from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from surrogate_model.utils.exe_runtime import run_executable


FXD_CHANNELS = (
    "LVT1", "LVT2", "LVT3", "LVT4", "LRY", "LRY1",
    "RVT1", "RVT2", "RVT3", "RVT4", "RRY", "RRY1",
)
ERROR_FILE_PATTERN = re.compile(
    r"^ERROR_(VF|VG|VA)_(H\d+)_(FXD_(?:FDC|DC))$",
    flags=re.IGNORECASE,
)
METRIC_CONFIG = {
    "VF": ("F", 10.0, ("frequency",)),
    "VG": ("G", 50.0, ("damping",)),
    "VA": ("A", 50.0, ("residue_magnitude", "residue_phase")),
}
COMPONENT_ORDER = (
    "frequency", "damping", "residue_magnitude", "residue_phase"
)


def _as_finite_float(value: object) -> Optional[float]:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_error_file_name(path: Path) -> Optional[Tuple[str, float, str]]:
    match = ERROR_FILE_PATTERN.fullmatch(path.stem)
    if match is None:
        return None
    scan_type, height_token, excitation = match.groups()
    height = int(height_token[1:]) / 100.0
    return scan_type.upper(), height, excitation.upper()


def _read_error_rows(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("ERROR 文件缺少 CSV 表头: {}".format(path))
        normalized = {
            str(name).strip().lower(): name for name in reader.fieldnames
        }
        required = {"h", "m", "ch", "err1", "err2", "err3"}
        missing = sorted(required - set(normalized))
        if missing:
            raise ValueError(
                "ERROR 文件 {} 缺少列: {}".format(path.name, missing)
            )
        for raw in reader:
            yield {
                key: raw.get(normalized[key])
                for key in required
            }


def collect_slot_failures(error_dir: Path) -> List[dict]:
    """Read fixed-height FXD VF/VG/VA error files and collect failed slot tasks.

    NaN, blank, infinite, or otherwise non-numeric slot errors are ignored.
    A response-amplitude failure selects both residue components.
    """
    error_dir = Path(error_dir).expanduser()
    if not error_dir.is_dir():
        raise FileNotFoundError("ERROR 文件目录不存在: {}".format(error_dir))

    # (excitation, channel, slot) -> metric -> {(height, mach, error)}
    failures = defaultdict(lambda: defaultdict(set))
    matching_files = sorted(error_dir.rglob("ERROR_*.dat"))
    processed_files = 0

    for path in matching_files:
        file_info = _parse_error_file_name(path)
        if file_info is None:
            continue
        scan_type, filename_height, excitation = file_info
        metric, threshold, components = METRIC_CONFIG[scan_type]
        processed_files += 1

        for row in _read_error_rows(path):
            height = _as_finite_float(row.get("h"))
            mach = _as_finite_float(row.get("m"))
            channel = str(row.get("ch") or "").strip().upper()
            if height is None:
                height = filename_height
            if mach is None or channel not in FXD_CHANNELS:
                continue

            for slot_number in (1, 2, 3):
                error = _as_finite_float(row.get("err{}".format(slot_number)))
                # Missing/invalid measurements are not treated as zero or failure.
                if error is None or error <= threshold:
                    continue
                key = (excitation, channel, slot_number)
                failures[key][metric].add((height, mach, error, components))

    if processed_files == 0:
        raise FileNotFoundError(
            "目录中没有匹配的 FXD ERROR_VF/ERROR_VG/ERROR_VA 文件: {}".format(
                error_dir
            )
        )

    # train_incremental selects component(s), excitation, channel and slot;
    # it intentionally has no Mach selector. Keep Mach/height as command comments
    # while leaving correction-dataset selection to the existing user_input file.
    grouped = {}
    for (excitation, channel, slot_number), metric_records in failures.items():
        selected_components = set()
        details = []
        for metric, records in metric_records.items():
            for height, mach, error, components in records:
                selected_components.update(components)
                details.append((height, mach, metric, error))
        if not selected_components:
            continue
        component_tuple = tuple(
            component for component in COMPONENT_ORDER
            if component in selected_components
        )
        group_key = (excitation, channel, component_tuple)
        entry = grouped.setdefault(
            group_key,
            {"slots": set(), "slot_details": defaultdict(set)},
        )
        entry["slots"].add(slot_number)
        entry["slot_details"][slot_number].update(details)

    commands = []
    for (excitation, channel, components), entry in sorted(grouped.items()):
        slots = sorted(entry["slots"])
        commands.append({
            "excitation": excitation,
            "channel": channel,
            "components": list(components),
            "slots": slots,
            "slot_details": {
                slot: sorted(details)
                for slot, details in entry["slot_details"].items()
            },
        })
    return commands


def _powershell_quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def format_train_commands(
    commands: Sequence[dict], train_task_file: Path
) -> List[str]:
    task_file = str(Path(train_task_file).expanduser().resolve())
    output = []
    for task in commands:
        slots = list(task["slots"])
        components = list(task["components"])
        component_flag = "--component" if len(components) == 1 else "--components"
        slot_flag = "--slot" if len(slots) == 1 else "--slots"

        detail_lines = []
        for slot in slots:
            details = sorted(task["slot_details"].get(slot, []))
            detail_text = ", ".join(
                "H={:.2f}, M={:.2f}, E{}={:.6g}%".format(
                    height, mach, metric, error
                )
                for height, mach, metric, error in details
            )
            detail_lines.append("Slot {}: {}".format(slot, detail_text))

        output.append(
            "# {} / {} | {}".format(
                task["excitation"], task["channel"], " ; ".join(detail_lines)
            )
        )
        output.append(
            "python -m surrogate_model.cli.train_incremental "
            "--user_input {} {} {} --excitation {} --channel {} {} {}".format(
                _powershell_quote(task_file),
                component_flag,
                _powershell_quote(",".join(components)),
                _powershell_quote(task["excitation"]),
                _powershell_quote(task["channel"]),
                slot_flag,
                _powershell_quote(",".join(str(slot) for slot in slots)),
            )
        )
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read ERROR_user.py output and print train_incremental commands "
            "for failed FXD channel/slot/component combinations."
        )
    )
    parser.add_argument(
        "--error-dir",
        required=True,
        help="Directory containing ERROR_VF/ERROR_VG/ERROR_VA .dat files.",
    )
    parser.add_argument(
        "--train-task-file",
        default=None,
        help=(
            "Optional four-line user_input.dat for train_incremental.py. "
            "Defaults to cli/user_input.dat; its selected-CG list controls the "
            "real correction files used."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    commands = collect_slot_failures(Path(args.error_dir))
    task_file = (
        Path(args.train_task_file).expanduser()
        if args.train_task_file
        else get_exe_dir() / "user_input.dat"
    )
    lines = format_train_commands(commands, task_file)
    if not commands:
        print("没有发现需要校正的 FXD 槽位/组件。")
        return 0
    print("识别到 {} 条增量校正命令：".format(len(commands)))
    print()
    print("\n".join(lines))
    return 0


def get_exe_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent


if __name__ == "__main__":
    raise SystemExit(
        run_executable(main, "error_to_incremental_commands", get_exe_dir())
    )
