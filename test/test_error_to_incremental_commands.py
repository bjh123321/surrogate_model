from pathlib import Path

from surrogate_model.cli.generate_incremental_commands import (
    collect_slot_failures,
    format_train_commands,
)


def _write_error(path: Path, rows):
    path.write_text(
        "H,M,ch,err1,err2,err3\n"
        + "".join(
            "{},{},{},{},{},{}\n".format(*row)
            for row in rows
        ),
        encoding="utf-8",
    )


def test_error_rows_generate_component_and_slot_specific_tasks(tmp_path):
    _write_error(
        tmp_path / "ERROR_VF_H0823_FXD_FDC.dat",
        [
            (8.23, 0.90, "LVT1", "nan", 11.0, 10.0),
            (8.23, 0.98, "LVT2", 12.0, "nan", 0.0),
            (8.23, 0.90, "F1Z", 99.0, 99.0, 99.0),
        ],
    )
    _write_error(
        tmp_path / "ERROR_VG_H0823_FXD_FDC.dat",
        [
            (8.23, 0.90, "LVT1", 51.0, 50.0, 0.0),
            (8.23, 0.98, "LVT2", 0.0, 0.0, 60.0),
        ],
    )
    _write_error(
        tmp_path / "ERROR_VA_H0823_FXD_FDC.dat",
        [
            (8.23, 0.90, "LVT1", 0.0, 51.0, 0.0),
            (8.23, 0.98, "RVT1", 0.0, 0.0, 55.0),
        ],
    )
    _write_error(
        tmp_path / "ERROR_VF_H0823_FXD_DC.dat",
        [(8.23, 0.90, "RRY1", 0.0, 0.0, 11.0)],
    )

    tasks = collect_slot_failures(tmp_path)
    by_key = {
        (task["excitation"], task["channel"], tuple(task["components"]), tuple(task["slots"])): task
        for task in tasks
    }

    assert (
        "FXD_FDC", "LVT1", ("damping",), (1,)
    ) in by_key
    assert (
        "FXD_FDC", "LVT1",
        ("frequency", "residue_magnitude", "residue_phase"), (2,)
    ) in by_key
    assert (
        "FXD_FDC", "LVT2", ("frequency",), (1,)
    ) in by_key
    assert (
        "FXD_FDC", "LVT2", ("damping",), (3,)
    ) in by_key
    assert (
        "FXD_FDC", "RVT1",
        ("residue_magnitude", "residue_phase"),
        (3,),
    ) in by_key
    assert (
        "FXD_DC", "RRY1", ("frequency",), (3,)
    ) in by_key

    # Values equal to a threshold and NaN values do not trigger correction.
    lvt1_damping = by_key[("FXD_FDC", "LVT1", ("damping",), (1,))]
    lvt1_fa = by_key[
        (
            "FXD_FDC", "LVT1",
            ("frequency", "residue_magnitude", "residue_phase"), (2,)
        )
    ]
    assert any(
        item[2] == "G" and item[3] == 51.0
        for item in lvt1_damping["slot_details"][1]
    )
    assert not any(
        item[2] == "G" for item in lvt1_fa["slot_details"][2]
    )


def test_commands_use_existing_incremental_cli_selectors(tmp_path):
    _write_error(
        tmp_path / "ERROR_VA_H0823_FXD_FDC.dat",
        [(8.23, 0.90, "LVT1", 0.0, 55.0, 0.0)],
    )
    tasks = collect_slot_failures(tmp_path)
    lines = format_train_commands(tasks, tmp_path / "correction_user_input.dat")
    command = "\n".join(lines)

    assert "--user_input" in command
    assert "--components 'residue_magnitude,residue_phase'" in command
    assert "--excitation 'FXD_FDC'" in command
    assert "--channel 'LVT1'" in command
    assert "--slot '2'" in command
    assert "M=0.90" in command


def test_nan_only_and_non_fxd_channels_do_not_create_tasks(tmp_path):
    _write_error(
        tmp_path / "ERROR_VF_H0823_FXD_FDC.dat",
        [
            (8.23, 0.90, "LVT1", "nan", "", "nan"),
            (8.23, 0.90, "F1Z", 80.0, 80.0, 80.0),
        ],
    )
    assert collect_slot_failures(tmp_path) == []
