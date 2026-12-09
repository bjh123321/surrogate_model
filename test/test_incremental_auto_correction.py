from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from surrogate_model.cli.train_incremental import (
    _filter_error_selection_by_real_slots,
    _format_fixnn_text,
    _read_error_selection,
)
from surrogate_model.config import Config
from surrogate_model.models.blocks import TargetMultifidelityMFDNN
from surrogate_model.train.loops import _initialize_incremental_component_model
from surrogate_model.utils.excitation_channel_models import (
    FDR_COMPONENT_TARGETS,
    configure_channel_names,
    copy_parent_model_directories_remapped,
    model_entry,
)
from surrogate_model.utils.channel_schema import (
    LEGACY_CHANNEL_NAMES,
    SIM_ONLY_CHANNEL_NAMES,
)


def test_error_files_select_component_slots_and_a_maps_to_both_residue_heads():
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        channel_names = ("LVT1",) + tuple(sorted(SIM_ONLY_CHANNEL_NAMES))
        schema = SimpleNamespace(
            id_by_name={name: index for index, name in enumerate(channel_names)},
            channel_names=channel_names,
        )
        sim_only_error_rows = "".join(
            "3.0,0.90,{},99.0,99.0,99.0\n".format(name)
            for name in sorted(SIM_ONLY_CHANNEL_NAMES)
        )
        (root / "ERROR_VF_H0300_FXD_FDC.dat").write_text(
            "H,M,ch,err1,err2,err3\n"
            "3.0,0.90,LVT1,10.1,10.0,nan\n"
            + sim_only_error_rows,
            encoding="utf-8",
        )
        (root / "ERROR_VG_H0300_FXD_FDC.dat").write_text(
            "H,M,ch,err1,err2,err3\n"
            "3.0,0.90,LVT1,0,50.1,0\n",
            encoding="utf-8",
        )
        (root / "ERROR_VA_H0300_FXD_FDC.dat").write_text(
            "H,M,ch,err1,err2,err3\n"
            "3.0,0.90,LVT1,0,0,50.1\n",
            encoding="utf-8",
        )

        selection, file_count = _read_error_selection(root, schema)

        assert file_count == 3
        assert set(selection) == {(0, 0)}
        assert selection[(0, 0)]["frequency"] == {0}
        assert selection[(0, 0)]["damping"] == {1}
        assert selection[(0, 0)]["residue_magnitude"] == {2}
        assert selection[(0, 0)]["residue_phase"] == {2}

        parsed = [
            SimpleNamespace(exc_id=0, ch_id=0, mask=[1.0, 0.0, 1.0])
        ]
        filtered = _filter_error_selection_by_real_slots(selection, parsed)
        assert filtered[(0, 0)] == {
            "frequency": {0},
            "residue_magnitude": {2},
            "residue_phase": {2},
        }


def test_legacy_fixnn_component_is_migrated_into_standard_component_directory():
    configure_channel_names(["LVT1"])
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        parent_dir = root / "M0.80"
        new_dir = root / "M0.90"
        standard_dir = parent_dir / "FXD_FDC" / "LVT1"
        for component in FDR_COMPONENT_TARGETS:
            component_dir = standard_dir / component
            component_dir.mkdir(parents=True)
            for slot in (1, 2, 3):
                (component_dir / "model_slot{}.pth".format(slot)).write_text(
                    "{}-{}".format(component, slot), encoding="utf-8"
                )

        legacy_fix_component_dir = (
            parent_dir / "FixNN" / "FXD_FDC" / "LVT1" / "damping"
        )
        legacy_fix_component_dir.mkdir(parents=True)
        for slot in (1, 2, 3):
            (legacy_fix_component_dir / "model_slot{}.pth".format(slot)).write_text(
                "fixed damping-{}".format(slot), encoding="utf-8"
            )

        entry = model_entry(
            excitation_id=0,
            channel_id=0,
            row_count=10,
            status="corrected",
        )
        entry["components"]["damping"]["checkpoint"] = (
            "FixNN/FXD_FDC/LVT1/damping/model_slot1.pth"
        )
        entry["components"]["damping"]["slot_checkpoints"] = [
            "FixNN/FXD_FDC/LVT1/damping/model_slot{}.pth".format(slot)
            for slot in (1, 2, 3)
        ]
        inventory = {"model_version": "M0.80", "models": [entry]}

        copied, rebuild = copy_parent_model_directories_remapped(
            parent_dir,
            new_dir,
            inventory,
            {"LVT1": {"channel_id": 0, "excitation_position": "FXD"}},
        )

        assert rebuild == []
        assert (
            new_dir / "FXD_FDC" / "LVT1" / "damping" / "model_slot1.pth"
        ).read_text(encoding="utf-8") == "fixed damping-1"
        assert copied[0]["components"]["damping"]["checkpoint"] == (
            "FXD_FDC/LVT1/damping/model_slot1.pth"
        )
        assert copied[0]["components"]["damping"]["slot_checkpoints"] == [
            "FXD_FDC/LVT1/damping/model_slot{}.pth".format(slot)
            for slot in (1, 2, 3)
        ]
        assert not (new_dir / "FixNN").exists()
    configure_channel_names(LEGACY_CHANNEL_NAMES)


def test_fixnn_text_lists_real_channel_names_and_parameter_slots_only():
    configure_channel_names(["LVT1", "LVT2"])
    try:
        selection = {
            (1, 0): {
                "frequency": {1},
                "residue_magnitude": {0},
                "residue_phase": {0},
            },
            (1, 1): {"damping": {2}},
        }
        assert _format_fixnn_text(selection) == (
            "FXD_DC\n"
            "  LVT1:\n"
            "    F: Slot2\n"
            "    A: Slot1\n"
            "  LVT2:\n"
            "    G: Slot3\n"
        )
    finally:
        configure_channel_names(LEGACY_CHANNEL_NAMES)


def _small_config():
    cfg = Config()
    cfg.independent_slots = True
    cfg.use_modulation = False
    cfg.model_target_names = ["freq"]
    cfg.low_hidden = [8, 8]
    cfg.adapt_hidden = [8]
    return cfg


def test_incremental_initialization_randomizes_only_selected_slot():
    cfg = _small_config()
    torch.manual_seed(7)
    parent_model = TargetMultifidelityMFDNN(cfg)
    with TemporaryDirectory() as temp_dir:
        checkpoint_path = Path(temp_dir) / "parent.pth"
        torch.save({"model_state_dict": parent_model.state_dict()}, checkpoint_path)

        torch.manual_seed(1234)
        child_model = TargetMultifidelityMFDNN(cfg)
        cfg._incremental_selected_slots = [1]
        cfg._incremental_parent_checkpoint = str(checkpoint_path)

        selected_slots = _initialize_incremental_component_model(child_model, cfg)

        assert selected_slots == (1,)
        for group_name in ("low", "lin", "adaptation"):
            parent_group = getattr(parent_model, group_name)
            child_group = getattr(child_model, group_name)
            for slot in (0, 2):
                for parent_param, child_param in zip(
                    parent_group.slots[slot].parameters(),
                    child_group.slots[slot].parameters(),
                ):
                    torch.testing.assert_close(
                        parent_param, child_param, rtol=0, atol=0
                    )
        for parent_param, child_param in zip(
            parent_model.emb_exc.parameters(), child_model.emb_exc.parameters()
        ):
            torch.testing.assert_close(parent_param, child_param, rtol=0, atol=0)

        selected_differences = []
        for group_name in ("low", "lin", "adaptation"):
            parent_group = getattr(parent_model, group_name)
            child_group = getattr(child_model, group_name)
            selected_differences.extend(
                not torch.equal(parent_param, child_param)
                for parent_param, child_param in zip(
                    parent_group.slots[1].parameters(),
                    child_group.slots[1].parameters(),
                )
            )
        assert any(selected_differences)


def test_missing_parent_sim_only_combination_is_ignored_without_extra_error():
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        parent_dir = root / "M0.80"
        new_dir = root / "M0.90"
        parent_dir.mkdir()

        # The main-branch channel-schema policy keeps simulation-only data in
        # SIM and excludes it from REAL. An absent parent model entry is not
        # itself an error and must not create a correction task.
        copied, rebuild = copy_parent_model_directories_remapped(
            parent_dir,
            new_dir,
            {"model_version": "M0.80", "models": []},
            {"F1Z": {"channel_id": 0, "excitation_position": None}},
        )
        assert copied == []
        assert rebuild == []

        selection = {(0, 0): {"frequency": {0}}}
        assert _filter_error_selection_by_real_slots(selection, []) == {}


if __name__ == "__main__":
    test_error_files_select_component_slots_and_a_maps_to_both_residue_heads()
    test_legacy_fixnn_component_is_migrated_into_standard_component_directory()
    test_fixnn_text_lists_real_channel_names_and_parameter_slots_only()
    test_incremental_initialization_randomizes_only_selected_slot()
    test_missing_parent_sim_only_combination_is_ignored_without_extra_error()
    print("automatic ERROR selection, FixNN.txt, legacy migration, and slot initialization: PASS")
