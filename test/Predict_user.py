# %%
import argparse
import re
import sys
import configparser
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter

from surrogate_model.models.checkpoint_utils import (
    build_model_from_checkpoint,
    load_slot_checkpoint_bundle,
)
from surrogate_model.data.normalizer import Normalizer
from surrogate_model.data.xlsx_utils import load_signal_type_rows
from surrogate_model.test.residue_pred import build_BA_from_residues
# from Error import calc_relative_error
from surrogate_model.test.pp_utils import build_exc_seg_list, calc_pp_for_freq
from surrogate_model.utils.argparse_compat import BooleanOptionalAction
from surrogate_model.utils.exe_runtime import run_executable, split_user_input_arg
from surrogate_model.utils.channel_schema import (
    channel_detail_path_from_ini,
    load_channel_schema,
    load_saved_channel_schema,
)
from surrogate_model.utils.excitation_channel_models import (
    EXCITATION_NAMES,
    FDR_COMPONENT_TARGETS,
    configure_channel_names,
    inventory_index,
    load_model_inventory,
)


DEFAULT_DAMPING_TANH_MIN_MACH_SCALE = 0.10
DEFAULT_DAMPING_EXTRAPOLATION_TRANSITION_MACH = 0.05
DEFAULT_DAMPING_EXTRAPOLATION_FIT_MACH = 0.05
DEFAULT_DAMPING_PREDICTION_FLOOR = 1e-6
DEFAULT_PREDICTION_DAMPING_MIN = 2.0
DEFAULT_PREDICTION_DAMPING_MAX = None


def get_exe_dir():
    """
    返回 exe 所在目录：
    - 打包后（exe）：exe 文件所在目录
    - 未打包（python 运行）：当前脚本所在目录
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    else:
        return Path(__file__).resolve().parent



from functools import lru_cache

@lru_cache(maxsize=None)
def _load_channel_freq_ranges(csv_path: Path) -> Dict[str, List[Optional[Tuple[float, float]]]]:
    """读取通道频率范围表（csv）。每行格式：channel, r1, r2, r3
    其中 r? 形如 '0-20'，允许为空。返回 {channel: [ (fmin,fmax) or None ] * 3 }。
    """
    df = pd.read_csv(csv_path, header=None, dtype=str, encoding="utf-8-sig")
    mp: Dict[str, List[Optional[Tuple[float, float]]]] = {}
    for _, row in df.iterrows():
        ch = (row.iloc[0] or "").strip()
        if not ch:
            continue
        ranges: List[Optional[Tuple[float, float]]] = []
        for k in range(1, 4):
            val = ""
            if k < len(row):
                val = "" if row.iloc[k] is None else str(row.iloc[k]).strip()
            if not val or val.lower() == "nan":
                ranges.append(None)
                continue
            m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*[-~]\s*([0-9]+(?:\.[0-9]+)?)\s*$", val)
            if not m:
                ranges.append(None)
                continue
            fmin = float(m.group(1))
            fmax = float(m.group(2))
            if fmax < fmin:
                fmin, fmax = fmax, fmin
            ranges.append((fmin, fmax))
        while len(ranges) < 3:
            ranges.append(None)
        mp[ch] = ranges[:3]
    return mp


def _select_modes_by_freq_ranges(
    freqs_all: np.ndarray,
    alpha_all: np.ndarray,
    omega_all: np.ndarray,
    rho_all: np.ndarray,
    ranges: List[Optional[Tuple[float, float]]],
) -> Tuple[List[int], List[str], List[str]]:
    """按 ranges（最多3个频率段）筛选模态：
    - 每个频率段至多取 1 个模态（rho 最大）
    - 输出：所选模态在原数组中的索引列表（去重）、频率槽位字符串（3个）、阻尼槽位字符串（3个）
    """
    used = set()
    chosen_idx: List[int] = []
    freq_slots: List[str] = ["" for _ in range(3)]
    damp_slots: List[str] = ["" for _ in range(3)]

    for i in range(3):
        rg = ranges[i] if i < len(ranges) else None
        if rg is None:
            continue
        fmin, fmax = rg
        cand = (freqs_all >= fmin) & (freqs_all <= fmax)
        if not np.any(cand):
            continue
        cand_idx = np.where(cand)[0]
        cand_idx = np.array([ix for ix in cand_idx.tolist() if ix not in used], dtype=int)
        if cand_idx.size == 0:
            continue
        best_local = cand_idx[int(np.argmax(rho_all[cand_idx]))]
        used.add(int(best_local))
        chosen_idx.append(int(best_local))
        chosen_freq = float(freqs_all[best_local])
        a = float(alpha_all[best_local])
        w = float(omega_all[best_local])
        damping = (-a / np.sqrt(a * a + w * w)) * 200.0
        freq_slots[i] = f"{chosen_freq:.2f}"
        damp_slots[i] = f"{damping:.6f}"

    if chosen_idx:
        chosen_idx = sorted(chosen_idx, key=lambda ix: float(freqs_all[ix]))
    return chosen_idx, freq_slots, damp_slots


# ============================================================
# 1) 规则函数：通道筛选 / tag 格式化
# ============================================================
channels = ["LW1", "LW2", "LW3", "LAI", "RW1", "RW2", "RW3", "RAI",
            "LVT1", "LVT2", "LVT3", "LVT4", "LRY", "LRY1", "RVT1", "RVT2",
            "RVT3", "RVT4", "RRY", "RRY1", "LHT1", "LHT4", "LHT2", "LHT3",
            "RHT1", "RHT4", "RHT2", "RHT3", "F1Z", "F1Y", "ZWL1Y", "ZWL1Z",
            "YWL1Y", "YWL1Z"
            ]
channel_ids_by_excitation = {
    0: tuple(range(8, 20)),
    1: tuple(range(8, 20)),
    2: tuple(range(20, 28)),
    3: tuple(range(20, 28)),
    4: tuple(range(0, 8)),
    5: tuple(range(0, 8)),
}

def channels_for_exc_plot(exc_id: int) -> np.ndarray:
    """
    与训练数据的激励编号保持一致：
      0/1 -> FXD -> 8..19
      2/3 -> PW  -> 20..27
      4/5 -> JFY -> 0..7
    """
    return np.asarray(channel_ids_by_excitation.get(int(exc_id), ()), dtype=np.int64)


def format_H_tag(H_km: float) -> str:
    """
    高度 tag：两位整数 + 两位小数（保持 4 位），例如 8.23 -> H0823
    """
    s = f"{H_km:05.2f}"  # '08.23'
    return "H" + s.replace(".", "")


def format_M_tag(M: float) -> str:
    """
    马赫 tag：一位整数 + 两位小数（保持 3 位），例如 1.00 -> M100, 0.85 -> M085
    """
    s = f"{M:04.2f}"  # '1.00'
    return "M" + s.replace(".", "")


def parse_amp_tag(tag: str) -> float:
    """
    解析 0d5 / 1d0 / 1d5 -> 0.5 / 1.0 / 1.5
    """
    m = re.fullmatch(r"(\d+)d(\d+)", tag.strip())
    if not m:
        raise ValueError(f"无法解析幅值倍率: {tag}")
    a = int(m.group(1))
    b = int(m.group(2))
    # 约定 d 后面是一位小数（0..9）。如果你以后出现两位小数再改这里
    return a + b / 10.0


# ============================================================
# 2) ini 解析：把 DataX 解析成 entry
# ============================================================

@dataclass
class TableEntry:
    key: str          # Data1/Data2...
    raw: str          # 原始字符串 FXD_FDC_A_0d5_H1111_M100
    sortie_num: str   # '002'
    exc_name: str     # FXD_FDC / JFY_DC
    kind: str         # A / B / AB ...
    amp_tag: str      # 0d5 / 1d0 ...
    amp: float        # 0.5 / 1.0 ...
    H_tag: str        # H1111
    M_tag: str        # M100
    H_km: float       # 11.11
    M: float          # 1.00
    exc_id: int       # 0..5


def parse_data_string(data_str: str) -> Tuple[str, str, str, str, str]:
    """
    把 'FXD_FDC_A_0d5_H1111_M100' 拆成：
      exc_name='FXD_FDC'
      kind='A'
      amp_tag='0d5'
      H_tag='H1111'
      M_tag='M100'
    规则：从右往左拆，最后两段一定是 Hxxxx、Mxxx。
    """
    parts = data_str.strip().split("_")
    if len(parts) < 5:
        raise ValueError(f"Data 格式不合法: {data_str}")

    M_tag = parts[-1]
    H_tag = parts[-2]
    amp_tag = parts[-3]
    kind = parts[-4]
    exc_name = "_".join(parts[:-4])

    if not re.fullmatch(r"H\d{4}", H_tag):
        raise ValueError(f"H_tag 不合法: {H_tag} in {data_str}")
    if not re.fullmatch(r"M\d{3}", M_tag):
        raise ValueError(f"M_tag 不合法: {M_tag} in {data_str}")

    return exc_name, kind, amp_tag, H_tag, M_tag


def decode_HM(H_tag: str, M_tag: str) -> Tuple[float, float]:
    """
    H1111 -> 11.11 km
    M100 -> 1.00 Ma
    """
    H_num = int(H_tag[1:])  # 1111
    M_num = int(M_tag[1:])  # 100
    H_km = H_num / 100.0
    M = M_num / 100.0
    return H_km, M


def load_task_from_ini(task_ini_path: str, exc_name_to_id: Dict[str, int]) -> Tuple[str, List[TableEntry]]:
    """
    读取 ini：
      [Sortie] Num=002
      [TABLE] Data1=... Data2=...
    返回：
      sortie_num, entries(list)
    """
    cp = configparser.ConfigParser()
    cp.read(task_ini_path, encoding="utf-8")

    sortie_num = cp.get("Sortie", "Num", fallback="000").strip()

    if "TABLE" not in cp:
        raise ValueError("ini 中缺少 [TABLE] 段")

    entries: List[TableEntry] = []
    for k, v in cp["TABLE"].items():
        # configparser 会把 key 变小写，这里保留原 key 风格即可
        key = k  # 'data1'
        raw = v.strip()

        exc_name, kind, amp_tag, H_tag, M_tag = parse_data_string(raw)
        H_km, M = decode_HM(H_tag, M_tag)
        amp = parse_amp_tag(amp_tag)

        exc_id = int(exc_name_to_id[exc_name])

        entries.append(TableEntry(
            key=key,
            raw=raw,
            sortie_num=sortie_num,
            exc_name=exc_name,
            kind=kind,
            amp_tag=amp_tag,
            amp=amp,
            H_tag=H_tag,
            M_tag=M_tag,
            H_km=H_km,
            M=M,
            exc_id=exc_id,
        ))

    return sortie_num, entries


# ============================================================
# 3) 激励表：读取 + 生成 u(t)
# ============================================================

@dataclass
class ExcSegment:
    amp_base: float
    f0: float
    f1: float
    dur: float


def load_excitation_table(xlsx_path: str, sheet_name: str = "Sheet1") -> Dict[str, List[ExcSegment]]:
    table: Dict[str, List[ExcSegment]] = {}
    for kind, amp, f0, f1, dur in load_signal_type_rows(Path(xlsx_path)):
        seg = ExcSegment(
            amp_base=float(amp),
            f0=float(f0),
            f1=float(f1),
            dur=float(dur),
        )
        table.setdefault(kind, []).append(seg)
    return table



# ============================================================
# 3.5) 路径 ini：读取输出/配置目录
# ============================================================

def load_paths_ini(paths_ini: str) -> Dict[str, str]:
    """读取“路径 ini”（你给的那类 GeneralParameter/.../CONFIG/xxx.ini 之外的路径总表）。

    返回一个扁平 dict，例如：
      {
        "CONFIG": "D:/.../CONFIG",
        "PR_XGD": "D:/.../PR/XGD",
        "VG_CG": ".../VG_CG",
        "VF_CG": ".../VF_CG",
        "HG_CG": ".../HG_CG",
        "HF_CG": ".../HF_CG",
        ...
      }

    规则：
    - 读取每个 section 里第一个以 'path_' 开头的 key。
    - 返回的 key 为 section 名（去掉前后空格）。
    """
    cp = configparser.ConfigParser()
    cp.read(paths_ini, encoding="utf-8")

    out: Dict[str, str] = {}
    for sec in cp.sections():
        # 找形如 path_XXX 的键
        kv = [(k, v) for k, v in cp[sec].items() if k.lower().startswith("path_")]
        if not kv:
            continue
        # 取第一个 path_* 的值
        _, v = kv[0]
        out[sec.strip()] = str(v).strip()
    return out


def _chirp_linear(f0: float, f1: float, dur: float, fs: int) -> np.ndarray:
    N = int(round(dur * fs))
    if N <= 0 or dur <= 0:
        return np.zeros((0,), dtype=np.float64)
    t = np.arange(N, dtype=np.float64) / fs
    k = (f1 - f0) / dur
    phi = 2.0 * np.pi * (f0 * t + 0.5 * k * t * t)
    return np.sin(phi).astype(np.float64)


def build_u_from_kind(kind: str, amp_scale: float, fs: int, table: Dict[str, List[ExcSegment]]) -> np.ndarray:
    """
    kind: A/B/AB...
    amp_scale: 0.5/1.0/1.5...
    """
    if kind not in table:
        raise KeyError(f"激励种类 {kind} 不在激励表中")
    u_list = []
    for seg in table[kind]:
        N = int(round(seg.dur * fs))
        if N <= 0:
            continue

        if seg.amp_base == 0.0 or (seg.f0 == 0.0 and seg.f1 == 0.0):
            u_seg = np.zeros((N,), dtype=np.float64)
        else:
            u_seg = _chirp_linear(seg.f0, seg.f1, seg.dur, fs)
            u_seg *= (seg.amp_base * amp_scale)

        u_list.append(u_seg)

    return np.concatenate(u_list, axis=0) if u_list else np.zeros((0,), dtype=np.float64)


# ============================================================
# 4) 网络推理：batched 推理并返回 numpy（含 omega/rho 物理变换）
# ============================================================

@torch.no_grad()
def _run_infer_single_model_batched(
    model,
    in_norm,
    omegaN: float,
    device: torch.device,
    H_all: np.ndarray,
    M_all: np.ndarray,
    exc_all: np.ndarray,
    ch_all: np.ndarray,
    batch_size: int = 20000,
    predict_output: str = "low",
    mode_freq_ranges: Optional[
        Dict[str, List[Optional[Tuple[float, float]]]]
    ] = None,
    prediction_damping_min: Optional[float] = DEFAULT_PREDICTION_DAMPING_MIN,
    prediction_damping_max: Optional[float] = DEFAULT_PREDICTION_DAMPING_MAX,
):
    """
    输入：
      H_all/M_all: (N,) float32
      exc_all/ch_all: (N,) int64
    输出：
      dict: alpha/omega/rho/sin_theta/cos_theta/valid_mask 均为 numpy，形状 (N, S)
    注意：
      - omega 输出已乘 omegaN（rad/s）
      - rho 输出已 exp
    """
    N = len(H_all)
    kmax = int(model.cfg.K_max)
    ch_limit = int(model.emb_ch.num_embeddings)
    exc_limit = int(model.emb_exc.num_embeddings)
    all_channels = np.asarray(ch_all, dtype=np.int64)
    all_excitations = np.asarray(exc_all, dtype=np.int64)
    bad_channels = sorted(set(all_channels[(all_channels < 0) | (all_channels >= ch_limit)].tolist()))
    bad_excitations = sorted(set(all_excitations[(all_excitations < 0) | (all_excitations >= exc_limit)].tolist()))
    if bad_channels or bad_excitations:
        print(
            "[WARN] Some requested channels/excitations are outside checkpoint embeddings; "
            f"they will be written as zero/empty outputs. bad_ch={bad_channels}, bad_exc={bad_excitations}",
            flush=True,
        )
    outs_acc = {
        key: []
        for key in [
            "alpha",
            "omega",
            "rho",
            "sin_theta",
            "cos_theta",
            "valid_mask",
            "scan_valid_mask",
            "frequency_valid_mask",
            "damping_valid_mask",
            "magnitude_valid_mask",
            "phase_valid_mask",
        ]
    }

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        nb = e - s
        alpha_full = np.zeros((nb, kmax), dtype=np.float64)
        omega_full = np.zeros((nb, kmax), dtype=np.float64)
        rho_full = np.zeros((nb, kmax), dtype=np.float64)
        sin_full = np.zeros((nb, kmax), dtype=np.float64)
        cos_full = np.ones((nb, kmax), dtype=np.float64)
        valid_full = np.zeros((nb, kmax), dtype=bool)
        scan_valid_full = np.zeros((nb, kmax), dtype=bool)
        frequency_valid_full = np.zeros((nb, kmax), dtype=bool)
        damping_valid_full = np.zeros((nb, kmax), dtype=bool)
        magnitude_valid_full = np.zeros((nb, kmax), dtype=bool)
        phase_valid_full = np.zeros((nb, kmax), dtype=bool)

        ch_batch = np.asarray(ch_all[s:e], dtype=np.int64)
        exc_batch = np.asarray(exc_all[s:e], dtype=np.int64)
        ch_invalid = (ch_batch < 0) | (ch_batch >= ch_limit)
        exc_invalid = (exc_batch < 0) | (exc_batch >= exc_limit)
        valid_input = ~(ch_invalid | exc_invalid)
        if np.any(valid_input):
            local_idx = np.where(valid_input)[0]
            x = torch.tensor(np.stack([H_all[s:e][valid_input], M_all[s:e][valid_input]], axis=1), dtype=torch.float32)
            x_norm = in_norm.transform(x).to(device)
            model_out = model(
                x_norm[:, :1], x_norm[:, 1:],
                torch.tensor(exc_batch[valid_input], dtype=torch.long, device=device),
                torch.tensor(ch_batch[valid_input], dtype=torch.long, device=device),
            )
            if isinstance(model_out, tuple):
                outL, outH = model_out
                out = outL if predict_output == "low" else outH
            else:
                out = model_out
            required = ("alpha", "omega", "rho", "sin_theta", "cos_theta")
            missing = [key for key in required if key not in out]
            if missing:
                available = sorted(out.keys()) if hasattr(out, "keys") else [type(out).__name__]
                raise KeyError(f"Fixed-SF prediction is missing required outputs {missing}; available fields: {available}")

            alpha = np.nan_to_num(out["alpha"].detach().cpu().numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            omega_norm = out["omega"].detach().cpu().numpy().astype(np.float64)
            omega = np.nan_to_num(omega_norm, nan=0.0, posinf=0.0, neginf=0.0) * float(omegaN)
            rho_raw = out["rho"].detach().cpu().numpy().astype(np.float64)
            rho = np.exp(np.clip(np.nan_to_num(rho_raw, nan=-80.0, posinf=80.0, neginf=-80.0), -80.0, 80.0))
            sin_t = out["sin_theta"].detach().cpu().numpy().astype(np.float64)
            cos_t = out["cos_theta"].detach().cpu().numpy().astype(np.float64)
            phase_norm = np.sqrt(sin_t * sin_t + cos_t * cos_t + 1e-12)
            sin_t = np.nan_to_num(sin_t / phase_norm, nan=0.0, posinf=0.0, neginf=0.0)
            cos_t = np.nan_to_num(cos_t / phase_norm, nan=1.0, posinf=1.0, neginf=1.0)
            freq = omega / (2.0 * np.pi)
            damping = -alpha / np.sqrt(np.maximum(alpha * alpha + omega * omega, 1e-12))
            damping_range_mask = _prediction_damping_slot_mask(
                damping, prediction_damping_min, prediction_damping_max
            )
            frequency_valid_mask = np.isfinite(omega) & (omega > 0.0) & (freq > 0.0)
            damping_valid_mask = (
                np.isfinite(alpha) & np.isfinite(omega) & (alpha < 0.0)
                & damping_range_mask
            )
            magnitude_valid_mask = np.isfinite(rho) & (rho > 1e-12)
            phase_valid_mask = np.isfinite(sin_t) & np.isfinite(cos_t)
            if mode_freq_ranges is not None:
                for local_j, ch_idx in enumerate(ch_batch[valid_input]):
                    ch_name = channels[int(ch_idx)] if 0 <= int(ch_idx) < len(channels) else f"C{int(ch_idx):02d}"
                    ranges = mode_freq_ranges.get(ch_name, [None] * kmax)
                    for slot in range(kmax):
                        rg = ranges[slot] if slot < len(ranges) else None
                        frequency_valid_mask[local_j, slot] = bool(
                            rg is not None and frequency_valid_mask[local_j, slot]
                            and float(rg[0]) <= float(freq[local_j, slot]) <= float(rg[1])
                        )
            # Scan files (HF/HG/HA and VF/VG/VA) keep frequency and response
            # amplitude when only the configured damping bounds fail.  PR response
            # files retain the stricter whole-slot mask below.
            scan_valid_mask = (
                frequency_valid_mask & magnitude_valid_mask & phase_valid_mask
                & np.isfinite(alpha) & (alpha < 0.0)
            )
            valid_mask = scan_valid_mask & damping_valid_mask

            alpha_full[local_idx], omega_full[local_idx], rho_full[local_idx] = alpha, omega, rho
            sin_full[local_idx], cos_full[local_idx], valid_full[local_idx] = sin_t, cos_t, valid_mask
            scan_valid_full[local_idx] = scan_valid_mask
            frequency_valid_full[local_idx] = frequency_valid_mask
            damping_valid_full[local_idx] = damping_valid_mask
            magnitude_valid_full[local_idx] = magnitude_valid_mask
            phase_valid_full[local_idx] = phase_valid_mask

        outs_acc["alpha"].append(alpha_full)
        outs_acc["omega"].append(omega_full)
        outs_acc["rho"].append(rho_full)
        outs_acc["sin_theta"].append(sin_full)
        outs_acc["cos_theta"].append(cos_full)
        outs_acc["valid_mask"].append(valid_full.astype(np.float32))
        outs_acc["scan_valid_mask"].append(scan_valid_full.astype(np.float32))
        outs_acc["frequency_valid_mask"].append(frequency_valid_full.astype(np.float32))
        outs_acc["damping_valid_mask"].append(damping_valid_full.astype(np.float32))
        outs_acc["magnitude_valid_mask"].append(magnitude_valid_full.astype(np.float32))
        outs_acc["phase_valid_mask"].append(phase_valid_full.astype(np.float32))

    return {key: np.concatenate(values, axis=0) for key, values in outs_acc.items()}


class ExcitationChannelModelRegistry:
    def __init__(self, version_dir: Path, device: torch.device, channel_schema=None):
        self.version_dir = Path(version_dir)
        self.device = device
        self.inventory = load_model_inventory(self.version_dir)
        self.entries = inventory_index(self.inventory)
        if channel_schema is not None:
            remapped_entries = {}
            definitions = channel_schema.definition_by_name
            excitation_ids = {name: identifier for identifier, name in EXCITATION_NAMES.items()}
            for item in self.entries.values():
                name = str(item.get("channel_name", ""))
                definition = definitions.get(name)
                if definition is None:
                    continue
                if int(item["channel_id"]) != int(definition.channel_id):
                    continue
                if (
                    definition.excitation_position is None
                    and str(item.get("fidelity_mode", "multifidelity"))
                    != "sim_only"
                ):
                    continue
                source_excitation = str(
                    item.get(
                        "excitation_name",
                        EXCITATION_NAMES.get(int(item["excitation_id"]), ""),
                    )
                )
                source_position = source_excitation.split("_", 1)[0]
                phase = source_excitation.rsplit("_", 1)[-1]
                if definition.excitation_position is None:
                    target_excitation_id = int(item["excitation_id"])
                else:
                    if source_position != definition.excitation_position:
                        continue
                    target_excitation_id = excitation_ids.get(
                        "{}_{}".format(definition.excitation_position, phase)
                    )
                    if target_excitation_id is None:
                        continue
                remapped_entries[
                    (int(target_excitation_id), int(definition.channel_id))
                ] = item
            self.entries = remapped_entries
        if not self.entries:
            raise RuntimeError(f"No usable excitation/channel models are listed in {self.version_dir}")
        self._cache = {}
        self._missing_warned = set()

    def get(self, excitation_id: int, channel_id: int):
        key = (int(excitation_id), int(channel_id))
        if key in self._cache:
            return self._cache[key]
        entry = self.entries.get(key)
        if entry is None:
            if key not in self._missing_warned:
                print(
                    f"[WARN] No model for excitation_id={key[0]}, channel_id={key[1]}; "
                    "zero/empty output will be used.",
                    flush=True,
                )
                self._missing_warned.add(key)
            return None
        component_entries = entry.get("components", {})
        bundle = {}
        for component, expected_targets in FDR_COMPONENT_TARGETS.items():
            component_entry = component_entries.get(component)
            if not component_entry:
                raise RuntimeError(
                    f"Inventory entry excitation_id={key[0]} channel_id={key[1]} "
                    f"is missing FDR component {component!r}"
                )
            if tuple(component_entry.get("target_names", ())) != tuple(expected_targets):
                raise RuntimeError(
                    f"Inventory FDR component {component!r} target mismatch: "
                    f"expected={list(expected_targets)}, got={component_entry.get('target_names')}"
                )
            slot_checkpoint_values = component_entry.get("slot_checkpoints")
            if slot_checkpoint_values:
                checkpoint_paths = [
                    self.version_dir / value for value in slot_checkpoint_values
                ]
                checkpoint = load_slot_checkpoint_bundle(checkpoint_paths)
                checkpoint_path = checkpoint_paths[0]
            else:
                checkpoint_path = self.version_dir / component_entry["checkpoint"]
                try:
                    checkpoint = torch.load(
                        checkpoint_path, map_location="cpu", weights_only=True
                    )
                except TypeError:
                    checkpoint = torch.load(checkpoint_path, map_location="cpu")
            input_normalizer_path = self.version_dir / component_entry["normalizer_input"]
            sim_output_path = self.version_dir / component_entry.get(
                "normalizer_output_sim", component_entry["normalizer_output"]
            )
            real_output_value = component_entry.get("normalizer_output_real")
            real_output_path = (
                None if not real_output_value else self.version_dir / real_output_value
            )
            selected_model = build_model_from_checkpoint(
                checkpoint, device=self.device, checkpoint_path=checkpoint_path
            )
            input_normalizer = Normalizer.load(input_normalizer_path)
            sim_output_normalizer = Normalizer.load(sim_output_path)
            real_output_normalizer = (
                None if real_output_path is None else Normalizer.load(real_output_path)
            )
            if len(input_normalizer.mean) != 2 or len(input_normalizer.std) != 2:
                raise RuntimeError(
                    f"{input_normalizer_path} must describe [H, M], got "
                    f"mean={input_normalizer.mean}, std={input_normalizer.std}"
                )
            for normalizer_path, output_normalizer in (
                (sim_output_path, sim_output_normalizer),
                (real_output_path, real_output_normalizer),
            ):
                if output_normalizer is None:
                    continue
                if tuple(output_normalizer.target_names()) != tuple(expected_targets):
                    raise RuntimeError(
                        f"{normalizer_path} target mismatch: expected={list(expected_targets)}, "
                        f"got={output_normalizer.target_names()}"
                    )
            fidelity_mode = str(
                component_entry.get(
                    "fidelity_mode", checkpoint.get("fidelity_mode", "multifidelity")
                )
            )
            prediction_output = str(
                component_entry.get(
                    "prediction_output", checkpoint.get("prediction_output", "high")
                )
            )
            bundle[component] = {
                "model": selected_model,
                "input_normalizer": input_normalizer,
                "output_normalizer_sim": sim_output_normalizer,
                "output_normalizer_real": real_output_normalizer,
                "fidelity_mode": fidelity_mode,
                "prediction_output": prediction_output,
            }
            output_normalizer = (
                real_output_normalizer
                if prediction_output == "high" and real_output_normalizer is not None
                else sim_output_normalizer
            )
            low_confidence = [
                int(item.get("slot_number", index + 1))
                for index, item in enumerate(dict(output_normalizer.support or {}).get("slots", []))
                if bool(item.get("low_confidence", False))
            ]
            if low_confidence and component == "damping":
                print(
                    f"[WARN] excitation_id={key[0]} channel_id={key[1]} damping slots "
                    f"{low_confidence} have fewer than the configured minimum training samples; "
                    "predictions are low-confidence.",
                    flush=True,
                )
        self._cache[key] = bundle
        print(
            f"[MODEL] loaded four FDR models for excitation_id={key[0]} channel_id={key[1]}",
            flush=True,
        )
        return self._cache[key]

    @property
    def kmax(self) -> int:
        bundle = self.get(*min(self.entries))
        return int(bundle["frequency"]["model"].cfg.K_max)


def _parse_optional_float(raw: str) -> Optional[float]:
    text = str(raw).strip().lower()
    if text in {"none", "null", "off"}:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a finite number or 'none', got {raw!r}"
        ) from exc
    if not np.isfinite(value):
        raise argparse.ArgumentTypeError(
            f"expected a finite number or 'none', got {raw!r}"
        )
    return value


def _validate_prediction_damping_bounds(
    damping_min: Optional[float], damping_max: Optional[float]
) -> Tuple[Optional[float], Optional[float]]:
    minimum = None if damping_min is None else float(damping_min)
    maximum = None if damping_max is None else float(damping_max)
    if minimum is not None and not np.isfinite(minimum):
        raise ValueError("prediction_damping_min must be finite or None")
    if maximum is not None and not np.isfinite(maximum):
        raise ValueError("prediction_damping_max must be finite or None")
    if minimum is not None and maximum is not None and maximum < minimum:
        raise ValueError(
            "prediction_damping_max must be greater than or equal to "
            "prediction_damping_min"
        )
    return minimum, maximum


def _prediction_damping_slot_mask(
    damping: np.ndarray,
    damping_min: Optional[float] = DEFAULT_PREDICTION_DAMPING_MIN,
    damping_max: Optional[float] = DEFAULT_PREDICTION_DAMPING_MAX,
) -> np.ndarray:
    """Return the whole-slot mask using damping after display scaling by 200."""
    minimum, maximum = _validate_prediction_damping_bounds(damping_min, damping_max)
    values = 200.0 * np.asarray(damping, dtype=np.float64)
    mask = np.isfinite(values)
    if minimum is not None:
        tolerance = max(1e-8, abs(minimum) * 1e-6)
        mask &= values >= minimum - tolerance
    if maximum is not None:
        tolerance = max(1e-8, abs(maximum) * 1e-6)
        mask &= values <= maximum + tolerance
    return mask


def _bounded_damping_tanh_pull(
    boundary_values: np.ndarray,
    center_values: np.ndarray,
    outside_distance: np.ndarray,
    slope_limit: float,
    min_mach_scale: float = DEFAULT_DAMPING_TANH_MIN_MACH_SCALE,
    damping_floor: float = DEFAULT_DAMPING_PREDICTION_FLOOR,
) -> np.ndarray:
    """Pull an outside-support damping tail toward its mid-Mach prediction.

    The scale is selected per sample so the one-sided slope at the support
    boundary cannot exceed ``slope_limit``.  The pull is applied only by the
    caller to points outside the support; in-support network values stay exact.
    """
    slope_limit = float(slope_limit)
    min_mach_scale = float(min_mach_scale)
    damping_floor = float(damping_floor)
    if not np.isfinite(slope_limit) or slope_limit <= 0.0:
        raise ValueError("damping tanh slope_limit must be finite and positive")
    if not np.isfinite(min_mach_scale) or min_mach_scale <= 0.0:
        raise ValueError("damping tanh min_mach_scale must be finite and positive")
    if not np.isfinite(damping_floor) or damping_floor <= 0.0:
        raise ValueError("damping prediction floor must be finite and positive")

    boundary = np.asarray(boundary_values, dtype=np.float64)
    center = np.asarray(center_values, dtype=np.float64)
    distance = np.maximum(np.asarray(outside_distance, dtype=np.float64), 0.0)
    difference = center - boundary
    mach_scale = np.maximum(np.abs(difference) / slope_limit, min_mach_scale)
    pulled = boundary + difference * np.tanh(distance / mach_scale)
    return np.maximum(pulled, damping_floor)


def _height_conditioned_mach_bounds(slot_support: dict, height_values: np.ndarray):
    """Interpolate per-slot training Mach bounds at supported flight-test heights."""
    heights_query = np.asarray(height_values, dtype=np.float64)
    envelope = sorted(
        list(slot_support.get("training_height_mach_envelope", ())),
        key=lambda item: float(item["height"]),
    )
    if envelope:
        heights = np.asarray([float(item["height"]) for item in envelope])
        minima = np.asarray([float(item["mach_min"]) for item in envelope])
        maxima = np.asarray([float(item["mach_max"]) for item in envelope])
        if len(heights) == 1:
            supported = np.isclose(heights_query, heights[0], rtol=0.0, atol=1e-6)
            return (
                np.full_like(heights_query, minima[0]),
                np.full_like(heights_query, maxima[0]),
                supported,
            )
        supported = (heights_query >= heights[0]) & (heights_query <= heights[-1])
        return (
            np.interp(heights_query, heights, minima),
            np.interp(heights_query, heights, maxima),
            supported,
        )
    required = ("height_min", "height_max", "mach_min", "mach_max")
    if all(key in slot_support for key in required):
        supported = (
            (heights_query >= float(slot_support["height_min"]))
            & (heights_query <= float(slot_support["height_max"]))
        )
        return (
            np.full_like(heights_query, float(slot_support["mach_min"])),
            np.full_like(heights_query, float(slot_support["mach_max"])),
            supported,
        )
    return (
        np.full_like(heights_query, np.nan),
        np.full_like(heights_query, np.nan),
        np.zeros_like(heights_query, dtype=bool),
    )


def _c1_smooth_linear_tail(
    mach_values: np.ndarray,
    boundary_mach: np.ndarray,
    boundary_values: np.ndarray,
    boundary_slopes: np.ndarray,
    target_slopes: np.ndarray,
    transition_mach: float,
    side: int,
) -> np.ndarray:
    """Cubic-Hermite transition followed by a fitted straight-line tail."""
    if side not in (-1, 1):
        raise ValueError("side must be -1 for the lower tail or +1 for the upper tail")
    transition = float(transition_mach)
    if not np.isfinite(transition) or transition <= 0.0:
        raise ValueError("transition_mach must be finite and positive")
    mach = np.asarray(mach_values, dtype=np.float64)
    boundary = np.asarray(boundary_mach, dtype=np.float64)
    value0 = np.asarray(boundary_values, dtype=np.float64)
    slope0 = np.asarray(boundary_slopes, dtype=np.float64)
    slope1 = np.asarray(target_slopes, dtype=np.float64)
    distance = np.maximum(float(side) * (mach - boundary), 0.0)
    outward_slope0 = float(side) * slope0
    outward_slope1 = float(side) * slope1
    value1 = value0 + 0.5 * (outward_slope0 + outward_slope1) * transition
    t = np.clip(distance / transition, 0.0, 1.0)
    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2
    transition_values = (
        h00 * value0
        + h10 * transition * outward_slope0
        + h01 * value1
        + h11 * transition * outward_slope1
    )
    linear_values = value1 + outward_slope1 * (distance - transition)
    return np.where(distance <= transition, transition_values, linear_values)


@torch.no_grad()
def _run_infer_fdr_bundle_batched(
    bundle,
    device: torch.device,
    H_all: np.ndarray,
    M_all: np.ndarray,
    exc_all: np.ndarray,
    ch_all: np.ndarray,
    batch_size: int = 20000,
    mode_freq_ranges: Optional[
        Dict[str, List[Optional[Tuple[float, float]]]]
    ] = None,
    extrapolation_policy: str = "allow",
    predict_output: str = "high",
    damping_tanh_min_mach_scale: float = DEFAULT_DAMPING_TANH_MIN_MACH_SCALE,
    damping_extrapolation_transition_mach: float = DEFAULT_DAMPING_EXTRAPOLATION_TRANSITION_MACH,
    damping_extrapolation_fit_mach: float = DEFAULT_DAMPING_EXTRAPOLATION_FIT_MACH,
    damping_prediction_floor: float = DEFAULT_DAMPING_PREDICTION_FLOOR,
    prediction_damping_min: Optional[float] = DEFAULT_PREDICTION_DAMPING_MIN,
    prediction_damping_max: Optional[float] = DEFAULT_PREDICTION_DAMPING_MAX,
):
    extrapolation_policy = str(extrapolation_policy).lower()
    if extrapolation_policy not in {"smooth_linear", "tanh", "clip", "mask", "allow"}:
        raise ValueError(f"Unsupported extrapolation_policy={extrapolation_policy!r}")
    if (
        not np.isfinite(float(damping_tanh_min_mach_scale))
        or float(damping_tanh_min_mach_scale) <= 0.0
    ):
        raise ValueError("damping_tanh_min_mach_scale must be positive")
    if (
        not np.isfinite(float(damping_extrapolation_transition_mach))
        or float(damping_extrapolation_transition_mach) <= 0.0
    ):
        raise ValueError("damping_extrapolation_transition_mach must be positive")
    if (
        not np.isfinite(float(damping_extrapolation_fit_mach))
        or float(damping_extrapolation_fit_mach) <= 0.0
    ):
        raise ValueError("damping_extrapolation_fit_mach must be positive")
    if (
        not np.isfinite(float(damping_prediction_floor))
        or float(damping_prediction_floor) <= 0.0
    ):
        raise ValueError("damping_prediction_floor must be positive")
    prediction_damping_min, prediction_damping_max = (
        _validate_prediction_damping_bounds(
            prediction_damping_min, prediction_damping_max
        )
    )
    component_outputs = {}
    component_support_masks = {}
    expected_kmax = None
    count = len(H_all)
    for component, target_names in FDR_COMPONENT_TARGETS.items():
        component_bundle = bundle[component]
        model = component_bundle["model"]
        input_normalizer = component_bundle["input_normalizer"]
        selected_output = (
            "low"
            if component_bundle["fidelity_mode"] == "sim_only"
            or component_bundle["prediction_output"] == "low"
            else str(predict_output)
        )
        output_normalizer = (
            component_bundle["output_normalizer_real"]
            if selected_output == "high"
            else component_bundle["output_normalizer_sim"]
        )
        if output_normalizer is None:
            raise RuntimeError(
                f"FDR component {component!r} has no {selected_output} output normalizer"
            )
        kmax = int(model.cfg.K_max)
        if expected_kmax is None:
            expected_kmax = kmax
        elif kmax != expected_kmax:
            raise RuntimeError(
                f"FDR component K_max mismatch: expected={expected_kmax}, "
                f"{component}={kmax}"
            )
        accum = {name: [] for name in target_names}
        support_accum = []
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            h_values = np.asarray(H_all[start:end], dtype=np.float64)
            m_values = np.asarray(M_all[start:end], dtype=np.float64)
            excitation_tensor = torch.tensor(
                exc_all[start:end], dtype=torch.long, device=device
            )
            channel_tensor = torch.tensor(
                ch_all[start:end], dtype=torch.long, device=device
            )
            support_slots = list(dict(output_normalizer.support or {}).get("slots", []))
            support_mask = np.ones((end - start, kmax), dtype=bool)

            def predict_at(h_input, m_input, indices=None):
                hm = torch.tensor(
                    np.stack([h_input, m_input], axis=1), dtype=torch.float32
                )
                hm_norm = input_normalizer.transform(hm).to(device)
                if indices is None:
                    exc_tensor = excitation_tensor
                    ch_tensor = channel_tensor
                else:
                    tensor_indices = torch.as_tensor(
                        indices, dtype=torch.long, device=device
                    )
                    exc_tensor = excitation_tensor.index_select(0, tensor_indices)
                    ch_tensor = channel_tensor.index_select(0, tensor_indices)
                model_output = model(
                    hm_norm[:, :1], hm_norm[:, 1:], exc_tensor, ch_tensor
                )
                if isinstance(model_output, tuple):
                    out_low, out_high = model_output
                    return out_low if selected_output == "low" else out_high
                return model_output

            damping_center_normalized = None
            damping_outside_distance = None
            damping_slope_limits = None
            if (
                extrapolation_policy in {"tanh", "clip"}
                and support_slots
            ):
                normalized_by_name = {
                    name: np.zeros((end - start, kmax), dtype=np.float64)
                    for name in target_names
                }
                if extrapolation_policy == "tanh" and component == "damping":
                    damping_center_normalized = np.zeros(
                        (end - start, kmax), dtype=np.float64
                    )
                    damping_outside_distance = np.zeros(
                        (end - start, kmax), dtype=np.float64
                    )
                    damping_slope_limits = np.zeros(kmax, dtype=np.float64)
                for slot in range(kmax):
                    slot_support = support_slots[slot] if slot < len(support_slots) else {}
                    required = ("height_min", "height_max", "mach_min", "mach_max")
                    if not all(key in slot_support for key in required):
                        support_mask[:, slot] = False
                        continue
                    h_clipped = np.clip(
                        h_values, float(slot_support["height_min"]), float(slot_support["height_max"])
                    )
                    m_clipped = np.clip(
                        m_values, float(slot_support["mach_min"]), float(slot_support["mach_max"])
                    )
                    slot_predicted = predict_at(h_clipped, m_clipped)
                    for name in target_names:
                        normalized_by_name[name][:, slot] = (
                            slot_predicted[name][:, slot].detach().cpu().numpy().astype(np.float64)
                        )
                    if damping_center_normalized is not None:
                        mach_min = float(slot_support["mach_min"])
                        mach_max = float(slot_support["mach_max"])
                        mach_center = 0.5 * (mach_min + mach_max)
                        center_predicted = predict_at(
                            h_clipped, np.full_like(m_values, mach_center)
                        )
                        damping_center_normalized[:, slot] = (
                            center_predicted["damping"][:, slot]
                            .detach().cpu().numpy().astype(np.float64)
                        )
                        damping_outside_distance[:, slot] = np.where(
                            m_values < mach_min,
                            mach_min - m_values,
                            np.where(m_values > mach_max, m_values - mach_max, 0.0),
                        )
                        damping_slope_limits[slot] = max(
                            float(slot_support.get("slope_limit", 0.03)), 1e-8
                        )
                predicted_numpy = normalized_by_name
            else:
                predicted = predict_at(h_values, m_values)
                predicted_numpy = {
                    name: predicted[name].detach().cpu().numpy().astype(np.float64)
                    for name in target_names
                }
                if extrapolation_policy == "mask" and support_slots:
                    for slot in range(kmax):
                        slot_support = support_slots[slot] if slot < len(support_slots) else {}
                        required = ("height_min", "height_max", "mach_min", "mach_max")
                        if not all(key in slot_support for key in required):
                            support_mask[:, slot] = False
                            continue
                        support_mask[:, slot] = (
                            (h_values >= float(slot_support["height_min"]))
                            & (h_values <= float(slot_support["height_max"]))
                            & (m_values >= float(slot_support["mach_min"]))
                            & (m_values <= float(slot_support["mach_max"]))
                        )

            for target_index, name in enumerate(target_names):
                latent = (
                    predicted_numpy[name] * float(output_normalizer.std[target_index])
                    + float(output_normalizer.mean[target_index])
                )
                decoded = output_normalizer.decode_target_numpy(name, latent).astype(np.float64)
                if name == "damping" and damping_center_normalized is not None:
                    center_latent = (
                        damping_center_normalized * float(output_normalizer.std[target_index])
                        + float(output_normalizer.mean[target_index])
                    )
                    center_decoded = output_normalizer.decode_target_numpy(
                        name, center_latent
                    ).astype(np.float64)
                    for slot in range(kmax):
                        outside = damping_outside_distance[:, slot] > 0.0
                        if not np.any(outside):
                            continue
                        pulled = _bounded_damping_tanh_pull(
                            decoded[:, slot],
                            center_decoded[:, slot],
                            damping_outside_distance[:, slot],
                            damping_slope_limits[slot],
                            min_mach_scale=damping_tanh_min_mach_scale,
                            damping_floor=damping_prediction_floor,
                        )
                        decoded[outside, slot] = pulled[outside]
                if (
                    name == "damping"
                    and extrapolation_policy == "smooth_linear"
                    and selected_output == "high"
                    and support_slots
                ):
                    def decoded_slot_at(slot, h_input, m_input, indices):
                        evaluated = predict_at(h_input, m_input, indices=indices)
                        normalized = (
                            evaluated[name][:, slot]
                            .detach().cpu().numpy().astype(np.float64)
                        )
                        evaluated_latent = (
                            normalized * float(output_normalizer.std[target_index])
                            + float(output_normalizer.mean[target_index])
                        )
                        return output_normalizer.decode_target_numpy(
                            name, evaluated_latent
                        ).astype(np.float64)

                    for slot in range(kmax):
                        slot_support = (
                            support_slots[slot] if slot < len(support_slots) else {}
                        )
                        mach_min, mach_max, height_supported = (
                            _height_conditioned_mach_bounds(slot_support, h_values)
                        )
                        finite_bounds = (
                            height_supported
                            & np.isfinite(mach_min)
                            & np.isfinite(mach_max)
                            & (mach_max > mach_min)
                        )
                        for side, boundary_all, outside in (
                            (-1, mach_min, finite_bounds & (m_values < mach_min)),
                            (+1, mach_max, finite_bounds & (m_values > mach_max)),
                        ):
                            indices = np.flatnonzero(outside)
                            if indices.size == 0:
                                continue
                            boundary = boundary_all[indices]
                            interval_width = (mach_max - mach_min)[indices]
                            fit_width = np.minimum(
                                float(damping_extrapolation_fit_mach),
                                0.5 * interval_width,
                            )
                            fit_width = np.maximum(fit_width, 1e-5)
                            local_width = np.maximum(
                                np.minimum(0.25 * fit_width, 0.01), 1e-5
                            )
                            h_selected = h_values[indices]
                            boundary_values = decoded_slot_at(
                                slot, h_selected, boundary, indices
                            )
                            local_values = decoded_slot_at(
                                slot,
                                h_selected,
                                boundary - float(side) * local_width,
                                indices,
                            )
                            boundary_slopes = (
                                (boundary_values - local_values)
                                / (float(side) * local_width)
                            )
                            # Fit the extrapolation slope as a straight line in
                            # the displayed damping scale (damping * 200).  A
                            # positive constant scale does not change linearity,
                            # but doing the fit explicitly in display units keeps
                            # the prediction rule aligned with the generated VG/HG
                            # curves and avoids the old data-derived slope cap.
                            fit_fractions = (0.0, 0.25, 0.5, 0.75, 1.0)
                            fit_mach_points = []
                            fit_display_values = []
                            for fraction in fit_fractions:
                                fit_mach = (
                                    boundary
                                    - float(side) * fit_width * float(fraction)
                                )
                                fit_mach_points.append(fit_mach)
                                if fraction == 0.0:
                                    fit_values = boundary_values
                                else:
                                    fit_values = decoded_slot_at(
                                        slot, h_selected, fit_mach, indices
                                    )
                                fit_display_values.append(200.0 * fit_values)
                            fit_mach_matrix = np.stack(fit_mach_points, axis=1)
                            fit_value_matrix = np.stack(
                                fit_display_values, axis=1
                            )
                            centered_mach = (
                                fit_mach_matrix
                                - np.mean(fit_mach_matrix, axis=1, keepdims=True)
                            )
                            centered_values = (
                                fit_value_matrix
                                - np.mean(fit_value_matrix, axis=1, keepdims=True)
                            )
                            denominator = np.sum(centered_mach**2, axis=1)
                            target_slopes_display = np.divide(
                                np.sum(centered_mach * centered_values, axis=1),
                                denominator,
                                out=np.zeros_like(denominator),
                                where=denominator > 1e-12,
                            )
                            target_slopes = target_slopes_display / 200.0
                            target_slopes = np.where(
                                np.isfinite(target_slopes), target_slopes, 0.0
                            )
                            boundary_slopes = np.where(
                                np.isfinite(boundary_slopes),
                                boundary_slopes,
                                target_slopes,
                            )
                            decoded[indices, slot] = _c1_smooth_linear_tail(
                                m_values[indices],
                                boundary,
                                boundary_values,
                                boundary_slopes,
                                target_slopes,
                                transition_mach=float(
                                    damping_extrapolation_transition_mach
                                ),
                                side=side,
                            )
                accum[name].append(decoded)
            support_accum.append(support_mask)
        for name in target_names:
            component_outputs[name] = np.concatenate(accum[name], axis=0)
        component_support_masks[component] = np.concatenate(support_accum, axis=0)

    freq = np.nan_to_num(component_outputs["freq"], nan=0.0, posinf=0.0, neginf=0.0)
    raw_damping = np.asarray(component_outputs["damping"], dtype=np.float64)
    damping_range_mask = _prediction_damping_slot_mask(
        raw_damping, prediction_damping_min, prediction_damping_max
    )
    damping = np.nan_to_num(raw_damping, nan=0.0, posinf=0.0, neginf=0.0)
    damping = np.maximum(damping, float(damping_prediction_floor))
    rho = np.nan_to_num(component_outputs["magnitude"], nan=0.0, posinf=0.0, neginf=0.0)
    sin_t = np.nan_to_num(component_outputs["sin_theta"], nan=0.0, posinf=0.0, neginf=0.0)
    cos_t = np.nan_to_num(component_outputs["cos_theta"], nan=1.0, posinf=1.0, neginf=1.0)
    phase_norm = np.sqrt(sin_t * sin_t + cos_t * cos_t + 1e-12)
    sin_t = sin_t / phase_norm
    cos_t = cos_t / phase_norm

    omega = 2.0 * np.pi * freq
    alpha = -damping * omega / np.sqrt(np.maximum(1.0 - damping * damping, 1e-12))
    frequency_valid_mask = (
        np.isfinite(freq) & (freq > 0.0) & component_support_masks["frequency"]
    )
    damping_valid_mask = (
        damping_range_mask & component_support_masks["damping"]
    )
    magnitude_valid_mask = (
        np.isfinite(rho) & (rho > 1e-12) & component_support_masks["residue_magnitude"]
    )
    phase_valid_mask = (
        np.isfinite(sin_t) & np.isfinite(cos_t)
        & component_support_masks["residue_phase"]
    )
    if mode_freq_ranges is not None:
        for row_index, channel_id in enumerate(np.asarray(ch_all, dtype=np.int64)):
            ch_name = channels[int(channel_id)] if 0 <= int(channel_id) < len(channels) else f"C{int(channel_id):02d}"
            ranges = mode_freq_ranges.get(ch_name, [None] * int(expected_kmax))
            for slot in range(int(expected_kmax)):
                rg = ranges[slot] if slot < len(ranges) else None
                frequency_valid_mask[row_index, slot] = bool(
                    rg is not None and frequency_valid_mask[row_index, slot]
                    and float(rg[0]) <= float(freq[row_index, slot]) <= float(rg[1])
                )
    scan_valid_mask = frequency_valid_mask & magnitude_valid_mask & phase_valid_mask
    valid_mask = scan_valid_mask & damping_valid_mask
    return {
        "alpha": alpha,
        "omega": omega,
        "rho": rho,
        "sin_theta": sin_t,
        "cos_theta": cos_t,
        "valid_mask": valid_mask.astype(np.float32),
        "scan_valid_mask": scan_valid_mask.astype(np.float32),
        "frequency_valid_mask": frequency_valid_mask.astype(np.float32),
        "damping_valid_mask": damping_valid_mask.astype(np.float32),
        "magnitude_valid_mask": magnitude_valid_mask.astype(np.float32),
        "phase_valid_mask": phase_valid_mask.astype(np.float32),
    }


@torch.no_grad()
def run_infer_batched(
    model,
    in_norm,
    omegaN: float,
    device: torch.device,
    H_all: np.ndarray,
    M_all: np.ndarray,
    exc_all: np.ndarray,
    ch_all: np.ndarray,
    batch_size: int = 20000,
    predict_output: str = "low",
    mode_freq_ranges: Optional[
        Dict[str, List[Optional[Tuple[float, float]]]]
    ] = None,
    extrapolation_policy: str = "allow",
    damping_tanh_min_mach_scale: float = DEFAULT_DAMPING_TANH_MIN_MACH_SCALE,
    damping_extrapolation_transition_mach: float = DEFAULT_DAMPING_EXTRAPOLATION_TRANSITION_MACH,
    damping_extrapolation_fit_mach: float = DEFAULT_DAMPING_EXTRAPOLATION_FIT_MACH,
    damping_prediction_floor: float = DEFAULT_DAMPING_PREDICTION_FLOOR,
    prediction_damping_min: Optional[float] = DEFAULT_PREDICTION_DAMPING_MIN,
    prediction_damping_max: Optional[float] = DEFAULT_PREDICTION_DAMPING_MAX,
):
    prediction_damping_min, prediction_damping_max = (
        _validate_prediction_damping_bounds(
            prediction_damping_min, prediction_damping_max
        )
    )
    if not isinstance(model, ExcitationChannelModelRegistry):
        return _run_infer_single_model_batched(
            model, in_norm, omegaN, device, H_all, M_all, exc_all, ch_all,
            batch_size=batch_size,
            predict_output=predict_output,
            mode_freq_ranges=mode_freq_ranges,
            prediction_damping_min=prediction_damping_min,
            prediction_damping_max=prediction_damping_max,
        )

    registry = model
    count = len(H_all)
    kmax = registry.kmax
    combined = {
        "alpha": np.zeros((count, kmax), dtype=np.float64),
        "omega": np.zeros((count, kmax), dtype=np.float64),
        "rho": np.zeros((count, kmax), dtype=np.float64),
        "sin_theta": np.zeros((count, kmax), dtype=np.float64),
        "cos_theta": np.ones((count, kmax), dtype=np.float64),
        "valid_mask": np.zeros((count, kmax), dtype=np.float32),
        "scan_valid_mask": np.zeros((count, kmax), dtype=np.float32),
        "frequency_valid_mask": np.zeros((count, kmax), dtype=np.float32),
        "damping_valid_mask": np.zeros((count, kmax), dtype=np.float32),
        "magnitude_valid_mask": np.zeros((count, kmax), dtype=np.float32),
        "phase_valid_mask": np.zeros((count, kmax), dtype=np.float32),
    }
    exc_values = np.asarray(exc_all, dtype=np.int64)
    channel_values = np.asarray(ch_all, dtype=np.int64)
    combinations = sorted(set(zip(exc_values.tolist(), channel_values.tolist())))
    for excitation_id, channel_id in combinations:
        selected = (exc_values == excitation_id) & (channel_values == channel_id)
        if (excitation_id, channel_id) not in registry.entries:
            # Each excitation only has models for its applicable response channels.
            # Missing inventory combinations intentionally retain the zero/empty output.
            continue
        bundle = registry.get(excitation_id, channel_id)
        if bundle is None:
            continue
        output = _run_infer_fdr_bundle_batched(
            bundle,
            device,
            np.asarray(H_all)[selected],
            np.asarray(M_all)[selected],
            exc_values[selected],
            channel_values[selected],
            batch_size=batch_size,
            mode_freq_ranges=mode_freq_ranges,
            extrapolation_policy=extrapolation_policy,
            predict_output=predict_output,
            damping_tanh_min_mach_scale=damping_tanh_min_mach_scale,
            damping_extrapolation_transition_mach=damping_extrapolation_transition_mach,
            damping_extrapolation_fit_mach=damping_extrapolation_fit_mach,
            damping_prediction_floor=damping_prediction_floor,
            prediction_damping_min=prediction_damping_min,
            prediction_damping_max=prediction_damping_max,
        )
        for name in combined:
            combined[name][selected] = output[name]
    return combined


def load_response_output_header(header_path: Path) -> List[str]:
    with open(header_path, "r", encoding="utf-8-sig") as f:
        line = f.readline().strip()
    header = [col.strip() for col in line.split(",") if col.strip()]
    if not header:
        raise ValueError(f"表头文件为空: {header_path}")
    return header


def prediction_file_name(prefix: str, entry: TableEntry, model_version: str) -> str:
    return (
        f"{prefix}_PR_{entry.exc_name}_{entry.kind}_{entry.amp_tag}_"
        f"{entry.H_tag}_{entry.M_tag}_{model_version}.dat"
    )


def _path_from_config(cp: configparser.ConfigParser, paths_ini_path: Path, section: str) -> Path:
    key = f"path_{section}".lower()
    try:
        return Path(cp[section][key])
    except KeyError:
        raise KeyError(f"配置文件 {paths_ini_path} 中缺少 [{section}] 部分或 {key} 键") from None


# ============================================================
# 5) 文件写入：RESP / HFHG / VFVG
# ============================================================

def save_response_dat(
    entry: TableEntry,
    Ts: float,
    u: np.ndarray,
    outs_resp: Dict[str, np.ndarray],
    csv_path: Path,
    out_root: Path, 
    model_version: str,
    exc_table: Dict[str, List[ExcSegment]],
    response_output_header: List[str],
    exist_thresh: float = 0.5,
    peak_win_sec: float = 1,
    use_freq_filter: bool = True,
):
    """
    保存响应文件：一个 entry 一个文件

    输出列：
      HH, MM, SS, MS, <34个通道预测>
    其中通道表头使用全局 channels 列表中的 34 个字符串；分隔符为逗号。
    """
    resp_dir = out_root / "PR_XGD"
    resp_dir.mkdir(parents=True, exist_ok=True)
    resp_result_dir = out_root / "RESULT_PR_XGD"
    resp_result_dir.mkdir(parents=True, exist_ok=True)
    # resp_error_dir = out_root / "ERROR_PR_XGD"
    # result_cg_dir = out_root.parents[2] / "RESULT_CG"

    C_full = len(channels)

    N = u.shape[0]

    # 生成从 0 开始的时分秒毫秒（基于采样间隔 Ts）
    t_ms = np.round(np.arange(N, dtype=np.float64) * Ts * 1000.0).astype(np.int64)
    HH = (t_ms // 3600000).astype(np.int64)
    MM = ((t_ms % 3600000) // 60000).astype(np.int64)
    SS = ((t_ms % 60000) // 1000).astype(np.int64)
    MS = (t_ms % 1000).astype(np.int64)

    # 频率范围表（csv）：用于按通道频段筛选模态
    # Frequency filtering has already been applied per original slot in run_infer_batched.

    Y_hat = np.zeros((N, C_full), dtype=np.float64)
    for j in range(C_full):
        # 先按存在性筛选
        Y_hat[:, j], _, _ = _build_yhat_and_slot_strings(
            outs_resp["alpha"][j], outs_resp["omega"][j], outs_resp["rho"][j],
            outs_resp["sin_theta"][j], outs_resp["cos_theta"][j],
            outs_resp["valid_mask"][j], channels[j], csv_path, u, Ts,
            exist_thresh=exist_thresh, use_freq_filter=use_freq_filter,
        )
        # 按通道频率范围(csv)筛选：每个频段最多取 1 个（rho 最大）

    fname = f"PR_{entry.exc_name}_{entry.kind}_{entry.amp_tag}_{entry.H_tag}_{entry.M_tag}_{model_version}.dat"
    fpath = resp_dir / fname

    header_cols = response_output_header
    header = ",".join(header_cols)

    data = np.empty((N, len(header_cols)), dtype=object)
    data[:, :] = 0.0

    col_index = {name: idx for idx, name in enumerate(header_cols)}
    time_idx = col_index.get("TIME")
    if time_idx is not None:
        data[:, time_idx] = [
            f"{hh:02d}:{mm:02d}:{ss:02d}:{ms:03d}"
            for hh, mm, ss, ms in zip(HH, MM, SS, MS)
        ]
    else:
        for name, values in (("HH", HH), ("MM", MM), ("SS", SS), ("MS", MS)):
            idx = col_index.get(name)
            if idx is not None:
                data[:, idx] = values

    for ch_idx, ch_name in enumerate(channels):
        target_idx = col_index.get(ch_name)
        if target_idx is not None:
            data[:, target_idx] = Y_hat[:, ch_idx]

    fmt = ["%s" if col == "TIME" else "%.10e" for col in header_cols]
    np.savetxt(fpath, data, fmt=fmt, delimiter=",", header=header, comments="")

    # 同步输出：用于生成该响应的频率/阻尼/峰峰值参数（按激励方式选择通道）
    # 每行：ch,freq1,damp1,pp1,freq2,damp2,pp2...
    chs = channels_for_exc_plot(entry.exc_id)
    if chs.size == 0:
        chs = np.arange(C_full, dtype=int)

    fd_fname = f"RESULT_PR_{entry.exc_name}_{entry.kind}_{entry.amp_tag}_{entry.H_tag}_{entry.M_tag}_{model_version}.dat"
    fd_path = resp_result_dir / fd_fname
    fd_path.parent.mkdir(parents=True, exist_ok=True)

    fd_lines = ["ch,freq1,damp1,pp1,freq2,damp2,pp2,freq3,damp3,pp3\n"]
    for ch in chs:
        ch_idx = int(ch)
        ch_name = channels[ch_idx]

        _, freq_slots, damp_slots = _build_yhat_and_slot_strings(
            outs_resp["alpha"][ch_idx], outs_resp["omega"][ch_idx], outs_resp["rho"][ch_idx],
            outs_resp["sin_theta"][ch_idx], outs_resp["cos_theta"][ch_idx],
            outs_resp["valid_mask"][ch_idx], ch_name, csv_path, u, Ts,
            exist_thresh=exist_thresh, use_freq_filter=use_freq_filter,
            frequency_valid_mask_row=outs_resp["valid_mask"][ch_idx],
            damping_valid_mask_row=outs_resp["valid_mask"][ch_idx],
        )
        if not any(freq_slots):
            fd_lines.append(f"{ch_name}," + ",".join([""] * 9) + "\n")
            continue

        # 按通道频率范围(csv)筛选：每个频段最多取 1 个（rho 最大），并按 csv 列索引占位输出

        # 交替写入 freq,damp,pp（3个槽位 -> 9列；空槽位用逗号占位）
        segs = exc_table.get(entry.kind, [])
        seg_list = build_exc_seg_list(segs)

        tail = []
        for i in range(3):
            f_str = freq_slots[i] if i < len(freq_slots) else ""
            d_str = damp_slots[i] if i < len(damp_slots) else ""

            pp_str = ""
            if f_str != "":
                try:
                    f_hz = float(f_str)
                    pp_str = calc_pp_for_freq(
                        y=Y_hat[:, ch_idx],
                        f_hz=f_hz,
                        Ts=Ts,
                        seg_list=seg_list,
                        peak_win_sec=peak_win_sec,
                    )
                except Exception:
                    pp_str = ""

            tail.append(f_str)
            tail.append(d_str)
            tail.append(pp_str)

        fd_lines.append(f"{ch_name}," + ",".join(tail) + "\n")

    with open(fd_path, "w", encoding="utf-8") as f:
        f.writelines(fd_lines)

    # error_fname = f"ERROR_PR_{entry.exc_name}_{entry.kind}_{entry.amp_tag}_{entry.H_tag}_{entry.M_tag}_{model_version}.dat"
    # error_path = resp_error_dir / error_fname
    # error_path.parent.mkdir(parents=True, exist_ok=True)
    # calc_relative_error(fd_path, result_cg_dir, error_path)




def _build_yhat_and_slot_strings(
    alpha_row: np.ndarray,
    omega_row: np.ndarray,
    rho_row: np.ndarray,
    sin_row: np.ndarray,
    cos_row: np.ndarray,
    valid_mask_row: np.ndarray,
    ch_name: str,
    csv_path: Path,
    u: np.ndarray,
    Ts: float,
    exist_thresh: float = 0.5,
    use_freq_filter: bool = True,
    frequency_valid_mask_row: Optional[np.ndarray] = None,
    damping_valid_mask_row: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """对单个扫描点/单个通道：
    1) 按存在性与频段范围筛选槽位；
    2) 重构该通道时域响应 y_hat；
    3) 返回 y_hat、freq_slots、damp_slots。
    """
    kmax = len(alpha_row)
    y_hat = np.zeros((u.shape[0],), dtype=np.float64)
    freq_slots = [""] * kmax
    damp_slots = [""] * kmax
    selected_alpha, selected_omega, selected_rho, selected_theta = [], [], [], []
    if frequency_valid_mask_row is None:
        frequency_valid_mask_row = valid_mask_row
    if damping_valid_mask_row is None:
        damping_valid_mask_row = valid_mask_row

    for slot in range(kmax):
        alpha = float(alpha_row[slot])
        omega = float(omega_row[slot])
        rho = float(rho_row[slot])
        theta = float(np.arctan2(sin_row[slot], cos_row[slot]))
        denominator = float(np.hypot(alpha, omega))
        if bool(frequency_valid_mask_row[slot] > exist_thresh) and np.isfinite(omega) and omega > 0.0:
            freq_slots[slot] = f"{omega / (2.0 * np.pi):.2f}"
        if (
            bool(damping_valid_mask_row[slot] > exist_thresh)
            and np.isfinite(alpha) and np.isfinite(omega) and denominator > 0.0
        ):
            damp_slots[slot] = f"{(-alpha / denominator) * 200.0:.6f}"
        if not bool(valid_mask_row[slot] > exist_thresh):
            continue
        if not np.all(np.isfinite([alpha, omega, rho, theta])) or denominator <= 0.0:
            continue
        selected_alpha.append(alpha)
        selected_omega.append(omega)
        selected_rho.append(rho)
        selected_theta.append(theta)

    if not selected_alpha:
        return y_hat, freq_slots, damp_slots

    B, A = build_BA_from_residues(
        np.asarray(selected_alpha),
        np.asarray(selected_omega),
        np.asarray(selected_rho),
        np.asarray(selected_theta),
        Ts,
    )
    y_hat = lfilter(B, A, u)
    return y_hat, freq_slots, damp_slots

def save_HF_HG_for_entry(
    entry: TableEntry,
    H_axis: np.ndarray,
    outs_hscan: Dict[str, np.ndarray],
    csv_path: Path,
    hf_dir: Path,
    hg_dir: Path,
    ha_dir: Path,
    model_version: str,
    Ts: float,
    exc_table: Dict[str, List[ExcSegment]],
    u: np.ndarray,
    exist_thresh: float = 0.5,
    peak_win_sec: float = 1,
    use_freq_filter: bool = True,
):
    """
    文件每行：H_km, M, ch, freqs... 或 damping...
    """
    hf_dir.mkdir(parents=True, exist_ok=True)
    hg_dir.mkdir(parents=True, exist_ok=True)
    ha_dir.mkdir(parents=True, exist_ok=True)

    chs = channels_for_exc_plot(entry.exc_id)
    if chs.size == 0:
        return

    alpha = outs_hscan["alpha"]   # (n_case,S)
    omega = outs_hscan["omega"]
    rho = outs_hscan["rho"]
    valid_mask = outs_hscan["valid_mask"]

    hf_path = hf_dir / prediction_file_name("HF", entry, model_version)
    hg_path = hg_dir / prediction_file_name("HG", entry, model_version)
    ha_path = ha_dir / prediction_file_name("HA", entry, model_version)

    hf_lines = ["H,M,响应,wn_1,wn_2,wn_3\n"]
    hg_lines = ["H,M,响应,zeta_1,zeta_2,zeta_3\n"]
    ha_lines = ["H,M,响应,t_val_1,t_val_2,t_val_3\n"]

    nC = len(chs)

    segs = exc_table.get(entry.kind, [])
    seg_list = build_exc_seg_list(segs)

    for iH, H in enumerate(H_axis):
        for iC, ch in enumerate(chs):
            row = iH * nC + iC
            ch_idx = int(ch)
            ch_name = channels[ch_idx] if 0 <= ch_idx < len(channels) else f"C{ch_idx:02d}"

            y_hat, freq_slots, damp_slots = _build_yhat_and_slot_strings(
                alpha_row=alpha[row],
                omega_row=omega[row],
                rho_row=rho[row],
                sin_row=outs_hscan["sin_theta"][row],
                cos_row=outs_hscan["cos_theta"][row],
                valid_mask_row=outs_hscan.get("scan_valid_mask", valid_mask)[row],
                ch_name=ch_name,
                csv_path=csv_path,
                u=u,
                Ts=Ts,
                exist_thresh=exist_thresh,
                use_freq_filter=use_freq_filter,
                frequency_valid_mask_row=outs_hscan.get("frequency_valid_mask", valid_mask)[row],
                damping_valid_mask_row=outs_hscan.get("damping_valid_mask", valid_mask)[row],
            )

            pp_slots = ["", "", ""]
            for i in range(3):
                f_str = freq_slots[i]
                if f_str == "":
                    continue
                try:
                    f_hz = float(f_str)
                    pp_slots[i] = calc_pp_for_freq(
                        y=y_hat,
                        f_hz=f_hz,
                        Ts=Ts,
                        seg_list=seg_list,
                        peak_win_sec=peak_win_sec,
                    )
                except Exception:
                    pp_slots[i] = ""

            hf_lines.append(f"{H:.2f},{entry.M:.2f},{ch_name}," + ",".join(freq_slots) + "\n")
            hg_lines.append(f"{H:.2f},{entry.M:.2f},{ch_name}," + ",".join(damp_slots) + "\n")
            ha_lines.append(f"{H:.2f},{entry.M:.2f},{ch_name}," + ",".join(pp_slots) + "\n")


    with open(hf_path, "w", encoding="utf-8") as f:
        f.writelines(hf_lines)
    with open(hg_path, "w", encoding="utf-8") as f:
        f.writelines(hg_lines)
    with open(ha_path, "w", encoding="utf-8") as f:
        f.writelines(ha_lines)


def save_VF_VG_for_entry(
    entry: TableEntry,
    M_axis: np.ndarray,
    outs_mscan: Dict[str, np.ndarray],
    csv_path: Path,
    vf_dir: Path,
    vg_dir: Path,
    va_dir: Path,
    model_version: str,
    Ts: float,
    exc_table: Dict[str, List[ExcSegment]],
    u: np.ndarray,
    exist_thresh: float = 0.5,
    peak_win_sec: float = 1,
    use_freq_filter: bool = True,
):
    """
    固定 H=entry.H_km 扫 M_axis；通道 = channels_for_exc_plot(entry.exc_id)
    文件每行：H_km, M, ch, freqs... 或 damping...
    其中 ch 使用 channels 列表中对应下标的字符串；分隔符为逗号；表头不带 '#'
    """
    vf_dir.mkdir(parents=True, exist_ok=True)
    vg_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)

    chs = channels_for_exc_plot(entry.exc_id)
    if chs.size == 0:
        return

    alpha = outs_mscan["alpha"]
    omega = outs_mscan["omega"]
    rho = outs_mscan["rho"]
    valid_mask = outs_mscan["valid_mask"]

    vf_path = vf_dir / prediction_file_name("VF", entry, model_version)
    vg_path = vg_dir / prediction_file_name("VG", entry, model_version)
    va_path = va_dir / prediction_file_name("VA", entry, model_version)

    vf_lines = ["H,M,响应,wn_1,wn_2,wn_3\n"]
    vg_lines = ["H,M,响应,zeta_1,zeta_2,zeta_3\n"]
    va_lines = ["H,M,响应,t_val_1,t_val_2,t_val_3\n"]

    nC = len(chs)

    segs = exc_table.get(entry.kind, [])
    seg_list = build_exc_seg_list(segs)

    for iM, M in enumerate(M_axis):
        for iC, ch in enumerate(chs):
            row = iM * nC + iC
            ch_idx = int(ch)
            ch_name = channels[ch_idx] if 0 <= ch_idx < len(channels) else f"C{ch_idx:02d}"

            y_hat, freq_slots, damp_slots = _build_yhat_and_slot_strings(
                alpha_row=alpha[row],
                omega_row=omega[row],
                rho_row=rho[row],
                sin_row=outs_mscan["sin_theta"][row],
                cos_row=outs_mscan["cos_theta"][row],
                valid_mask_row=outs_mscan.get("scan_valid_mask", valid_mask)[row],
                ch_name=ch_name,
                csv_path=csv_path,
                u=u,
                Ts=Ts,
                exist_thresh=exist_thresh,
                use_freq_filter=use_freq_filter,
                frequency_valid_mask_row=outs_mscan.get("frequency_valid_mask", valid_mask)[row],
                damping_valid_mask_row=outs_mscan.get("damping_valid_mask", valid_mask)[row],
            )

            pp_slots = ["", "", ""]
            for i in range(3):
                f_str = freq_slots[i]
                if f_str == "":
                    continue
                try:
                    f_hz = float(f_str)
                    pp_slots[i] = calc_pp_for_freq(
                        y=y_hat,
                        f_hz=f_hz,
                        Ts=Ts,
                        seg_list=seg_list,
                        peak_win_sec=peak_win_sec,
                    )
                except Exception:
                    pp_slots[i] = ""

            vf_lines.append(f"{entry.H_km:.2f},{M:.2f},{ch_name}," + ",".join(freq_slots) + "\n")
            vg_lines.append(f"{entry.H_km:.2f},{M:.2f},{ch_name}," + ",".join(damp_slots) + "\n")
            va_lines.append(f"{entry.H_km:.2f},{M:.2f},{ch_name}," + ",".join(pp_slots) + "\n")


    with open(vf_path, "w", encoding="utf-8") as f:
        f.writelines(vf_lines)
    with open(vg_path, "w", encoding="utf-8") as f:
        f.writelines(vg_lines)
    with open(va_path, "w", encoding="utf-8") as f:
        f.writelines(va_lines)

def main(argv: Optional[List[str]] = None) -> int:
    base_dir = get_exe_dir()
    user_input_path, runtime_args = split_user_input_arg(argv, base_dir)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        "--ckpt_path",
        dest="model_path",
        type=str,
        default=None,
        help="Optional excitation/channel model-version directory. Defaults to MX_XGD/model_version.",
    )
    parser.add_argument(
        "--predict_output",
        choices=["high", "low"],
        default="high",
        help="Use real-corrected high output by default, or inspect the sim low output.",
    )
    parser.add_argument(
        "--use_freq_filter",
        action=BooleanOptionalAction,
        default=False,
        help="Apply per-channel/per-slot frequency ranges when explicitly enabled; direct valid model outputs are the default.",
    )
    parser.add_argument(
        "--extrapolation_policy",
        choices=["smooth_linear", "tanh", "clip", "mask", "allow"],
        default="allow",
        help=(
            "Handle points outside each modal slot's support: allow directly "
            "uses every component network prediction (default). smooth_linear "
            "keeps in-range damping unchanged, joins it with a C1-smooth cubic "
            "transition, then uses a straight-line fitted tail. tanh, clip, and "
            "mask retain their legacy behavior."
        ),
    )
    parser.add_argument(
        "--damping_tanh_min_mach_scale",
        type=float,
        default=DEFAULT_DAMPING_TANH_MIN_MACH_SCALE,
        help="Minimum Mach-number scale for bounded damping tanh extrapolation.",
    )
    parser.add_argument(
        "--damping_extrapolation_transition_mach",
        type=float,
        default=DEFAULT_DAMPING_EXTRAPOLATION_TRANSITION_MACH,
        help=(
            "Mach width of the C1-smooth damping transition from the network "
            "boundary slope to the fitted straight-tail slope (default: 0.05)."
        ),
    )
    parser.add_argument(
        "--damping_extrapolation_fit_mach",
        type=float,
        default=DEFAULT_DAMPING_EXTRAPOLATION_FIT_MACH,
        help=(
            "In-support Mach width used to fit the damping*200 straight-tail "
            "slope (default: 0.05)."
        ),
    )
    parser.add_argument(
        "--damping_prediction_floor",
        type=float,
        default=DEFAULT_DAMPING_PREDICTION_FLOOR,
        help="Small positive numerical floor applied to predicted damping ratios.",
    )
    parser.add_argument(
        "--prediction_damping_min",
        type=_parse_optional_float,
        default=DEFAULT_PREDICTION_DAMPING_MIN,
        help=(
            "Reject an entire predicted modal slot when damping*200 is below "
            "this value (default: 2). Use 'none' to disable."
        ),
    )
    parser.add_argument(
        "--prediction_damping_max",
        type=_parse_optional_float,
        default=DEFAULT_PREDICTION_DAMPING_MAX,
        help=(
            "Reject an entire predicted modal slot when damping*200 is above "
            "this value (default: no upper limit)."
        ),
    )
    args, _unknown = parser.parse_known_args(runtime_args)
    args.prediction_damping_min, args.prediction_damping_max = (
        _validate_prediction_damping_bounds(
            args.prediction_damping_min, args.prediction_damping_max
        )
    )

    fs = 512
    Ts = 1.0 / fs
    omegaN = np.pi * fs
    exist_thresh = 0.2

    csv_path = base_dir / "mode_freq_range.csv"
    if args.use_freq_filter and not csv_path.exists():
        raise FileNotFoundError(f"Fixed-SF prediction requires mode frequency ranges: {csv_path}")
    with open(user_input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if len(lines) < 4:
        raise ValueError("user_input.dat 至少需要 4 行：路径配置ini、模型版本、任务单文件名、输出文件夹名")

    # 拿到路径ini的路径
    paths_ini_path = Path(lines[0].strip()).expanduser()
    cp = configparser.ConfigParser()
    cp.read(paths_ini_path, encoding="utf-8")
    # 拿到模型版本
    model_version = lines[1].strip()
    # 拿到任务单名字
    task_ini = lines[2].strip()
    output_folder = lines[3].strip()

    # ===== 模型文件路径 =====
    model_dir = _path_from_config(cp, paths_ini_path, "MX_XGD")

    version_dir = model_dir / model_version
    if args.model_path:
        version_dir = Path(args.model_path).expanduser()
        if version_dir.is_file():
            raise ValueError(
                "--model_path must point to an excitation/channel model-version directory, "
                "not a single checkpoint file"
            )
    channel_detail_path = channel_detail_path_from_ini(paths_ini_path)
    saved_schema_path = version_dir / "channel_schema.json"
    inventory_preview = load_model_inventory(version_dir)
    model_channel_names = [
        str(item.get("channel_name", ""))
        for item in inventory_preview.get("models", [])
        if str(item.get("channel_name", ""))
    ]
    if saved_schema_path.is_file():
        model_channel_names.extend(
            load_saved_channel_schema(saved_schema_path).channel_names
        )
    channel_schema = load_channel_schema(
        channel_detail_path,
        model_channel_names,
    )
    configure_channel_names(channel_schema.channel_names)
    global channels
    channels = list(channel_schema.channel_names)
    response_output_header = list(channel_schema.output_headers)

    signaltype_dir = _path_from_config(cp, paths_ini_path, "SignalType")
    exc_table_xlsx = signaltype_dir / "signal_type.xlsx"

    # ==== 任务单路径 =====
    task_dir = _path_from_config(cp, paths_ini_path, "Task")
    task_ini_path = task_dir / task_ini

    pr_dir = _path_from_config(cp, paths_ini_path, "PR_XGD")

    # 输出：预测响应
    out_root = pr_dir / output_folder

    # 输出：VF/VG/HF/HG 分别走路径 ini 里对应目录（若缺失则回退到 out_root/hfg 或 out_root/vfg）
    vf_dir = out_root / "VF_PR_XGD"
    vg_dir = out_root / "VG_PR_XGD"
    hf_dir = out_root / "HF_PR_XGD"
    hg_dir = out_root / "HG_PR_XGD"
    ha_dir = out_root / "HA_PR_XGD"
    va_dir = out_root / "VA_PR_XGD"

    # ===== mesh 轴范围（用于 H-scan / M-scan）=====
    H_min, H_max, dH = 1.00, 12.00, 0.1
    M_min, M_max, dM = 0.30, 2.00, 0.01
    H_axis = np.arange(H_min, H_max + 1e-12, dH, dtype=np.float32)
    M_axis = np.arange(M_min, M_max + 1e-12, dM, dtype=np.float32)

    # ===== 你必须补全这个映射：exc_name -> exc_id(0..5) =====
    # 例子里你说：FXD_FDC 对应激励方式1（这里我先写成 0，你自己改成正确的）
    EXC_NAME_TO_ID = {
        "FXD_FDC": 0,
        "FXD_DC":  1,
        "PW_FDC":  2,
        "PW_DC":   3,
        "JFY_FDC": 4,
        "JFY_DC":  5,
    }

    # ===== 加载模型 =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==> Loading excitation/channel model inventory: {version_dir}")
    print(f"==> Prediction output: {args.predict_output}")
    model = ExcitationChannelModelRegistry(version_dir, device, channel_schema)
    global channel_ids_by_excitation
    channel_ids_by_excitation = {
        excitation_id: tuple(
            sorted(
                channel_id
                for candidate_excitation, channel_id in model.entries
                if candidate_excitation == excitation_id
            )
        )
        for excitation_id in EXCITATION_NAMES
    }
    in_norm = None
    mode_freq_ranges = _load_channel_freq_ranges(csv_path) if args.use_freq_filter else None
    print(f"==> Frequency range filter enabled: {args.use_freq_filter}", flush=True)
    print(f"==> Extrapolation policy: {args.extrapolation_policy}", flush=True)
    print(
        "==> Prediction damping slot filter (after x200): "
        f"min={args.prediction_damping_min}, max={args.prediction_damping_max}",
        flush=True,
    )
    if args.extrapolation_policy == "tanh":
        print(
            "==> Damping tanh extrapolation: "
            f"min_mach_scale={args.damping_tanh_min_mach_scale:g}, "
            f"floor={args.damping_prediction_floor:g}",
            flush=True,
        )
    if args.extrapolation_policy == "smooth_linear":
        print(
            "==> Damping*200 C1 smooth straight-line extrapolation: "
            f"transition_mach={args.damping_extrapolation_transition_mach:g}, "
            f"fit_mach={args.damping_extrapolation_fit_mach:g}",
            flush=True,
        )

    # ===== 读取 ini → entries =====
    sortie_num, entries = load_task_from_ini(task_ini_path, EXC_NAME_TO_ID)
    print(f"Sortie Num = {sortie_num}, entries = {len(entries)}")

    # ===== 激励表 =====
    exc_table = load_excitation_table(exc_table_xlsx)
    exc_kinds = sorted(exc_table.keys())
    print(f"Signal type file = {exc_table_xlsx}")
    print(f"Signal type kinds = {exc_kinds}")
    missing_kinds = sorted({entry.kind for entry in entries if entry.kind not in exc_table})
    if missing_kinds:
        raise KeyError(
            f"任务单中的激励种类不在激励表中: {missing_kinds}; "
            f"激励表文件: {exc_table_xlsx}; 已读取种类: {exc_kinds}"
        )

    date = datetime.now().strftime("%Y%m%d")

    # ========================================================
    # 核心循环：每条 Data 做三类输出
    # ========================================================
    for entry in entries:
        print(f"[{entry.key}] {entry.raw}  -> exc_id={entry.exc_id}, kind={entry.kind}, amp={entry.amp}")

        # ---------- A) RESP：固定 (H,M,exc) 预测 34 通道响应 ----------
        # 1) 网络推理（34通道）
        C_full = len(channels)
        H_all = np.full((C_full,), entry.H_km, dtype=np.float32)
        M_all = np.full((C_full,), entry.M, dtype=np.float32)
        exc_all = np.full((C_full,), entry.exc_id, dtype=np.int64)
        ch_all = np.arange(C_full, dtype=np.int64)

        outs_resp = run_infer_batched(
            model=model, in_norm=in_norm, omegaN=omegaN, device=device,
            H_all=H_all, M_all=M_all, exc_all=exc_all, ch_all=ch_all,
            batch_size=4096,
            predict_output=args.predict_output,
            mode_freq_ranges=mode_freq_ranges,
            extrapolation_policy=args.extrapolation_policy,
            damping_tanh_min_mach_scale=args.damping_tanh_min_mach_scale,
            damping_extrapolation_transition_mach=args.damping_extrapolation_transition_mach,
            damping_extrapolation_fit_mach=args.damping_extrapolation_fit_mach,
            damping_prediction_floor=args.damping_prediction_floor,
            prediction_damping_min=args.prediction_damping_min,
            prediction_damping_max=args.prediction_damping_max,
        )

        # 2) 生成激励 u(t)
        u = build_u_from_kind(entry.kind, entry.amp, fs, exc_table)
        if u.size == 0:
            print(f"  [WARN] u(t) 长度为 0，跳过 RESP 保存：{entry.raw}")
        else:
            save_response_dat(
                entry, Ts, u, outs_resp, csv_path, out_root, model_version,
                exc_table, response_output_header, exist_thresh,
                use_freq_filter=args.use_freq_filter,
            )

        # ---------- B) HF/HG：固定 M 扫 H_axis（裁剪通道） ----------
        chs_plot = np.asarray(
            sorted(
                channel_id
                for excitation_id, channel_id in model.entries
                if excitation_id == entry.exc_id
            ),
            dtype=np.int64,
        )
        if chs_plot.size > 0:
            nH = len(H_axis)
            nC = len(chs_plot)
            Hs = np.repeat(H_axis, nC).astype(np.float32)
            Ms = np.full((nH * nC,), entry.M, dtype=np.float32)
            excs = np.full((nH * nC,), entry.exc_id, dtype=np.int64)
            chs = np.tile(chs_plot, nH).astype(np.int64)

            outs_hscan = run_infer_batched(
                model=model, in_norm=in_norm, omegaN=omegaN, device=device,
                H_all=Hs, M_all=Ms, exc_all=excs, ch_all=chs,
                batch_size=20000,
                predict_output=args.predict_output,
                mode_freq_ranges=mode_freq_ranges,
                extrapolation_policy=args.extrapolation_policy,
                damping_tanh_min_mach_scale=args.damping_tanh_min_mach_scale,
                damping_extrapolation_transition_mach=args.damping_extrapolation_transition_mach,
                damping_extrapolation_fit_mach=args.damping_extrapolation_fit_mach,
                damping_prediction_floor=args.damping_prediction_floor,
                prediction_damping_min=args.prediction_damping_min,
                prediction_damping_max=args.prediction_damping_max,
            )
            save_HF_HG_for_entry(
                entry, H_axis, outs_hscan, csv_path,
                hf_dir, hg_dir, ha_dir, model_version,
                Ts, exc_table, u, exist_thresh,
                use_freq_filter=args.use_freq_filter,
            )
        else:
            print(f"  [WARN] exc_id={entry.exc_id} 无 plot 通道，跳过 HF/HG")

        # ---------- C) VF/VG：固定 H 扫 M_axis（裁剪通道） ----------
        if chs_plot.size > 0:
            nM = len(M_axis)
            nC = len(chs_plot)
            Ms = np.repeat(M_axis, nC).astype(np.float32)
            Hs = np.full((nM * nC,), entry.H_km, dtype=np.float32)
            excs = np.full((nM * nC,), entry.exc_id, dtype=np.int64)
            chs = np.tile(chs_plot, nM).astype(np.int64)

            outs_mscan = run_infer_batched(
                model=model, in_norm=in_norm, omegaN=omegaN, device=device,
                H_all=Hs, M_all=Ms, exc_all=excs, ch_all=chs,
                batch_size=20000,
                predict_output=args.predict_output,
                mode_freq_ranges=mode_freq_ranges,
                extrapolation_policy=args.extrapolation_policy,
                damping_tanh_min_mach_scale=args.damping_tanh_min_mach_scale,
                damping_extrapolation_transition_mach=args.damping_extrapolation_transition_mach,
                damping_extrapolation_fit_mach=args.damping_extrapolation_fit_mach,
                damping_prediction_floor=args.damping_prediction_floor,
                prediction_damping_min=args.prediction_damping_min,
                prediction_damping_max=args.prediction_damping_max,
            )
            save_VF_VG_for_entry(
                entry, M_axis, outs_mscan, csv_path,
                vf_dir, vg_dir, va_dir, model_version,
                Ts, exc_table, u, exist_thresh,
                use_freq_filter=args.use_freq_filter,
            )
        else:
            print(f"  [WARN] exc_id={entry.exc_id} 无 plot 通道，跳过 VF/VG")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_executable(main, "predict", get_exe_dir()))
