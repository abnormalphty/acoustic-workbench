"""Analytical references, study scenarios and frequency-response metrics."""

from copy import deepcopy
from math import floor, sqrt

import numpy as np
from scipy.signal import find_peaks

from config import SCAN_AXES, SCAN_SCALARS, WALL_NAMES, air_properties, validate_config

REFERENCE_PRESSURE = 20e-6


def analytical_modes(cfg, start, stop):
    c, _ = air_properties(cfg)
    sizes = np.array(cfg["room"]["size"])
    # Avoid unbounded enumeration for very large rooms. The limit is exposed in the result.
    limits = np.floor(2 * stop * sizes / c)
    capped = bool(np.any(limits > 45))
    room = []
    for l in range(int(min(limits[0], 45)) + 1):
        for m in range(int(min(limits[1], 45)) + 1):
            for n in range(int(min(limits[2], 45)) + 1):
                frequency = c / 2 * sqrt((l / sizes[0]) ** 2 + (m / sizes[1]) ** 2 + (n / sizes[2]) ** 2)
                if start <= frequency <= stop and frequency > 0:
                    room.append({"frequency": frequency, "label": f"室 ({l},{m},{n})", "order": [l, m, n]})
    room.sort(key=lambda item: item["frequency"])

    tube_modes = []
    tube = cfg["tube"]
    kinds = [tube["start_bc"]["kind"], tube["end_bc"]["kind"]]
    if tube["enabled"] and all(kind in ("rigid", "open") for kind in kinds):
        openings = kinds.count("open")
        for model in (["ideal", "corrected"] if openings else ["ideal"]):
            length = tube["length"] + (0.61 * tube["radius"] * openings if model == "corrected" else 0)
            first = c / (4 * length) if openings == 1 else c / (2 * length)
            spacing = c / (2 * length)
            low = max(0, int(np.ceil((start - first) / spacing)))
            high = floor((stop - first) / spacing)
            for idx in range(low, min(high + 1, low + 150)):
                tube_modes.append({
                    "frequency": first + idx * spacing,
                    "label": f"管 {idx + 1} 阶" + ("（端修正）" if model == "corrected" else ""),
                    "order": idx + 1,
                    "model": model,
                })
    return {"room": room[:160], "tube": tube_modes, "room_truncated": capped or len(room) > 160}


def _absorbing(cfg, absorption):
    for name in WALL_NAMES:
        cfg["room"]["walls"][name].update(kind="absorption", alpha=absorption)


def scenarios(cfg, kind, geometry_info):
    if kind == "compare":
        a, c = deepcopy(cfg), deepcopy(cfg)
        _absorbing(a, 0.99)
        c["tube"]["enabled"] = False
        original = geometry_info(cfg)
        for name in ("speaker", "mic"):
            axis = original[name]["axis"]
            node = c[name]
            node["yaw"] = float(np.degrees(np.arctan2(axis[1], axis[0])))
            node["pitch"] = float(np.degrees(np.arctan2(axis[2], np.hypot(axis[0], axis[1]))))
        c["speaker"]["auto_aim"] = False
        c["mic"]["mount"] = "free"
        return [("A · 高吸声房间 + 管", a), ("B · 当前房间 + 管", cfg), ("C · 空房间", c)]
    if kind != "sensitivity":
        return [("当前模型", cfg)]
    parameter = cfg["study"]["sweep_parameter"]
    cases = [("基准", cfg)]
    for value in cfg["study"]["sweep_values"]:
        case = deepcopy(cfg)
        if parameter == "room.absorption":
            _absorbing(case, value)
        elif parameter in SCAN_AXES:
            section, field, axis = SCAN_AXES[parameter]
            case[section][field][axis] = value
        else:
            section, field = SCAN_SCALARS[parameter]
            case[section][field] = value
            if section == "speaker":
                case["speaker"]["auto_aim"] = False
        cases.append((f"{parameter} = {value:g}", case))
    return cases


def amplitude(pair):
    return abs(complex(*pair)) if pair is not None else float("nan")


def spl(values):
    return 20 * np.log10(np.maximum(values, 1e-15) / REFERENCE_PRESSURE)


def _crossing(x, y, start, step, level):
    index = start
    while 0 <= index + step < len(x):
        other = index + step
        if y[other] <= level < y[index]:
            fraction = (level - y[index]) / (y[other] - y[index])
            return float(x[index] + fraction * (x[other] - x[index]))
        index = other
    return None


def _peaks(x, y):
    if len(x) < 3 or not np.isfinite(y).all():
        return []
    candidates, _ = find_peaks(y, prominence=0.1)
    peaks = []
    for i in candidates:
        grid = x[i - 1:i + 2] - x[i]
        a, b, c = np.polyfit(grid, y[i - 1:i + 2], 2)
        delta = float(-b / (2 * a)) if a < 0 else 0.0
        if not grid[0] <= delta <= grid[-1]:
            delta = 0.0
        frequency = float(x[i] + delta)
        height = float(a * delta**2 + b * delta + c)
        level = height - 10 * np.log10(2)
        left = _crossing(x, y, i, -1, level)
        right = _crossing(x, y, i, 1, level)
        peaks.append({
            "frequency": frequency,
            "amplitude": float(REFERENCE_PRESSURE * 10 ** (height / 20)),
            "spl_db": height,
            "q": frequency / (right - left) if left is not None and right is not None else None,
        })
    return sorted(peaks, key=lambda p: p["amplitude"], reverse=True)


def summarize(curves):
    peak_lists, levels = [], []
    for curve in curves:
        x = np.array([point["frequency"] for point in curve["points"]])
        y = spl(np.array([amplitude(point["mic"]) for point in curve["points"]]))
        peak_lists.append(_peaks(x, y))
        levels.append(y)
    if not curves:
        return []
    anchor = peak_lists[0][0] if peak_lists[0] else None
    table = []
    for curve, peaks, level in zip(curves, peak_lists, levels):
        match = min(peaks, key=lambda p: abs(p["frequency"] - anchor["frequency"])) if anchor and peaks else None
        peak = match or (peaks[0] if peaks else {})
        diff = level - levels[0]
        table.append({
            "name": curve["name"],
            "frequency": peak.get("frequency"),
            "amplitude": peak.get("amplitude"),
            "q": peak.get("q"),
            "delta_frequency": match["frequency"] - anchor["frequency"] if match else None,
            "delta_db": match["spl_db"] - anchor["spl_db"] if match else None,
            "error_rms_db": float(np.sqrt(np.mean(diff**2))) if len(diff) and np.isfinite(diff).all() else None,
            "peaks": peaks,
        })
    return table
