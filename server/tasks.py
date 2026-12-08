"""Isolated numerical jobs. Large payloads stay in a per-job temporary directory."""

import json
import logging
from pathlib import Path

import numpy as np

from analysis import analytical_modes, scenarios, summarize
from config import validate_config
from geometry import build_mesh, estimate_mesh, geometry_info
from solver import prepare

from .payloads import dump, field_samples, write_csv, write_mesh, write_vtu

_LIMITS = {"direct": 90_000, "gmres": 360_000, "bicgstab": 360_000}


def _size_guard(config, dof, estimate=False):
    method = config["mesh"]["solver"]
    limit = _LIMITS[method]
    if dof > limit * (2.5 if estimate else 1):
        raise ValueError(
            f"{'估算' if estimate else '实测'}自由度 {dof:,} 超出当前 {method} 内存保护线。"
            "可降低最高频率或网格档位，或在适用时改用迭代求解。"
        )


def _mesh_key(config, frequency):
    # A/B and absorption sweeps reuse topology, with boundary terms reassembled.
    tube = {name: value for name, value in config["tube"].items() if not name.endswith("_bc")}
    for end in ("start", "end"):
        tube[f"{end}_open"] = config["tube"][f"{end}_bc"]["kind"] == "open"
    mic = {name: value for name, value in config["mic"].items() if name != "face_bc"}
    speaker = {name: value for name, value in config["speaker"].items() if name != "velocity"}
    return json.dumps([config["room"]["size"], config["air"], tube, speaker, mic, config["mesh"], frequency],
                      sort_keys=True)


def _response(model, pressure, frequency):
    return {"frequency": float(frequency), **model.response(pressure), "residual": model.last_residual}


def run_study(directory, kind, config, frequency, progress):
    directory = Path(directory)
    study = config["study"]
    fmax = max(frequency, study["stop"]) if kind in {"mesh", "field"} else study["stop"]
    scene = geometry_info(config)
    estimate = estimate_mesh(config, fmax)
    band_lo, band_hi = min(study["start"], frequency), max(study["stop"], frequency)
    result = {
        "geometry": scene, "estimate": estimate,
        "modes": analytical_modes(config, band_lo, band_hi),
    }
    if kind in {"mesh", "field"}:
        progress(0.08, "生成四面体流体网格")
        if kind == "field":
            _size_guard(config, estimate["dof"], estimate=True)
        elif estimate["tetrahedra"] > 1_200_000:
            raise ValueError("网格估算超过 120 万四面体，请降低网格设计频率或缩小场景。")
        mesh = build_mesh(config, fmax)
        result["mesh"] = dict(mesh.info)
        if kind == "mesh":
            write_mesh(directory / "mesh.json", mesh)
            write_vtu(directory / "mesh.vtu", mesh)
            return result

        progress(0.43, "装配有限元矩阵")
        _size_guard(config, mesh.info["dof"])
        model = prepare(config, mesh, scene=scene)
        result["mesh"]["dof"] = int(model.basis.N)
        progress(0.64, f"求解 {frequency:g} Hz 复声场")
        p = model.solve(frequency)
        curves = [{"name": "当前模型", "config": config, "points": [_response(model, p, frequency)]}]
        result.update(frequency=frequency, curves=curves)
        progress(0.84, "转换声场、速度与轴线数据")
        write_mesh(directory / "mesh.json", mesh, model)
        dump(directory / "field.json", field_samples(model, p, config, scene, frequency))
        write_vtu(directory / "mesh.vtu", mesh, model, p, frequency)
        write_csv(directory / "response.csv", curves)
        return result

    frequencies = np.linspace(study["start"], study["stop"], study["count"])
    selected = scenarios(config, kind, geometry_info)
    curves, errors = [], []
    cache_key, mesh = None, None
    for index, (name, candidate) in enumerate(selected):
        base = index / len(selected)
        span = 1 / len(selected)
        progress(0.02 + 0.95 * base, f"{name} · 准备模型")
        try:
            case = validate_config(candidate)
            case_scene = geometry_info(case)
            key = _mesh_key(case, fmax)
            if key != cache_key:
                _size_guard(case, estimate_mesh(case, fmax)["dof"], estimate=True)
                mesh = build_mesh(case, fmax)
                cache_key = key
            _size_guard(case, mesh.info["dof"])
            progress(0.02 + 0.95 * (base + 0.12 * span), f"{name} · 装配矩阵")
            model = prepare(case, mesh, scene=case_scene)
            result["mesh"] = result.get("mesh", dict(mesh.info, dof=int(model.basis.N)))
            points = []
            for i, f in enumerate(frequencies):
                fraction = base + span * (0.2 + 0.8 * i / len(frequencies))
                progress(0.02 + 0.95 * fraction, f"{name} · {i + 1}/{len(frequencies)} · {f:.2f} Hz")
                points.append(_response(model, model.solve(f), f))
            curves.append({"name": name, "config": case, "points": points})
        except (ValueError, RuntimeError) as exc:
            if kind != "sensitivity" or index == 0:
                raise
            errors.append({"name": name, "error": str(exc)})
    result.update(curves=curves, table=summarize(curves), errors=errors)
    write_csv(directory / "response.csv", curves)
    return result


def worker(directory, kind, config, frequency, messages):
    def progress(fraction, message):
        messages.send(("progress", fraction, message))

    try:
        result = run_study(directory, kind, config, frequency, progress)
        dump(Path(directory) / "result.json", result)
        messages.send(("completed",))
    except Exception as exc:
        logging.exception("Acoustic study failed")
        messages.send(("failed", str(exc)))
    finally:
        messages.close()
