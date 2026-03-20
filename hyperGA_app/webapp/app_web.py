#!/usr/bin/env python3
"""
app_web.py — hybridGA_app FastAPI web application.

Improvements over GA_progresive_V5_app/webapp/app_web.py:
  • Dark CPK-color 3D visualization with bonds and atom labels (Stage 1 & snapshots)
  • Stage 3: asynchronous job runner with live progress polling
  • Stage 3: real-time energy chart (energy vs MatterSim call count)
  • Stage 3: periodic 3D structure snapshots of best found structures
  • Stage 3: improved parameter UI (grouped, with presets and YAML editor)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import shlex
import signal
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read as ase_read
from ase.optimize import BFGS
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent   # hybridGA_app/
DATA_DIR   = BASE_DIR / "data"

# molecular_optimizer_hyperga_yaml.py and experiment_acumulativo.py
# are bundled directly inside BASE_DIR.
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# ── CPK atom data (from game_adsorption palette) ──────────────────────────────
CPK_COLORS = {
    "H":  "#FFFFFF", "C":  "#909090", "N":  "#3050F8", "O":  "#FF2020",
    "S":  "#FFFF30", "P":  "#FF8000", "F":  "#90E050", "Cl": "#1FF01F",
    "Cu": "#FF8C00", "Pt": "#D0D0E0", "Au": "#FFD123", "Fe": "#E06633",
    "Ni": "#50D050", "Ti": "#BFC2C7", "Ag": "#C0C0C0", "Ru": "#248F8F",
    "Pd": "#006985", "Rh": "#0A7D8C", "Cr": "#8A99C7", "Co": "#F090A0",
    "Al": "#BFA6A6", "Si": "#F0C8A0", "K":  "#8F40D4", "Ca": "#3DFF00",
}
COVALENT_R = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07,
    "F": 0.57, "Cl": 1.02, "Cu": 1.32, "Pt": 1.36, "Au": 1.36,
    "Fe": 1.32, "Ni": 1.24, "Ti": 1.60, "Ru": 1.46, "Pd": 1.39,
    "Rh": 1.42, "Al": 1.21, "Si": 1.11,
}
VDW_R = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "Cu": 1.40, "Pt": 1.75, "Au": 1.66, "Fe": 1.63,
}


def _atom_color(sym: str) -> str:
    return CPK_COLORS.get(sym, "#AAAAAA")

def _cov_r(sym: str) -> float:
    return COVALENT_R.get(sym, 0.75)

def _vdw_r(sym: str) -> float:
    return VDW_R.get(sym, 1.50)

def _atom_size(sym: str, scale: float = 1.0) -> float:
    return max(4, _vdw_r(sym) * scale)

def get_bonds(positions: np.ndarray, symbols: List[str], factor: float = 1.3) -> List[Tuple[int, int]]:
    bonds = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            if d < (_cov_r(symbols[i]) + _cov_r(symbols[j])) * factor:
                bonds.append((i, j))
    return bonds


# ── Dark 3D plot helpers ──────────────────────────────────────────────────────

_DARK_BG   = "#0d1117"
_PANEL_BG  = "#161b22"
_GRID_COL  = "#21262d"
_AXIS_COL  = "#8b949e"
_TEXT_COL  = "#e6edf3"


def _dark_scene() -> dict:
    ax = dict(backgroundcolor=_DARK_BG, gridcolor=_GRID_COL,
              showbackground=True, color=_AXIS_COL, zeroline=False)
    return dict(
        bgcolor=_DARK_BG,
        xaxis={**ax, "title": "X (Å)"},
        yaxis={**ax, "title": "Y (Å)"},
        zaxis={**ax, "title": "Z (Å)"},
        aspectmode="data",
    )


def _dark_layout(title: str = "") -> dict:
    return dict(
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_DARK_BG,
        scene=_dark_scene(),
        margin=dict(l=0, r=0, t=36 if title else 4, b=0),
        title=dict(text=title, font=dict(color=_TEXT_COL, size=13)),
        legend=dict(font=dict(color=_AXIS_COL), bgcolor=_PANEL_BG,
                    bordercolor="#30363d", borderwidth=1),
        font=dict(color=_TEXT_COL),
    )


def make_dark_single_plot(atoms: Atoms, title: str = "") -> dict:
    """Dark 3D scatter plot for a single Atoms object (molecule or surface)."""
    pos  = atoms.get_positions()
    syms = atoms.get_chemical_symbols()

    traces = []

    # Bonds
    bonds = get_bonds(pos, syms)
    if bonds:
        bx, by, bz = [], [], []
        for i, j in bonds:
            bx += [pos[i, 0], pos[j, 0], None]
            by += [pos[i, 1], pos[j, 1], None]
            bz += [pos[i, 2], pos[j, 2], None]
        traces.append(go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            line=dict(color="#cccccc", width=3),
            hoverinfo="skip", showlegend=False, name="_bonds",
        ))

    # Atoms
    traces.append(go.Scatter3d(
        x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
        mode="markers+text",
        marker=dict(
            size=[_atom_size(s, 6) for s in syms],
            color=[_atom_color(s) for s in syms],
            opacity=0.95,
            line=dict(color="white", width=0.5),
        ),
        text=[s if s != "H" else "" for s in syms],
        textfont=dict(color="white", size=9),
        textposition="top center",
        hovertemplate=(
            "<b>%{text}</b><br>"
            "x=%{x:.2f} Å<br>y=%{y:.2f} Å<br>z=%{z:.2f} Å"
            "<extra></extra>"
        ),
        name="Atoms",
    ))

    fig = go.Figure(data=traces, layout=_dark_layout(title))
    return json.loads(fig.to_json())


def make_dark_surface_plot(surface: Atoms, title: str = "") -> dict:
    """Dark 3D plot for a surface slab (shows only top 2.5 Å layer for clarity)."""
    pos  = surface.get_positions()
    syms = np.array(surface.get_chemical_symbols())

    z_max = float(pos[:, 2].max())
    mask  = pos[:, 2] > z_max - 2.5
    sp    = pos[mask]
    ss    = list(syms[mask])

    traces = []

    # Top-layer bonds
    bonds = get_bonds(sp, ss)
    if bonds:
        bx, by, bz = [], [], []
        for i, j in bonds:
            bx += [sp[i, 0], sp[j, 0], None]
            by += [sp[i, 1], sp[j, 1], None]
            bz += [sp[i, 2], sp[j, 2], None]
        traces.append(go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            line=dict(color="#666666", width=2),
            hoverinfo="skip", showlegend=False, name="_surf_bonds",
        ))

    # Surface atoms (semi-transparent)
    traces.append(go.Scatter3d(
        x=sp[:, 0], y=sp[:, 1], z=sp[:, 2],
        mode="markers",
        marker=dict(
            size=[_atom_size(s, 4) for s in ss],
            color=[_atom_color(s) for s in ss],
            opacity=0.65,
            line=dict(color="#444444", width=0.5),
        ),
        hovertemplate=(
            "<b>%{text}</b><br>x=%{x:.2f} Å<br>y=%{y:.2f} Å<br>z=%{z:.2f} Å"
            "<extra>Surface (top layer)</extra>"
        ),
        text=ss,
        name="Surface",
    ))

    fig = go.Figure(data=traces, layout=_dark_layout(title))
    return json.loads(fig.to_json())


def make_dark_combined_plot(
    surface: Atoms, molecule: Atoms,
    surface_name: str = "", molecule_name: str = "",
    n_surf: Optional[int] = None,
) -> dict:
    """Dark 3D visualization with CPK colors, bonds, and labels.
    
    If n_surf is given, the first n_surf atoms of `surface` are treated as
    the slab and the rest (or `molecule`) as the adsorbate.
    """
    surf_pos  = surface.get_positions()
    surf_syms = np.array(surface.get_chemical_symbols())
    mol_pos   = molecule.get_positions()
    mol_syms  = list(molecule.get_chemical_symbols())

    # Show only top layer of surface
    z_max  = float(surf_pos[:, 2].max())
    s_mask = surf_pos[:, 2] > z_max - 2.5
    sp     = surf_pos[s_mask]
    ss     = list(surf_syms[s_mask])

    traces = []

    # Surface top-layer bonds
    surf_bonds = get_bonds(sp, ss)
    if surf_bonds:
        bx, by, bz = [], [], []
        for i, j in surf_bonds:
            bx += [sp[i, 0], sp[j, 0], None]
            by += [sp[i, 1], sp[j, 1], None]
            bz += [sp[i, 2], sp[j, 2], None]
        traces.append(go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            line=dict(color="#555555", width=2),
            hoverinfo="skip", showlegend=False, name="_sb",
        ))

    # Molecule bonds
    mol_bonds = get_bonds(mol_pos, mol_syms)
    if mol_bonds:
        bx, by, bz = [], [], []
        for i, j in mol_bonds:
            bx += [mol_pos[i, 0], mol_pos[j, 0], None]
            by += [mol_pos[i, 1], mol_pos[j, 1], None]
            bz += [mol_pos[i, 2], mol_pos[j, 2], None]
        traces.append(go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            line=dict(color="#dddddd", width=3),
            hoverinfo="skip", showlegend=False, name="_mb",
        ))

    # Surface atoms
    traces.append(go.Scatter3d(
        x=sp[:, 0], y=sp[:, 1], z=sp[:, 2],
        mode="markers",
        marker=dict(
            size=[_atom_size(s, 4) for s in ss],
            color=[_atom_color(s) for s in ss],
            opacity=0.6,
            line=dict(color="#333333", width=0.4),
        ),
        text=ss,
        hovertemplate="<b>%{text}</b><br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra>Surface</extra>",
        name=surface_name or "Surface",
    ))

    # Molecule atoms
    traces.append(go.Scatter3d(
        x=mol_pos[:, 0], y=mol_pos[:, 1], z=mol_pos[:, 2],
        mode="markers+text",
        marker=dict(
            size=[_atom_size(s, 6) for s in mol_syms],
            color=[_atom_color(s) for s in mol_syms],
            opacity=0.97,
            line=dict(color="white", width=0.8),
        ),
        text=[s if s != "H" else "" for s in mol_syms],
        textfont=dict(color="white", size=10, family="Consolas"),
        textposition="top center",
        hovertemplate="<b>%{text}</b><br>x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra>Molecule</extra>",
        name=molecule_name or "Molecule",
    ))

    title = ""
    if molecule_name and surface_name:
        title = f"{molecule_name}  on  {surface_name}"

    fig = go.Figure(data=traces, layout=_dark_layout(title))
    return json.loads(fig.to_json())


def make_snapshot_plot(cif_path: str, n_surf: int, label: str = "") -> dict:
    """Dark 3D plot for a combined surface+molecule CIF (GA snapshot)."""
    try:
        atoms    = ase_read(cif_path)
        surface  = atoms[:n_surf] if n_surf < len(atoms) else atoms
        molecule = atoms[n_surf:] if n_surf < len(atoms) else Atoms()
        return make_dark_combined_plot(surface, molecule, molecule_name=label)
    except Exception as e:
        return {"error": str(e)}


# ── Surface / molecule analysis ───────────────────────────────────────────────

def _safe_cell_height(surface: Atoms) -> float:
    return float(np.linalg.norm(surface.get_cell()[2]))


def _cluster_layers(z_values: np.ndarray, tol: float = 0.35) -> List[dict]:
    sorted_idx = np.argsort(z_values)[::-1]
    layers: List[dict] = []
    for idx in sorted_idx:
        z = float(z_values[idx])
        placed = False
        for layer in layers:
            if abs(z - layer["z_ref"]) <= tol:
                layer["indices"].append(int(idx))
                layer["z_values"].append(z)
                placed = True
                break
        if not placed:
            layers.append({"z_ref": z, "indices": [int(idx)], "z_values": [z]})

    out = []
    for i, layer in enumerate(layers):
        out.append({
            "layer_number":  i,
            "z_position":    float(np.mean(layer["z_values"])),
            "n_atoms":       len(layer["indices"]),
            "atom_indices":  sorted(layer["indices"]),
        })
    return out


def analyze_surface(surface: Atoms, vacuum_threshold: float = 5.0) -> dict:
    pos      = surface.get_positions()
    z_min    = float(pos[:, 2].min())
    z_max    = float(pos[:, 2].max())
    z_span   = z_max - z_min
    x_span   = float(pos[:, 0].max() - pos[:, 0].min())
    y_span   = float(pos[:, 1].max() - pos[:, 1].min())
    xy_area  = x_span * y_span
    cell_h   = _safe_cell_height(surface)
    vacuum   = max(0.0, cell_h - z_span) if cell_h > 1e-8 else 0.0
    pbc_z    = bool(surface.get_pbc()[2]) if len(surface.get_pbc()) >= 3 else False
    is_slab  = pbc_z and vacuum >= vacuum_threshold
    layers   = _cluster_layers(pos[:, 2])
    top_layer = layers[0] if layers else None
    buf       = 1.5
    search_z_min = z_max + buf
    search_z_max = z_max + 6.0
    return {
        "n_atoms":         len(surface),
        "formula":         surface.get_chemical_formula(),
        "surface_type":    "slab" if is_slab else "non-slab/porous",
        "is_slab":         is_slab,
        "pbc_z":           pbc_z,
        "cell_height":     cell_h,
        "vacuum_height":   vacuum,
        "x_span":          x_span,
        "y_span":          y_span,
        "z_span":          z_span,
        "xy_area":         xy_area,
        "n_layers":        len(layers),
        "top_layer_natoms": top_layer["n_atoms"] if top_layer else 0,
        "search_z_min":    search_z_min,
        "search_z_max":    search_z_max,
    }


def analyze_molecule(molecule: Atoms) -> dict:
    pos    = molecule.get_positions()
    masses = molecule.get_masses()
    x_span = float(pos[:, 0].max() - pos[:, 0].min())
    y_span = float(pos[:, 1].max() - pos[:, 1].min())
    z_span = float(pos[:, 2].max() - pos[:, 2].min())
    com    = molecule.get_center_of_mass()
    shifted = pos - com
    ms     = float(np.sum(masses)) or 1.0
    rg2    = float(np.sum(masses[:, None] * shifted ** 2) / ms)
    rg     = float(np.sqrt(max(rg2, 0.0)))

    n_heavy = sum(1 for s in molecule.get_chemical_symbols() if s != "H")
    syms_set = sorted(set(molecule.get_chemical_symbols()))

    return {
        "n_atoms":    len(molecule),
        "n_heavy":    n_heavy,
        "formula":    molecule.get_chemical_formula(),
        "elements":   syms_set,
        "x_span":     x_span,
        "y_span":     y_span,
        "z_span":     z_span,
        "rg":         rg,
        "diameter_max": float(
            max(np.linalg.norm(pos[i] - pos[j]) for i in range(len(pos))
                for j in range(i + 1, len(pos)))
        ) if len(pos) > 1 else 0.0,
    }


def evaluate_fit(surf_info: dict, mol_info: dict) -> dict:
    slab  = sorted([surf_info["x_span"], surf_info["y_span"]])
    mol   = sorted([mol_info["x_span"],  mol_info["y_span"]])
    area_ratio = (mol_info["x_span"] * mol_info["y_span"]) / max(surf_info["xy_area"], 1e-9)
    fits   = mol[0] <= slab[0] and mol[1] <= slab[1]
    return {
        "fits_xy_bbox":     fits,
        "area_ratio":       float(area_ratio),
        "mol_largest_xy":   float(max(mol_info["x_span"], mol_info["y_span"])),
        "slab_smallest_xy": float(min(surf_info["x_span"], surf_info["y_span"])),
        "mol_layers_suggestion": max(1, math.ceil(mol_info["rg"] / 0.5)),
    }


# ── Data helpers ──────────────────────────────────────────────────────────────

def list_data_files() -> List[str]:
    if not DATA_DIR.exists():
        return []
    exts = {".cif", ".xyz", ".mol", ".pdb", ".vasp"}
    return sorted(p.name for p in DATA_DIR.iterdir() if p.suffix.lower() in exts)


def _safe_resolve(fname: str) -> Path:
    """Resolve fname relative to DATA_DIR, forbidding traversal."""
    p = (DATA_DIR / fname).resolve()
    if not str(p).startswith(str(DATA_DIR.resolve())):
        raise ValueError("Invalid data file path")
    if not p.exists():
        raise FileNotFoundError(f"File not found: {fname}")
    return p


def load_atoms_from_data(name: str) -> Atoms:
    return ase_read(str(_safe_resolve(name)))


async def load_atoms_from_upload(upload: UploadFile) -> Atoms:
    suffix = Path(upload.filename or "tmp").suffix or ".cif"
    content = await upload.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(content)
        tmp = tf.name
    try:
        atoms = ase_read(tmp)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    return atoms


def pick_defaults() -> Tuple[str, str]:
    files  = list_data_files()
    s_name = "Cu111.cif"    if "Cu111.cif"    in files else (files[0] if files else "")
    m_name = "aspartic_acid.cif" if "aspartic_acid.cif" in files else (files[1] if len(files) > 1 else s_name)
    return s_name, m_name


async def _resolve_surface_molecule(
    surface_data: str,
    molecule_data: str,
    surf_upload:   Optional[UploadFile],
    mol_upload:    Optional[UploadFile],
) -> Tuple[Atoms, Atoms, str, str]:
    surface = molecule = None
    surf_name = mol_name = ""
    if surf_upload and surf_upload.filename:
        surface   = await load_atoms_from_upload(surf_upload)
        surf_name = surf_upload.filename
    elif surface_data:
        surface   = load_atoms_from_data(surface_data)
        surf_name = surface_data

    if mol_upload and mol_upload.filename:
        molecule = await load_atoms_from_upload(mol_upload)
        mol_name = mol_upload.filename
    elif molecule_data:
        molecule = load_atoms_from_data(molecule_data)
        mol_name = molecule_data

    if surface is None or molecule is None:
        raise ValueError("Select or upload both surface and molecule files")
    return surface, molecule, surf_name, mol_name


# ── MatterSim helpers ─────────────────────────────────────────────────────────

def _create_mattersim_calculator():
    from molecular_optimizer_hyperga_yaml import create_mattersim_calculator as _f
    return _f()


def calculate_reference_energies(
    surface: Atoms, molecule: Atoms,
    mode: str, fixed_layers: int, max_steps: int, fmax: float
) -> Tuple[float, float, List[str]]:
    logs = []
    logs.append("Loading MatterSim calculator...")
    calc = _create_mattersim_calculator()
    logs.append("Calculator ready.")

    if mode == "single_point":
        s = surface.copy()
        m = molecule.copy()
        s.set_constraint(FixAtoms(indices=list(range(len(s)))))
        m.set_constraint(FixAtoms(indices=list(range(len(m)))))
        s.set_calculator(calc)
        m.set_calculator(calc)
        e_s = float(s.get_potential_energy())
        logs.append(f"Surface:  {e_s:.6f} eV")
        e_m = float(m.get_potential_energy())
        logs.append(f"Molecule: {e_m:.6f} eV")
        return e_s, e_m, logs

    s = surface.copy()
    m = molecule.copy()
    surf_info = analyze_surface(surface)
    layers    = _cluster_layers(surface.get_positions()[:, 2])
    total_l   = len(layers)
    fix_idx: List[int] = []
    if fixed_layers > 0:
        cut = max(0, total_l - fixed_layers)
        for layer in layers:
            if layer["layer_number"] >= cut:
                fix_idx.extend(layer["atom_indices"])
        if fix_idx:
            s.set_constraint(FixAtoms(indices=sorted(fix_idx)))
            logs.append(f"Fixed {len(fix_idx)} surface atoms (bottom {fixed_layers} layers)")

    s.set_calculator(calc)
    m.set_calculator(calc)
    logs.append(f"BFGS surface (fmax={fmax}, steps={max_steps})...")
    opt_s = BFGS(s, logfile=None)
    opt_s.run(fmax=fmax, steps=max_steps)
    e_s = float(s.get_potential_energy())
    logs.append(f"Surface relaxed: {e_s:.6f} eV  ({opt_s.nsteps} steps)")

    logs.append(f"BFGS molecule (fmax={fmax}, steps={max_steps})...")
    opt_m = BFGS(m, logfile=None)
    opt_m.run(fmax=fmax, steps=max_steps)
    e_m = float(m.get_potential_energy())
    logs.append(f"Molecule relaxed: {e_m:.6f} eV  ({opt_m.nsteps} steps)")
    return e_s, e_m, logs


# ── Stage 3: job management ───────────────────────────────────────────────────

_jobs: Dict[str, dict] = {}   # job_id → {progress_file, process, status, ...}


def _read_progress(progress_file: str) -> dict:
    try:
        return json.loads(Path(progress_file).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def build_run_command(
    config_file: str,
    molecule_file: str,
    surface_file: str,
    data_dir: str,
    strategy: str,
    seeds: str,
    n_top: int,
    bfgs_max_steps: int,
    pool_size: int,
    pool_min_xyz: float,
    pool_min_rot: float,
    pool_min_tor: float,
    face_element_diversity: bool,
    orientation_sectors: int,
    face_seed_per_element: int,
    face_seed_max_tries: int,
    output_dir: str,
    progress_file: str,
) -> List[str]:
    runner = str(BASE_DIR / "run_experiment.py")
    cfg    = config_file.strip() or str(BASE_DIR / "config.yaml")
    cmd = [
        sys.executable, runner, cfg,
        "--molecule",        molecule_file,
        "--surface",         surface_file,
        "--data-dir",        data_dir,
        "--strategy",        strategy,
        "--n-top",           str(n_top),
        "--bfgs-max-steps",  str(bfgs_max_steps),
        "--pool-size",       str(pool_size),
        "--pool-min-xyz",    str(pool_min_xyz),
        "--pool-min-rot",    str(pool_min_rot),
        "--pool-min-tor",    str(pool_min_tor),
        "--orientation-sectors",   str(orientation_sectors),
        "--face-seed-per-element", str(face_seed_per_element),
        "--face-seed-max-tries",   str(face_seed_max_tries),
        "--output-dir",      output_dir,
        "--progress-file",   progress_file,
    ]
    seed_tokens = [s for s in seeds.split() if s.strip()]
    if seed_tokens:
        cmd += ["--seeds"] + seed_tokens
    if face_element_diversity:
        cmd.append("--face-element-diversity")
    return cmd


async def _run_job_async(job_id: str, cmd: List[str]):
    """Launch the experiment subprocess and wait for it (async)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(BASE_DIR),
            env={**os.environ},
        )
        _jobs[job_id]["process"] = proc
        _jobs[job_id]["pid"] = proc.pid
        _jobs[job_id]["status"] = "running"

        # Drain stdout and keep last 200 lines for fallback display
        stdout_lines: List[str] = []
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            decoded = line.decode(errors="replace").rstrip()
            stdout_lines.append(decoded)
            if len(stdout_lines) > 200:
                stdout_lines = stdout_lines[-200:]
        _jobs[job_id]["stdout_lines"] = stdout_lines

        await proc.wait()
        _jobs[job_id]["returncode"] = proc.returncode
        if _jobs[job_id].get("stop_requested"):
            _jobs[job_id]["status"] = "stopped"
        else:
            _jobs[job_id]["status"] = "done" if proc.returncode == 0 else "error"
        _jobs[job_id]["process"] = None

    except Exception as e:
        _jobs[job_id]["status"]        = "error"
        _jobs[job_id]["error_message"] = str(e)


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="hybridGA_app")

_STATIC_DIR    = Path(__file__).resolve().parent / "static"
_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))


# ── Stage 1 ───────────────────────────────────────────────────────────────────

def _stage1_payload(surface, molecule, surf_name, mol_name, s_sel, m_sel) -> dict:
    surf_info = analyze_surface(surface)
    mol_info  = analyze_molecule(molecule)
    fit_info  = evaluate_fit(surf_info, mol_info)
    n_torsions = 0
    try:
        from molecular_optimizer_hyperga_yaml import TorsionManager, ConfigLoader, ConsoleLogger
        tmp_cfg = ConfigLoader(str(BASE_DIR / "config.yaml"))
        mol_file_full = str(DATA_DIR / mol_name) if (DATA_DIR / mol_name).exists() else mol_name
        tm  = TorsionManager(mol_file_full, tmp_cfg, ConsoleLogger(verbose=False))
        n_torsions = len(tm.torsions)
    except Exception:
        pass

    return {
        "surface_plot":   make_dark_surface_plot(surface, surf_name),
        "molecule_plot":  make_dark_single_plot(molecule, mol_name),
        "combined_plot":  make_dark_combined_plot(surface, molecule, surf_name, mol_name),
        "surface_info":   surf_info,
        "molecule_info":  {**mol_info, "n_torsions": n_torsions},
        "fit_info":       fit_info,
        "surface_selected": s_sel,
        "molecule_selected": m_sel,
        "surface_name":   surf_name,
        "molecule_name":  mol_name,
        "error":          None,
    }


def _default_stage1_payload() -> dict:
    s_name, m_name = pick_defaults()
    try:
        surface  = load_atoms_from_data(s_name)
        molecule = load_atoms_from_data(m_name)
        return _stage1_payload(surface, molecule, s_name, m_name, s_name, m_name)
    except Exception as e:
        s_name, m_name = pick_defaults()
        return {
            "surface_plot": None, "molecule_plot": None, "combined_plot": None,
            "surface_info": None, "molecule_info": None, "fit_info": None,
            "surface_selected": s_name, "molecule_selected": m_name,
            "surface_name": s_name, "molecule_name": m_name,
            "error": str(e),
        }


@app.get("/", response_class=HTMLResponse)
async def stage1_get(request: Request):
    payload = _default_stage1_payload()
    return templates.TemplateResponse(
        request, "stage1.html", {"data_files": list_data_files(), **payload}
    )


@app.post("/analyze", response_class=HTMLResponse)
async def stage1_post(
    request: Request,
    surface_data_file:  str = Form(""),
    molecule_data_file: str = Form(""),
    surface_upload:     Optional[UploadFile] = File(None),
    molecule_upload:    Optional[UploadFile] = File(None),
):
    try:
        surface, molecule, surf_name, mol_name = await _resolve_surface_molecule(
            surface_data_file, molecule_data_file, surface_upload, molecule_upload
        )
        payload = _stage1_payload(
            surface, molecule, surf_name, mol_name,
            surface_data_file, molecule_data_file,
        )
    except Exception as exc:
        payload = _default_stage1_payload()
        payload["surface_selected"]  = surface_data_file
        payload["molecule_selected"] = molecule_data_file
        payload["error"] = str(exc)
    return templates.TemplateResponse(
        request, "stage1.html", {"data_files": list_data_files(), **payload}
    )


# ── Stage 2 ───────────────────────────────────────────────────────────────────

def _default_stage2_ctx() -> dict:
    s_name, m_name = pick_defaults()
    return {
        "data_files":       list_data_files(),
        "surface_selected": s_name,
        "molecule_selected": m_name,
        "surface_name":     s_name,
        "molecule_name":    m_name,
        "mode":             "single_point",
        "fixed_layers":     2,
        "max_steps":        200,
        "fmax":             0.05,
        "surface_energy":   None,
        "molecule_energy":  None,
        "total_energy":     None,
        "adsorption_energy": None,
        "logs":             [],
        "error":            None,
    }


@app.get("/stage2", response_class=HTMLResponse)
async def stage2_get(
    request: Request,
    surface_data_file: str = "",
    molecule_data_file: str = "",
):
    ctx = _default_stage2_ctx()
    if surface_data_file and surface_data_file in ctx["data_files"]:
        ctx["surface_selected"] = surface_data_file
        ctx["surface_name"] = surface_data_file
    if molecule_data_file and molecule_data_file in ctx["data_files"]:
        ctx["molecule_selected"] = molecule_data_file
        ctx["molecule_name"] = molecule_data_file
    return templates.TemplateResponse(request, "stage2.html", ctx)


@app.post("/stage2/calculate", response_class=HTMLResponse)
async def stage2_post(
    request: Request,
    surface_data_file:  str = Form(""),
    molecule_data_file: str = Form(""),
    surface_upload:     Optional[UploadFile] = File(None),
    molecule_upload:    Optional[UploadFile] = File(None),
    mode:          str   = Form("single_point"),
    fixed_layers:  int   = Form(2),
    max_steps:     int   = Form(200),
    fmax:          float = Form(0.05),
):
    ctx = _default_stage2_ctx()
    ctx.update({
        "surface_selected":  surface_data_file,
        "molecule_selected": molecule_data_file,
        "mode":         mode,
        "fixed_layers": fixed_layers,
        "max_steps":    max_steps,
        "fmax":         fmax,
    })
    try:
        surface, molecule, surf_name, mol_name = await _resolve_surface_molecule(
            surface_data_file, molecule_data_file, surface_upload, molecule_upload
        )
        e_s, e_m, logs = calculate_reference_energies(
            surface, molecule, mode, fixed_layers, max_steps, fmax
        )
        ctx.update({
            "surface_name":    surf_name,
            "molecule_name":   mol_name,
            "surface_energy":  e_s,
            "molecule_energy": e_m,
            "total_energy":    e_s + e_m,
            "logs":            logs,
            "error":           None,
        })
    except Exception as exc:
        ctx["error"] = str(exc)
        ctx["logs"]  = ["Calculation failed."]
    return templates.TemplateResponse(request, "stage2.html", ctx)


# ── Stage 3 (parameter form) ──────────────────────────────────────────────────

def _default_stage3_ctx() -> dict:
    s_name, m_name = pick_defaults()
    return {
        "data_files":              list_data_files(),
        "config_file":             str(BASE_DIR / "config.yaml"),
        "data_dir":                str(DATA_DIR),
        "molecule_file":           m_name,
        "surface_file":            s_name,
        "strategy":                "light",
        "seeds":                   "5806 34436 40255 50994 53575",
        "n_top":                   5,
        "bfgs_max_steps":          200,
        "pool_size":               20,
        "pool_min_xyz":            1.0,
        "pool_min_rot":            20.0,
        "pool_min_tor":            20.0,
        "face_element_diversity":  True,
        "orientation_sectors":     6,
        "face_seed_per_element":   5,
        "face_seed_max_tries":     50,
        "output_dir":              "",
        "reference_total_energy":  "",
        "yaml_config":             (BASE_DIR / "config.yaml").read_text(encoding="utf-8")
            if (BASE_DIR / "config.yaml").exists() else "",
        "active_job":              None,
        "error":                   None,
        "job_id":                  None,
    }


@app.get("/stage3", response_class=HTMLResponse)
async def stage3_get(
    request: Request,
    surface_file: str = "",
    molecule_file: str = "",
    reference_total_energy: str = "",
    active_job_id: str = "",
):
    ctx = _default_stage3_ctx()
    if surface_file and surface_file in ctx["data_files"]:
        ctx["surface_file"] = surface_file
    if molecule_file and molecule_file in ctx["data_files"]:
        ctx["molecule_file"] = molecule_file
    if reference_total_energy.strip():
        ctx["reference_total_energy"] = reference_total_energy.strip()
    if active_job_id and active_job_id in _jobs:
        job = _jobs[active_job_id]
        progress = _read_progress(job["progress_file"])
        combined_status = progress.get("status", job["status"])
        if job["status"] in ("done", "error", "stopped"):
            combined_status = job["status"]
        ctx["active_job"] = {
            "job_id": active_job_id,
            "status": combined_status,
            "pid": job.get("pid"),
            "call_count": progress.get("call_count", 0),
            "best_energy": progress.get("best_energy"),
            "monitor_url": f"/stage3/monitor/{active_job_id}",
        }
    return templates.TemplateResponse(request, "stage3.html", ctx)


@app.post("/stage3/launch", response_class=JSONResponse)
async def stage3_launch(
    config_file:             str   = Form(""),
    data_dir:                str   = Form(""),
    molecule_file:           str   = Form(""),
    surface_file:            str   = Form(""),
    strategy:                str   = Form("light"),
    seeds:                   str   = Form("5806 34436 40255 50994 53575"),
    n_top:                   int   = Form(5),
    bfgs_max_steps:          int   = Form(200),
    pool_size:                int  = Form(20),
    pool_min_xyz:            float = Form(1.0),
    pool_min_rot:            float = Form(20.0),
    pool_min_tor:            float = Form(20.0),
    face_element_diversity:  Optional[str] = Form(None),
    orientation_sectors:     int   = Form(6),
    face_seed_per_element:   int   = Form(5),
    face_seed_max_tries:     int   = Form(50),
    output_dir:              str   = Form(""),
    reference_total_energy:  str   = Form(""),
    yaml_config:             str   = Form(""),
):
    job_id       = str(uuid.uuid4())[:8]
    progress_dir = BASE_DIR / "jobs" / job_id
    progress_dir.mkdir(parents=True, exist_ok=True)
    progress_file = str(progress_dir / "progress.json")

    # Write custom yaml config if provided
    cfg_path = config_file.strip() or str(BASE_DIR / "config.yaml")
    if yaml_config.strip():
        custom_cfg = progress_dir / "config_custom.yaml"
        custom_cfg.write_text(yaml_config, encoding="utf-8")
        cfg_path = str(custom_cfg)

    # Auto output dir if not specified
    if not output_dir.strip():
        mol_tag = molecule_file.replace(".cif", "").replace(".xyz", "")
        sur_tag = surface_file.replace(".cif", "").replace(".xyz", "")
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = str(BASE_DIR / f"exp_{mol_tag}_{sur_tag}_{ts}")

    _data_dir = data_dir.strip() or str(DATA_DIR)
    ref_total_energy: Optional[float] = None
    if reference_total_energy.strip():
        try:
            ref_total_energy = float(reference_total_energy)
        except ValueError as exc:
            raise HTTPException(400, "reference_total_energy must be a valid number") from exc

    cmd = build_run_command(
        config_file           = cfg_path,
        molecule_file         = molecule_file,
        surface_file          = surface_file,
        data_dir              = _data_dir,
        strategy              = strategy,
        seeds                 = seeds,
        n_top                 = n_top,
        bfgs_max_steps        = bfgs_max_steps,
        pool_size             = pool_size,
        pool_min_xyz          = pool_min_xyz,
        pool_min_rot          = pool_min_rot,
        pool_min_tor          = pool_min_tor,
        face_element_diversity = bool(face_element_diversity),
        orientation_sectors   = orientation_sectors,
        face_seed_per_element = face_seed_per_element,
        face_seed_max_tries   = face_seed_max_tries,
        output_dir            = output_dir,
        progress_file         = progress_file,
    )

    _jobs[job_id] = {
        "status":        "queued",
        "progress_file": progress_file,
        "cmd":           cmd,
        "cmd_str":       " ".join(shlex.quote(x) for x in cmd),
        "output_dir":    output_dir,
        "returncode":    None,
        "pid":           None,
        "process":       None,
        "stop_requested": False,
        "stdout_lines":  [],
        "error_message": None,
        "reference_total_energy": ref_total_energy,
        "surface_file": surface_file,
        "molecule_file": molecule_file,
        "data_dir": _data_dir,
    }

    asyncio.create_task(_run_job_async(job_id, cmd))
    return {"job_id": job_id, "cmd": _jobs[job_id]["cmd_str"]}


# ── Stage 3: monitor page ─────────────────────────────────────────────────────

@app.get("/stage3/monitor/{job_id}", response_class=HTMLResponse)
async def stage3_monitor(request: Request, job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, f"Job {job_id} not found")
    job = _jobs[job_id]
    back_url = (
        f"/stage3?surface_file={job.get('surface_file', '')}"
        f"&molecule_file={job.get('molecule_file', '')}"
        f"&active_job_id={job_id}"
    )
    if job.get("reference_total_energy") is not None:
        back_url += f"&reference_total_energy={job['reference_total_energy']}"
    return templates.TemplateResponse(request, "stage3_monitor.html", {
        "job_id":    job_id,
        "cmd_str":   job["cmd_str"],
        "output_dir": job["output_dir"],
        "reference_total_energy": job.get("reference_total_energy"),
        "stage3_back_url": back_url,
    })


# ── API: job status (polled by frontend) ──────────────────────────────────────

@app.get("/api/job/{job_id}/status")
async def job_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    job      = _jobs[job_id]
    progress = _read_progress(job["progress_file"])

    # Merge subprocess-level status with progress-file data
    combined_status = progress.get("status", job["status"])
    if job["status"] in ("done", "error"):
        combined_status = job["status"]
    if job["status"] == "stopped":
        combined_status = "stopped"

    # Fall back to captured stdout if progress.json has no log lines yet
    log_lines = progress.get("log_lines", [])
    if not log_lines:
        raw = job.get("stdout_lines", [])
        if raw:
            log_lines = raw
        elif job.get("error_message"):
            log_lines = [f"[ERROR] {job['error_message']}"]

    return {
        "job_id":           job_id,
        "status":           combined_status,
        "call_count":       progress.get("call_count", 0),
        "best_energy":      progress.get("best_energy"),
        "energy_history":   progress.get("energy_history", []),
        "current_seed_idx": progress.get("current_seed_idx", 0),
        "total_seeds":      progress.get("total_seeds", 1),
        "current_seed":     progress.get("current_seed"),
        "log_lines":        log_lines[-80:],
        "n_snapshots":      len(progress.get("snapshots", [])),
        "latest_snapshot":  (progress.get("snapshots") or [None])[-1],
        "output_dir":       progress.get("output_dir", job["output_dir"]),
        "returncode":       job.get("returncode"),
        "pid":              job.get("pid"),
        "reference_total_energy": job.get("reference_total_energy"),
    }


@app.post("/api/job/{job_id}/stop")
async def job_stop(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    job = _jobs[job_id]
    if job.get("status") in ("done", "error", "stopped"):
        return {"job_id": job_id, "status": job.get("status"), "stopped": False}

    job["stop_requested"] = True
    proc = job.get("process")
    pid = job.get("pid")

    try:
        if proc is not None:
            proc.terminate()
        elif pid:
            os.kill(pid, signal.SIGTERM)
        job["status"] = "stopped"
        return {"job_id": job_id, "status": "stopped", "stopped": True}
    except ProcessLookupError:
        job["status"] = "stopped"
        return {"job_id": job_id, "status": "stopped", "stopped": True}
    except Exception as exc:
        raise HTTPException(500, f"Unable to stop job: {exc}") from exc


@app.get("/api/job/{job_id}/snapshot/{idx}")
async def job_snapshot(job_id: str, idx: int):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    progress  = _read_progress(_jobs[job_id]["progress_file"])
    snapshots = progress.get("snapshots", [])
    if idx < 0 or idx >= len(snapshots):
        raise HTTPException(404, "Snapshot index out of range")
    snap = snapshots[idx]
    plot = make_snapshot_plot(snap["cif_path"], snap.get("n_surf", 0),
                              label=f"Seed {snap['seed']} | E={snap['energy']:.4f} eV")
    return {"plot": plot, "energy": snap["energy"], "seed": snap["seed"],
            "cif_path": snap["cif_path"]}


@app.get("/api/job/{job_id}/snapshot/latest")
async def job_snapshot_latest(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    progress  = _read_progress(_jobs[job_id]["progress_file"])
    snapshots = progress.get("snapshots", [])
    if not snapshots:
        return {"plot": None}
    snap = snapshots[-1]
    plot = make_snapshot_plot(snap["cif_path"], snap.get("n_surf", 0),
                              label=f"Seed {snap['seed']} | E={snap['energy']:.4f} eV")
    return {"plot": plot, "energy": snap["energy"], "seed": snap["seed"]}


# ── Save YAML API ─────────────────────────────────────────────────────────────

@app.post("/api/save_yaml")
async def save_yaml_endpoint(payload: dict):
    """Write YAML config to disk from the Stage 3 inline editor."""
    path    = payload.get("path", "").strip()
    content = payload.get("content", "")
    if not path:
        raise HTTPException(status_code=400, detail="path is required")
    target = Path(path)
    # Security: path must stay inside the app directory tree
    try:
        target.resolve().relative_to(BASE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Path must be inside the app directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"saved": str(target)}
