#!/usr/bin/env python3
"""
Optimizador molecular (nuevo) con:
- Evolución poblacional definida por YAML (population_strategy.generations)
- Force-guided fitness (E_pseudo = E + lambda * Fmax)
- Minimización local de estructuras top
- Extracción de cromosoma estilo HyperGA (torsiones primero, luego rotación)
"""

import argparse
import csv
import json
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.atoms import Atoms
from ase.constraints import FixAtoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.optimize import BFGS, LBFGS
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from scipy.optimize import minimize as scipy_minimize
from scipy.spatial.distance import cdist


# Contadores globales de MatterSim (compartidos entre StructureEvaluator, LocalMinimizer y MH)
import time as _time
_mattersim_call_counter = [0]
_mattersim_time_counter = [0.0]   # segundos reales de inferencia MatterSim


def get_mattersim_call_count() -> int:
    return _mattersim_call_counter[0]


def get_mattersim_time() -> float:
    """Tiempo total acumulado en inferencia MatterSim (segundos)."""
    return _mattersim_time_counter[0]


def reset_mattersim_call_count():
    _mattersim_call_counter[0] = 0
    _mattersim_time_counter[0] = 0.0


def create_mattersim_calculator():
    try:
        from mattersim.forcefield import MatterSimCalculator
    except Exception as e:
        raise RuntimeError(f"No se pudo inicializar MatterSimCalculator: {e}") from e

    class _TrueCountingCalc(MatterSimCalculator):
        """Intercepta calculate() para contar llamadas y tiempo real de inferencia."""
        def calculate(self, atoms=None, properties=None, system_changes=None):
            _mattersim_call_counter[0] += 1
            t0 = _time.perf_counter()
            super().calculate(atoms=atoms, properties=properties, system_changes=system_changes)
            _mattersim_time_counter[0] += _time.perf_counter() - t0

    return _TrueCountingCalc()


class ConsoleLogger:
    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def info(self, msg: str):
        if self.verbose:
            print(f"[INFO] {msg}")

    def warning(self, msg: str):
        print(f"[WARN] {msg}")

    def error(self, msg: str):
        print(f"[ERROR] {msg}")


class ConfigLoader:
    def __init__(self, config_file: str):
        with open(config_file, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

    def get(self, *keys, default=None):
        value = self.config
        for key in keys:
            if not isinstance(value, dict):
                return default
            value = value.get(key)
        return default if value is None else value


class EnergyPlotter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.energies_all: List[float] = []
        self.generation_map: Dict[int, Tuple[int, int]] = {}
        self.eval_count = 0

    def add_evaluation(self, energy: float, generation: int, cycle: int):
        self.energies_all.append(float(energy))
        self.generation_map[self.eval_count] = (int(generation), int(cycle))
        self.eval_count += 1

    def plot_ga_evolution(self):
        if not self.energies_all:
            return
        fig, ax = plt.subplots(figsize=(12, 6))
        cycles = sorted(set(c for _, c in self.generation_map.values()))
        colors = plt.cm.viridis(np.linspace(0, 1, len(cycles)))
        for i, cycle in enumerate(cycles):
            evals = [k for k, (_, c) in self.generation_map.items() if c == cycle]
            ys = [self.energies_all[k] for k in evals]
            ax.scatter(evals, ys, label=f"Ciclo {cycle}", alpha=0.6, s=20, color=colors[i])
        ax.set_xlabel("Numero de Evaluacion")
        ax.set_ylabel("Energia (eV)")
        ax.set_title("Evolucion de Energias - Multi-ciclo")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "01_ga_evolution_multiycle.png"), dpi=150)
        plt.close()

    def plot_best_energy_trend(self):
        if not self.energies_all:
            return
        fig, ax = plt.subplots(figsize=(12, 6))
        best_so_far = []
        best = float("inf")
        for e in self.energies_all:
            if e < best and e < 50000:
                best = e
            best_so_far.append(best)
        xs = np.arange(len(self.energies_all))
        ax.plot(xs, best_so_far, "b-", linewidth=2, label="Mejor energia")
        ax.scatter(xs, self.energies_all, alpha=0.25, s=10, label="Todas")
        ax.set_xlabel("Numero de Evaluacion")
        ax.set_ylabel("Energia (eV)")
        ax.set_title("Tendencia de Mejor Energia")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "02_best_energy_trend.png"), dpi=150)
        plt.close()

    def plot_energy_distribution_per_gen(self):
        if not self.energies_all:
            return
        fig, ax = plt.subplots(figsize=(16, 7))
        labels = []
        min_vals = []
        mean_vals = []
        max_vals = []
        cycles = sorted(set(c for _, c in self.generation_map.values()))
        for c in cycles:
            gens = sorted(set(g for g, cc in self.generation_map.values() if cc == c))
            for g in gens:
                evals = [k for k, (gg, cc) in self.generation_map.items() if gg == g and cc == c]
                ys = [self.energies_all[k] for k in evals if np.isfinite(self.energies_all[k]) and self.energies_all[k] < 0.0]
                if ys:
                    labels.append(f"C{c}_g{g:03d}")
                    min_vals.append(float(np.min(ys)))
                    mean_vals.append(float(np.mean(ys)))
                    max_vals.append(float(np.max(ys)))
        if labels:
            x = np.arange(len(labels))
            w = 0.27
            ax.bar(x - w, min_vals, width=w, label="Min", alpha=0.85, color="#1f77b4")
            ax.bar(x, mean_vals, width=w, label="Media", alpha=0.85, color="#ff7f0e")
            ax.bar(x + w, max_vals, width=w, label="Max", alpha=0.85, color="#2ca02c")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45)
        ax.set_xlabel("Generacion")
        ax.set_ylabel("Energia (eV)")
        ax.set_title("Energias Negativas por Ciclo-Generacion (Barras Min/Media/Max)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(loc="best", ncol=3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "03_energy_distribution_multicycle.png"), dpi=150)
        plt.close()

    def plot_negative_energy_evolution(self):
        if not self.energies_all:
            return
        labels = []
        min_vals = []
        mean_vals = []
        p25_vals = []
        p75_vals = []

        cycles = sorted(set(c for _, c in self.generation_map.values()))
        for c in cycles:
            gens = sorted(set(g for g, cc in self.generation_map.values() if cc == c))
            for g in gens:
                evals = [k for k, (gg, cc) in self.generation_map.items() if gg == g and cc == c]
                ys = [self.energies_all[k] for k in evals if np.isfinite(self.energies_all[k]) and self.energies_all[k] < 0.0]
                if not ys:
                    continue
                y = np.array(ys, dtype=float)
                labels.append(f"C{c}_g{g:03d}")
                min_vals.append(float(np.min(y)))
                mean_vals.append(float(np.mean(y)))
                p25_vals.append(float(np.percentile(y, 25)))
                p75_vals.append(float(np.percentile(y, 75)))

        if not labels:
            return

        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(16, 7))
        ax.plot(x, min_vals, "-o", linewidth=2, markersize=4, label="Min negativa")
        ax.plot(x, mean_vals, "-o", linewidth=2, markersize=4, label="Media negativa")
        ax.fill_between(x, p25_vals, p75_vals, alpha=0.2, label="IQR negativo (P25-P75)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right")
        ax.set_xlabel("Ciclo-Generacion")
        ax.set_ylabel("Energia (eV)")
        ax.set_title("Evolucion de Energias Negativas por Ciclo-Generacion")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "05_negative_energy_evolution.png"), dpi=150)
        plt.close()

    def plot_minimization_comparison(self, before: List[float], after: List[float]):
        if not before:
            return
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(before))
        width = 0.35
        ax.bar(x - width / 2, before, width, label="Antes", alpha=0.8)
        ax.bar(x + width / 2, after, width, label="Despues", alpha=0.8)
        for i, (b, a) in enumerate(zip(before, after)):
            ax.plot([i - width / 2, i + width / 2], [b, a], "k--", alpha=0.3)
        ax.set_xlabel("Estructura")
        ax.set_ylabel("Energia (eV)")
        ax.set_title("Comparacion Minimización Local")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Est {i+1}" for i in range(len(before))])
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "04_minimization_comparison.png"), dpi=150)
        plt.close()


@dataclass
class Individual:
    chromosome: np.ndarray
    energy: float
    f_max: float
    fitness: float
    generation: int
    cycle: int
    info: Dict
    minimized_atoms: Optional[Atoms] = None

    def copy(self):
        return Individual(
            chromosome=self.chromosome.copy(),
            energy=self.energy,
            f_max=self.f_max,
            fitness=self.fitness,
            generation=self.generation,
            cycle=self.cycle,
            info=dict(self.info),
            minimized_atoms=self.minimized_atoms.copy() if self.minimized_atoms is not None else None,
        )


DEFAULT_ATOMIC_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 0.99,
    "Zn": 1.42,
    "Cu": 1.32,
    "Fe": 1.32,
    "Ni": 1.24,
    "Co": 1.26,
    "Mn": 1.39,
    "Cr": 1.39,
}

DEFAULT_COVALENT_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "S": 1.05,
    "P": 1.07,
    "F": 0.57,
    "Cl": 0.99,
}


def get_atomic_radius(symbol: str, config: ConfigLoader) -> float:
    custom = config.get("advanced", "atomic_radii", default={})
    if symbol in custom:
        return custom[symbol]
    return DEFAULT_ATOMIC_RADII.get(symbol, 1.2)


def get_covalent_radius(symbol: str, config: ConfigLoader) -> float:
    custom = config.get("advanced", "covalent_radii", default={})
    if symbol in custom:
        return custom[symbol]
    return DEFAULT_COVALENT_RADII.get(symbol, 1.2)


def euler_zyx_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    return np.array(
        [
            [cb * cg, -cb * sg, sb],
            [sa * sb * cg + ca * sg, -sa * sb * sg + ca * cg, -sa * cb],
            [-ca * sb * cg + sa * sg, ca * sb * sg + sa * cg, ca * cb],
        ]
    )


class SurfaceAnalyzer:
    def __init__(self, surface: Atoms, config: ConfigLoader, logger: ConsoleLogger):
        self.surface = surface
        self.config = config
        self.logger = logger
        self._analyze()

    def _analyze(self):
        pos     = self.surface.get_positions()
        symbols = np.array(self.surface.get_chemical_symbols())

        # Límites laterales y cima absoluta (todos los átomos)
        self.z_max = float(np.max(pos[:, 2]))
        self.x_min, self.x_max = float(np.min(pos[:, 0])), float(np.max(pos[:, 0]))
        self.y_min, self.y_max = float(np.min(pos[:, 1])), float(np.max(pos[:, 1]))

        # Detección inteligente de la superficie real:
        # ignora capas superiores con muy pocos átomos (adsorbatos aislados).
        z_tol   = self.config.get("search_parameters", "layer_tolerance",      default=0.8)
        ads_thr = self.config.get("search_parameters", "adsorbate_threshold",  default=0.15)
        layers     = self._detect_layers(pos, z_tol)          # orden z ascendente
        layers_sf  = list(reversed(layers))                   # superficie primero
        self.z_surface, self.n_adsorbate_layers = self._calc_z_surface(layers_sf, ads_thr)

        # Átomos de superficie para collision check: todos dentro del threshold
        # de z_surface (no de z_max), para incluir los átomos del sustrato real
        # aunque haya adsorbatos más altos.
        threshold = self.config.get("search_parameters", "surface_detection_threshold", default=0.5)
        mask = pos[:, 2] > (self.z_surface - threshold)
        self.surface_positions = pos[mask]
        self.surface_indices   = np.where(mask)[0]

        skip_msg = (f", {self.n_adsorbate_layers} capa(s) de adsorbatos ignoradas"
                    if self.n_adsorbate_layers > 0 else "")
        self.logger.info(
            f"Superficie: x=[{self.x_min:.2f}, {self.x_max:.2f}], "
            f"y=[{self.y_min:.2f}, {self.y_max:.2f}], "
            f"z_max={self.z_max:.2f} Å (absoluto), "
            f"z_surface={self.z_surface:.2f} Å (sustrato real{skip_msg})"
        )

    @staticmethod
    def _detect_layers(pos: np.ndarray, z_tol: float = 0.8) -> List[Dict]:
        """Agrupa átomos en capas por coordenada z (orden z ascendente).
        Compara cada átomo con el mínimo de la capa actual para acotar el ancho
        y evitar que superficies escalonadas colapsen en una sola capa."""
        z = pos[:, 2]
        order = np.argsort(z)
        z_s   = z[order]

        raw = []
        zl = [z_s[0]]
        for zi in z_s[1:]:
            if zi - zl[0] <= z_tol:
                zl.append(zi)
            else:
                raw.append(zl)
                zl = [zi]
        raw.append(zl)

        return [{"z_max": max(zl), "n_atoms": len(zl)} for zl in raw]

    @staticmethod
    def _calc_z_surface(layers_sf: List[Dict], adsorbate_threshold: float = 0.15) -> Tuple[float, int]:
        """Retorna (z_max de la primera capa sustancial, n_capas_saltadas).
        Una capa se considera adsorbato aislado si tiene menos de
        adsorbate_threshold × max_layer átomos."""
        if not layers_sf:
            return 0.0, 0
        max_layer   = max(lay["n_atoms"] for lay in layers_sf)
        min_surface = adsorbate_threshold * max_layer
        for i, lay in enumerate(layers_sf):
            if lay["n_atoms"] >= min_surface:
                return lay["z_max"], i
        return layers_sf[-1]["z_max"], len(layers_sf) - 1

    def get_bounds(self) -> Dict[str, float]:
        lateral      = self.config.get("search_parameters", "lateral_search_radius", default=0.0)
        buffer       = self.config.get("search_parameters", "surface_buffer",        default=1.5)
        search_range = self.config.get("search_parameters", "search_range",           default=3.0)
        return {
            "x_min": self.x_min - lateral,
            "x_max": self.x_max + lateral,
            "y_min": self.y_min - lateral,
            "y_max": self.y_max + lateral,
            # z_min: exactamente la superficie REAL (sin buffer)
            "z_min": self.z_surface,
            # z_max: margen + search_range sobre el átomo MÁS ALTO de la estructura
            # (incluye adsorbatos), para que la búsqueda pueda explorar por encima de ellos.
            "z_max": self.z_max + buffer + search_range,
        }


class TorsionManager:
    def __init__(self, mol_file: str, config: ConfigLoader, logger: ConsoleLogger):
        self.config = config
        self.logger = logger
        self.torsions: List[Tuple[int, int, int, int]] = []
        self.rdkit_mol = None
        self._load_molecule(mol_file)
        self._detect_torsions()

    def _load_molecule(self, mol_file: str):
        if mol_file.endswith(".mol"):
            mol = Chem.MolFromMolFile(mol_file, removeHs=False)
        else:
            ase_mol = ase_read(mol_file)
            mol = self._ase_to_rdkit(ase_mol)
        if mol is None:
            raise ValueError(f"No se pudo cargar molécula: {mol_file}")
        self.rdkit_mol = mol

    def _ase_to_rdkit(self, atoms: Atoms):
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
        mol = Chem.RWMol()
        for sym in symbols:
            mol.AddAtom(Chem.Atom(sym))
        conf = Chem.Conformer(len(symbols))
        for i, p in enumerate(positions):
            conf.SetAtomPosition(i, tuple(p))
        mol.AddConformer(conf)

        bond_factor = self.config.get("advanced", "bond_detection_factor", default=1.3)
        dist = cdist(positions, positions)
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                max_bond = (get_covalent_radius(symbols[i], self.config) + get_covalent_radius(symbols[j], self.config)) * bond_factor
                if dist[i, j] < max_bond:
                    mol.AddBond(i, j, Chem.BondType.SINGLE)
        return mol.GetMol()

    def _detect_torsions(self):
        torsion_candidates = []
        for bond in self.rdkit_mol.GetBonds():
            if bond.GetBondTypeAsDouble() == 1.0 and not bond.IsInRing():
                b = bond.GetBeginAtom()
                c = bond.GetEndAtom()
                axis = tuple(sorted((b.GetIdx(), c.GetIdx())))
                nb = [a for a in b.GetNeighbors() if a.GetIdx() != c.GetIdx()]
                nc = [a for a in c.GetNeighbors() if a.GetIdx() != b.GetIdx()]
                for a in nb:
                    for d in nc:
                        if a.GetAtomicNum() > 1 or d.GetAtomicNum() > 1:
                            torsion_candidates.append((axis, (a.GetIdx(), b.GetIdx(), c.GetIdx(), d.GetIdx())))

        uniq = {}
        for axis, tors in torsion_candidates:
            if axis not in uniq:
                uniq[axis] = tors
        self.torsions = list(uniq.values())
        self.logger.info(f"Torsiones detectadas: {len(self.torsions)}")

    def apply_torsions(self, torsion_angles_deg: np.ndarray) -> Atoms:
        if len(torsion_angles_deg) != len(self.torsions):
            raise ValueError("Número de torsiones incorrecto")
        mol = Chem.Mol(self.rdkit_mol)
        conf = mol.GetConformer()
        for tors, ang in zip(self.torsions, torsion_angles_deg):
            i, j, k, l = tors
            rdMolTransforms.SetDihedralDeg(conf, i, j, k, l, float(ang))
        symbols, positions = [], []
        for atom in mol.GetAtoms():
            symbols.append(atom.GetSymbol())
            p = conf.GetAtomPosition(atom.GetIdx())
            positions.append([p.x, p.y, p.z])
        return Atoms(symbols=symbols, positions=positions)

    def ase_to_mol_file(self, ase_atoms: Atoms, output_path: str):
        symbols = ase_atoms.get_chemical_symbols()
        positions = ase_atoms.get_positions()
        mol = Chem.RWMol()
        for s in symbols:
            mol.AddAtom(Chem.Atom(s))
        conf = Chem.Conformer(len(symbols))
        for i, p in enumerate(positions):
            conf.SetAtomPosition(i, tuple(p))
        mol.AddConformer(conf)

        bond_factor = self.config.get("advanced", "bond_detection_factor", default=1.3)
        dist = cdist(positions, positions)
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                max_bond = (get_covalent_radius(symbols[i], self.config) + get_covalent_radius(symbols[j], self.config)) * bond_factor
                if dist[i, j] < max_bond:
                    mol.AddBond(i, j, Chem.BondType.SINGLE)

        Chem.MolToMolFile(mol.GetMol(), output_path)

    def get_current_torsions(self, mol_path: str) -> np.ndarray:
        mol = Chem.MolFromMolFile(mol_path, removeHs=False)
        if mol is None:
            raise ValueError(f"No se pudo cargar {mol_path}")
        conf = mol.GetConformer()
        angles = []
        for tors in self.torsions:
            i, j, k, l = tors
            angles.append(rdMolTransforms.GetDihedralDeg(conf, i, j, k, l))
        return np.array(angles, dtype=float)

    def extract_torsions_from_ase(self, ase_atoms: Atoms) -> np.ndarray:
        if not self.torsions:
            return np.array([], dtype=float)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mol", delete=False) as tf:
                temp_path = tf.name
            self.ase_to_mol_file(ase_atoms, temp_path)
            return self.get_current_torsions(temp_path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)


def apply_chromosome_to_molecule(
    base_molecule: Atoms,
    chromosome: np.ndarray,
    torsion_manager: Optional[TorsionManager],
) -> Atoms:
    translation = chromosome[:3]
    rotation = chromosome[3:6]
    torsions = chromosome[6:] if len(chromosome) > 6 else np.array([])

    if torsion_manager is not None and len(torsions) > 0:
        mol = torsion_manager.apply_torsions(torsions)
    else:
        mol = base_molecule.copy()

    center = mol.get_center_of_mass()
    pos = mol.get_positions() - center
    rot = euler_zyx_matrix(rotation[0], rotation[1], rotation[2])
    pos = pos @ rot.T
    mol.set_positions(pos + translation)
    return mol


def compute_adaptive_lambda(generation: int, total_generations: int, config: ConfigLoader) -> float:
    l0 = config.get("force_guidance", "lambda_initial", default=-0.3)
    lf = config.get("force_guidance", "lambda_final", default=0.3)
    exp = config.get("force_guidance", "adaptation_exponent", default=1.0)
    if total_generations <= 1:
        return float(lf)
    p = max(0.0, min(1.0, generation / (total_generations - 1)))
    p = p**exp
    return float(l0 + (lf - l0) * p)


def compute_pseudo_energy(energy: float, f_max: float, lambda_current: float, config: ConfigLoader) -> float:
    cap = config.get("force_guidance", "force_max_cap", default=5.0)
    f_used = min(float(f_max), float(cap))
    return float(energy + lambda_current * f_used)


def extract_chromosome_from_structure(
    original_mol: Atoms,
    relaxed_structure: Atoms,
    n_surface_atoms: int,
    torsion_manager: Optional[TorsionManager],
) -> Tuple[np.ndarray, float]:
    relaxed_mol = relaxed_structure[n_surface_atoms:]
    translation = relaxed_mol.get_center_of_mass()

    torsion_angles = np.array([])
    original_with_torsions = original_mol.copy()
    if torsion_manager is not None and len(torsion_manager.torsions) > 0:
        torsion_angles = torsion_manager.extract_torsions_from_ase(relaxed_mol)
        original_with_torsions = torsion_manager.apply_torsions(torsion_angles)

    original_center = original_with_torsions.get_center_of_mass()
    original_pos = original_with_torsions.get_positions() - original_center
    relaxed_pos = relaxed_mol.get_positions() - translation

    if len(original_pos) != len(relaxed_pos):
        raise ValueError("Mismatch de número de átomos en extracción de cromosoma")

    def rotation_error(angles):
        rot = euler_zyx_matrix(angles[0], angles[1], angles[2])
        rotated = original_pos @ rot.T
        return float(np.sum((rotated - relaxed_pos) ** 2))

    best_rot = None
    best_err = float("inf")
    initial_guesses = [
        [0, 0, 0],
        [np.pi / 2, 0, 0],
        [0, np.pi / 2, 0],
        [0, 0, np.pi / 2],
        [np.pi, 0, 0],
        [0, np.pi, 0],
        [0, 0, np.pi],
        [np.pi / 4, np.pi / 4, np.pi / 4],
    ]
    for x0 in initial_guesses:
        try:
            result = scipy_minimize(rotation_error, x0=np.array(x0), method="Powell", options={"maxiter": 1000, "ftol": 1e-8})
            err = rotation_error(result.x)
            if err < best_err:
                best_err = err
                best_rot = result.x % (2 * np.pi)
        except Exception:
            continue

    if best_rot is None:
        best_rot = np.array([0.0, 0.0, 0.0])
        best_err = rotation_error(best_rot)

    rmsd = float(np.sqrt(best_err / len(original_pos)))
    chromosome = np.concatenate([translation, best_rot, torsion_angles])
    return chromosome, rmsd


class StructureEvaluator:
    def __init__(self, surface: Atoms, molecule_file: str, config: ConfigLoader, logger: ConsoleLogger):
        self.surface = surface.copy()
        self.surface.set_constraint(FixAtoms(mask=[True] * len(self.surface)))
        self.molecule_file = molecule_file
        self.config = config
        self.logger = logger
        self.surface_analyzer = SurfaceAnalyzer(surface, config, logger)
        self.torsion_manager = TorsionManager(molecule_file, config, logger) if config.get("torsions", "use_torsions", default=True) else None
        self.base_molecule = ase_read(molecule_file)
        self.calculator = create_mattersim_calculator()
        self.eval_count = 0

    def evaluate(self, chromosome: np.ndarray, generation: int, total_generations: int) -> Tuple[float, float, float, Dict]:
        self.eval_count += 1
        info = {"reason": "ok"}
        try:
            mol = apply_chromosome_to_molecule(self.base_molecule, chromosome, self.torsion_manager)
            mol_pos = mol.get_positions()
            bounds = self.surface_analyzer.get_bounds()
            # z_surface: superficie real del sustrato (ignora adsorbatos aislados)
            z_surf = self.surface_analyzer.z_surface

            center = np.mean(mol_pos, axis=0)
            if center[0] < bounds["x_min"] - 5 or center[0] > bounds["x_max"] + 5:
                return self._penalty("out_bounds_x")
            if center[1] < bounds["y_min"] - 5 or center[1] > bounds["y_max"] + 5:
                return self._penalty("out_bounds_y")

            min_z = float(np.min(mol_pos[:, 2]))
            if min_z < z_surf:
                return self._penalty("below_surface")
            # too_high: consistente con bounds["z_max"] (z_abs_top + buffer + search_range)
            if min_z > bounds["z_max"]:
                return self._penalty("too_high")

            has_col, min_dist, col_count = self._collision_check(mol)
            if has_col:
                base = self.config.get("energy_limits", "penalty_collision", default=100.0)
                pen = base + col_count * 10.0 + max(0.0, 2.0 - min_dist) * 50.0
                return float(pen), 1e6, float(pen), {"reason": "collision", "collisions": int(col_count)}

            combined = self.surface + mol
            combined.set_calculator(self.calculator)
            energy = float(combined.get_potential_energy())
            forces = combined.get_forces()
            mol_forces = forces[len(self.surface) :]
            f_max = float(np.max(np.linalg.norm(mol_forces, axis=1))) if len(mol_forces) else 0.0

            if self.config.get("force_guidance", "enabled", default=False):
                lam = compute_adaptive_lambda(generation - 1, total_generations, self.config)
                pseudo = compute_pseudo_energy(energy, f_max, lam, self.config)
                info.update({"lambda": lam, "pseudo_energy": pseudo})
                return energy, f_max, pseudo, info

            return energy, f_max, energy, info
        except Exception as e:
            return float(self.config.get("energy_limits", "max_valid_energy", default=100000.0)), 1e6, float(
                self.config.get("energy_limits", "max_valid_energy", default=100000.0)
            ), {"reason": "error", "msg": str(e)}

    def _penalty(self, reason: str):
        max_valid = float(self.config.get("energy_limits", "max_valid_energy", default=100000.0))
        reason_to_pen = {
            "below_surface": self.config.get("energy_limits", "penalty_below_surface", default=300.0),
            "too_high": self.config.get("energy_limits", "penalty_too_high", default=200.0),
            "out_bounds_x": self.config.get("energy_limits", "penalty_out_of_bounds", default=150.0),
            "out_bounds_y": self.config.get("energy_limits", "penalty_out_of_bounds", default=150.0),
        }
        pen = float(reason_to_pen.get(reason, 100.0))
        return pen, 1e6, min(max_valid, pen), {"reason": reason}

    def _collision_check(self, mol: Atoms) -> Tuple[bool, float, int]:
        safety = self.config.get("advanced", "safety_factor_collision", default=0.8)
        col_radius = self.config.get("search_parameters", "collision_check_radius", default=4.0)

        mol_pos = mol.get_positions()
        mol_sym = mol.get_chemical_symbols()
        surf_pos = self.surface_analyzer.surface_positions
        surf_ids = self.surface_analyzer.surface_indices
        surf_syms = self.surface.get_chemical_symbols()

        min_dist = float("inf")
        count = 0
        for i, (p, s) in enumerate(zip(mol_pos, mol_sym)):
            r_m = get_atomic_radius(s, self.config)
            dists = np.linalg.norm(surf_pos - p, axis=1)
            for j, d in enumerate(dists):
                if d >= col_radius:
                    continue
                surf_sym = surf_syms[surf_ids[j]]
                r_s = get_atomic_radius(surf_sym, self.config)
                min_dist = min(min_dist, float(d))
                if d < (r_m + r_s) * safety:
                    count += 1
        return count > 0, (2.0 if min_dist == float("inf") else min_dist), count


class LocalMinimizer:
    def __init__(self, surface: Atoms, evaluator: StructureEvaluator, config: ConfigLoader, logger: ConsoleLogger):
        self.surface = surface
        self.evaluator = evaluator
        self.config = config
        self.logger = logger
        self.calculator = create_mattersim_calculator()
        self.last_trace: List[Dict[str, float]] = []

    def minimize_individual(self, ind: Individual) -> Tuple[Optional[Atoms], float, float]:
        try:
            self.last_trace = []
            mol = apply_chromosome_to_molecule(self.evaluator.base_molecule, ind.chromosome, self.evaluator.torsion_manager)
            combined = self.surface + mol
            n_surf = len(self.surface)
            combined.set_constraint(FixAtoms(mask=[i < n_surf for i in range(len(combined))]))
            combined.set_calculator(self.calculator)
            fmax = self.config.get("local_minimization", "fmax", default=0.01)
            max_steps = self.config.get("local_minimization", "max_steps", default=200)
            log_every = int(self.config.get("local_minimization", "progress_log_interval", default=10))
            live_log = bool(self.config.get("local_minimization", "progress_log_enabled", default=True))
            t0 = _time.perf_counter()
            calls0 = get_mattersim_call_count()
            ms0 = get_mattersim_time()
            opt = LBFGS(combined, logfile=None)

            def _record_step():
                step = int(opt.get_number_of_steps())
                e = float(combined.get_potential_energy())
                forces = combined.get_forces()[n_surf:]
                f_max_step = float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
                self.last_trace.append({"step": step, "energy": e, "fmax": f_max_step})
                if live_log and log_every > 0 and (step == 0 or step % log_every == 0):
                    calls = get_mattersim_call_count() - calls0
                    t_ms = get_mattersim_time() - ms0
                    t_wall = _time.perf_counter() - t0
                    self.logger.info(
                        f"    BFGS step={step:03d}/{max_steps} E={e:.6f} fmax={f_max_step:.4f} "
                        f"calls={calls} t_ms={t_ms:.2f}s t_wall={t_wall:.2f}s"
                    )

            _record_step()
            opt.attach(_record_step, interval=1)
            opt.run(fmax=fmax, steps=max_steps)
            energy = float(combined.get_potential_energy())
            forces = combined.get_forces()[n_surf:]
            f_max = float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
            if not self.last_trace or self.last_trace[-1]["step"] != int(opt.get_number_of_steps()):
                self.last_trace.append({"step": int(opt.get_number_of_steps()), "energy": energy, "fmax": f_max})
            return combined.copy(), energy, f_max
        except Exception as e:
            self.logger.warning(f"Minimización falló: {e}")
            self.last_trace = []
            return None, float("inf"), 1e6

    def deduplicate(self, inds: List[Individual]) -> List[Individual]:
        if not self.config.get("local_minimization", "deduplication", default=True):
            n = self.config.get("local_minimization", "n_structures_to_minimize", default=5)
            return sorted(inds, key=lambda x: x.energy)[:n]

        tol_xyz = self.config.get("local_minimization", "dedup_tolerance_xyz", default=0.01)
        tol_rot = self.config.get("local_minimization", "dedup_tolerance_rot", default=0.1)
        tol_tor = self.config.get("local_minimization", "dedup_tolerance_torsions", default=0.2)
        n = self.config.get("local_minimization", "n_structures_to_minimize", default=5)
        out = []
        for cand in sorted(inds, key=lambda x: x.energy):
            is_dup = False
            for ref in out:
                d_xyz = np.max(np.abs(cand.chromosome[:3] - ref.chromosome[:3]))
                d_rot_deg = np.max(np.abs(np.degrees(cand.chromosome[3:6] - ref.chromosome[3:6])))
                d_tor = 0.0
                if len(cand.chromosome) > 6 and len(ref.chromosome) > 6:
                    d_tor = np.max(np.abs(cand.chromosome[6:] - ref.chromosome[6:]))
                if d_xyz < tol_xyz and d_rot_deg < tol_rot and d_tor < tol_tor:
                    is_dup = True
                    break
            if not is_dup:
                out.append(cand)
            if len(out) >= n:
                break
        return out


class FunnelGAHyper:
    def __init__(
        self,
        evaluator: StructureEvaluator,
        config: ConfigLoader,
        logger: ConsoleLogger,
        output_dir: str,
        plotter: Optional[EnergyPlotter] = None,
    ):
        self.evaluator = evaluator
        self.config = config
        self.logger = logger
        self.output_dir = output_dir
        self.plotter = plotter

        seed = config.get("advanced", "random_seed", default=42)
        np.random.seed(seed)
        random.seed(seed)

        self.population: List[Individual] = []
        self.history: List[Individual] = []
        self.best: Optional[Individual] = None
        self.cromosoma_file = os.path.join(output_dir, "all_cromosomas.csv")
        self.eval_trace_file = os.path.join(output_dir, "eval_trace.csv")
        self.generation_summary_file = os.path.join(output_dir, "generation_summary.csv")
        self.eval_trace_index = 0
        self.generation_stats: List[Dict[str, float]] = []
        self._prev_gen_xyz_set: Optional[set] = None
        self.ga_structures_dir = os.path.join(output_dir, "ga_estructuras")
        Path(self.ga_structures_dir).mkdir(parents=True, exist_ok=True)
        self.structures_dir = None
        if config.get("local_minimization", "save_all_structures", default=True):
            self.structures_dir = os.path.join(output_dir, "todas_estructuras")
            Path(self.structures_dir).mkdir(parents=True, exist_ok=True)
        self._init_chromosome_csv()
        self._init_eval_trace_csv()
        self._init_generation_summary_csv()

    def _mutation_schedule(self, progress: float, bounds: Dict[str, float]) -> Dict[str, float]:
        mu0 = self.config.get("genetic_operators", "initial_mutation_rate", default=0.9)
        muf = self.config.get("genetic_operators", "final_mutation_rate", default=0.1)
        mutation_rate = float(mu0 + (muf - mu0) * progress)

        s0 = self.config.get("genetic_operators", "mutation_step_scale_initial", default=1.0)
        sf = self.config.get("genetic_operators", "mutation_step_scale_final", default=1.0)
        sexp = self.config.get("genetic_operators", "mutation_step_scale_exponent", default=1.0)
        p = max(0.0, min(1.0, progress))
        p = p**sexp
        step_scale = float(s0 + (sf - s0) * p)

        span_x = bounds["x_max"] - bounds["x_min"]
        span_y = bounds["y_max"] - bounds["y_min"]
        span_z = bounds["z_max"] - bounds["z_min"]
        return {
            "mutation_rate": mutation_rate,
            "step_scale": step_scale,
            "sigma_x": float(0.15 * span_x * step_scale),
            "sigma_y": float(0.15 * span_y * step_scale),
            "sigma_z": float(0.15 * span_z * step_scale),
            "sigma_rot": float(0.30 * step_scale),
        }

    def _log_generation_summary(
        self,
        generation: int,
        cycle: int,
        bounds: Dict[str, float],
        progress: float,
        runtime: Optional[Dict[str, float]] = None,
    ):
        if not self.population:
            return
        energies = np.array([p.energy for p in self.population], dtype=float)
        fitness = np.array([p.fitness for p in self.population], dtype=float)
        n_valid = int(sum(1 for p in self.population if p.info.get("reason", "ok") == "ok"))
        n_penalized = int(len(self.population) - n_valid)
        reasons: Dict[str, int] = {}
        for p in self.population:
            reason = p.info.get("reason", "ok")
            reasons[reason] = reasons.get(reason, 0) + 1

        top5 = sorted(self.population, key=lambda x: x.energy)[:5]
        top5_str = ", ".join(f"{x.energy:.4f}" for x in top5)
        xyz = np.array([p.chromosome[:3] for p in self.population], dtype=float)
        xyz_key = [tuple(np.round(v, 8)) for v in xyz]
        xyz_set = set(xyz_key)
        unique_xyz = len(xyz_set)
        repeated_vs_prev_pct = 0.0
        if self._prev_gen_xyz_set is not None and len(xyz_key) > 0:
            repeated_vs_prev = sum(1 for k in xyz_key if k in self._prev_gen_xyz_set)
            repeated_vs_prev_pct = 100.0 * repeated_vs_prev / len(xyz_key)
        self._prev_gen_xyz_set = xyz_set

        eps = 1e-8
        edge_x_pct = 100.0 * float(np.mean((np.abs(xyz[:, 0] - bounds["x_min"]) < eps) | (np.abs(xyz[:, 0] - bounds["x_max"]) < eps)))
        edge_y_pct = 100.0 * float(np.mean((np.abs(xyz[:, 1] - bounds["y_min"]) < eps) | (np.abs(xyz[:, 1] - bounds["y_max"]) < eps)))
        edge_z_pct = 100.0 * float(np.mean((np.abs(xyz[:, 2] - bounds["z_min"]) < eps) | (np.abs(xyz[:, 2] - bounds["z_max"]) < eps)))

        sched = self._mutation_schedule(progress, bounds)
        best_by_energy = min(self.population, key=lambda x: x.energy)

        stats = {
            "cycle": int(cycle),
            "generation": int(generation),
            "size": int(len(self.population)),
            "n_valid": n_valid,
            "n_penalized": n_penalized,
            "bestE": float(np.min(energies)),
            "medianE": float(np.median(energies)),
            "meanE": float(np.mean(energies)),
            "worstE": float(np.max(energies)),
            "fit_best": float(np.min(fitness)),
            "p25E": float(np.percentile(energies, 25)),
            "p75E": float(np.percentile(energies, 75)),
            "best_x": float(best_by_energy.chromosome[0]),
            "best_y": float(best_by_energy.chromosome[1]),
            "best_z": float(best_by_energy.chromosome[2]),
            "best_rx": float(best_by_energy.chromosome[3]),
            "best_ry": float(best_by_energy.chromosome[4]),
            "best_rz": float(best_by_energy.chromosome[5]),
            "unique_xyz": int(unique_xyz),
            "repeated_vs_prev_pct": float(repeated_vs_prev_pct),
            "edge_x_pct": float(edge_x_pct),
            "edge_y_pct": float(edge_y_pct),
            "edge_z_pct": float(edge_z_pct),
            "mutation_rate": float(sched["mutation_rate"]),
            "step_scale": float(sched["step_scale"]),
            "sigma_x": float(sched["sigma_x"]),
            "sigma_y": float(sched["sigma_y"]),
            "sigma_z": float(sched["sigma_z"]),
            "sigma_rot": float(sched["sigma_rot"]),
            "ok_count": int(reasons.get("ok", 0)),
            "collision_count": int(reasons.get("collision", 0)),
            "below_surface_count": int(reasons.get("below_surface", 0)),
            "too_high_count": int(reasons.get("too_high", 0)),
            "out_bounds_x_count": int(reasons.get("out_bounds_x", 0)),
            "out_bounds_y_count": int(reasons.get("out_bounds_y", 0)),
            "error_count": int(reasons.get("error", 0)),
        }
        if runtime is not None:
            stats.update(
                {
                    "gen_calls": int(runtime.get("gen_calls", 0)),
                    "gen_mattersim_s": float(runtime.get("gen_mattersim_s", 0.0)),
                    "gen_wall_s": float(runtime.get("gen_wall_s", 0.0)),
                }
            )
        else:
            stats.update({"gen_calls": 0, "gen_mattersim_s": 0.0, "gen_wall_s": 0.0})
        self.generation_stats.append(stats)
        self._append_generation_summary_csv(stats)

        self.logger.info(
            f"[C{cycle} G{generation}] validos={n_valid}/{len(self.population)} "
            f"E_best={np.min(energies):.6f} E_med={np.median(energies):.6f} E_worst={np.max(energies):.6f} "
            f"fit_best={np.min(fitness):.6f} uniq_xyz={unique_xyz}/{len(self.population)} "
            f"rep_prev={repeated_vs_prev_pct:.1f}% step={sched['step_scale']:.3f} "
            f"calls={stats['gen_calls']} t_ms={stats['gen_mattersim_s']:.2f}s t_wall={stats['gen_wall_s']:.2f}s"
        )
        self.logger.info(f"[C{cycle} G{generation}] top5_energia=[{top5_str}]")
        reason_summary = ", ".join(f"{k}:{v}" for k, v in sorted(reasons.items(), key=lambda x: (-x[1], x[0])))
        self.logger.info(f"[C{cycle} G{generation}] razones={reason_summary}")

    def _init_chromosome_csv(self):
        n_torsions = len(self.evaluator.torsion_manager.torsions) if self.evaluator.torsion_manager else 0
        with open(self.cromosoma_file, "w", encoding="utf-8") as f:
            header = "cycle,generation,index,energy,x,y,z,rx,ry,rz"
            for i in range(n_torsions):
                header += f",torsion_{i}"
            f.write(header + "\n")

    def _save_chromosomes_generation(self, cycle: int, generation: int):
        with open(self.cromosoma_file, "a", encoding="utf-8") as f:
            for idx, ind in enumerate(self.population):
                row = f"{cycle},{generation},{idx},{ind.energy:.8f},"
                row += ",".join(f"{x:.8f}" for x in ind.chromosome)
                f.write(row + "\n")

    def _init_eval_trace_csv(self):
        n_torsions = len(self.evaluator.torsion_manager.torsions) if self.evaluator.torsion_manager else 0
        with open(self.eval_trace_file, "w", encoding="utf-8") as f:
            header = "eval_id,cycle,generation,energy,fmax,fitness,reason,x,y,z,rx,ry,rz,lambda,pseudo_energy"
            for i in range(n_torsions):
                header += f",torsion_{i}"
            f.write(header + "\n")

    def _append_eval_trace(self, ind: Individual):
        reason = ind.info.get("reason", "ok")
        lam = ind.info.get("lambda")
        pseudo = ind.info.get("pseudo_energy")
        torsion_vals = ind.chromosome[6:]
        with open(self.eval_trace_file, "a", encoding="utf-8") as f:
            row = (
                f"{self.eval_trace_index},{ind.cycle},{ind.generation},{ind.energy:.8f},{ind.f_max:.8f},{ind.fitness:.8f},"
                f"{reason},{ind.chromosome[0]:.8f},{ind.chromosome[1]:.8f},{ind.chromosome[2]:.8f},"
                f"{ind.chromosome[3]:.8f},{ind.chromosome[4]:.8f},{ind.chromosome[5]:.8f},"
                f"{'' if lam is None else f'{float(lam):.8f}'},{'' if pseudo is None else f'{float(pseudo):.8f}'}"
            )
            for t in torsion_vals:
                row += f",{float(t):.8f}"
            f.write(row + "\n")
        self.eval_trace_index += 1

    def _init_generation_summary_csv(self):
        with open(self.generation_summary_file, "w", encoding="utf-8") as f:
            f.write(
                "cycle,generation,size,n_valid,n_penalized,bestE,medianE,meanE,worstE,fit_best,p25E,p75E,"
                "best_x,best_y,best_z,best_rx,best_ry,best_rz,unique_xyz,repeated_vs_prev_pct,"
                "edge_x_pct,edge_y_pct,edge_z_pct,mutation_rate,step_scale,sigma_x,sigma_y,sigma_z,sigma_rot,"
                "ok_count,collision_count,below_surface_count,too_high_count,out_bounds_x_count,out_bounds_y_count,error_count,"
                "gen_calls,gen_mattersim_s,gen_wall_s\n"
            )

    def _append_generation_summary_csv(self, stats: Dict[str, float]):
        fields = [
            "cycle", "generation", "size", "n_valid", "n_penalized", "bestE", "medianE", "meanE", "worstE", "fit_best",
            "p25E", "p75E", "best_x", "best_y", "best_z", "best_rx", "best_ry", "best_rz", "unique_xyz",
            "repeated_vs_prev_pct", "edge_x_pct", "edge_y_pct", "edge_z_pct", "mutation_rate", "step_scale",
            "sigma_x", "sigma_y", "sigma_z", "sigma_rot", "ok_count", "collision_count", "below_surface_count",
            "too_high_count", "out_bounds_x_count", "out_bounds_y_count", "error_count", "gen_calls",
            "gen_mattersim_s", "gen_wall_s",
        ]
        with open(self.generation_summary_file, "a", encoding="utf-8") as f:
            vals = []
            for k in fields:
                v = stats[k]
                if isinstance(v, float):
                    vals.append(f"{v:.8f}")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")

    def _plot_reasons_stacked_by_generation(self):
        if not self.generation_stats:
            return
        labels = [f"C{int(s['cycle'])}G{int(s['generation']):03d}" for s in self.generation_stats]
        x = np.arange(len(labels))
        cats = [
            ("ok_count", "ok"),
            ("collision_count", "collision"),
            ("below_surface_count", "below_surface"),
            ("too_high_count", "too_high"),
            ("out_bounds_x_count", "out_x"),
            ("out_bounds_y_count", "out_y"),
            ("error_count", "error"),
        ]
        fig, ax = plt.subplots(figsize=(15, 7))
        bottom = np.zeros(len(labels))
        colors = ["#2a9d8f", "#e76f51", "#f4a261", "#264653", "#8ab17d", "#577590", "#b56576"]
        for (key, lab), color in zip(cats, colors):
            y = np.array([s[key] for s in self.generation_stats], dtype=float)
            ax.bar(x, y, bottom=bottom, label=lab, color=color, alpha=0.9)
            bottom += y
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right")
        ax.set_ylabel("Numero de individuos")
        ax.set_title("Razones de evaluacion por generacion")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="best", ncol=4)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "06_reasons_stacked_by_generation.png"), dpi=150)
        plt.close()

    def _plot_xyz_boxplot_by_generation(self):
        if not os.path.exists(self.cromosoma_file):
            return
        by_gen = {}
        with open(self.cromosoma_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (int(row["cycle"]), int(row["generation"]))
                by_gen.setdefault(key, {"x": [], "y": [], "z": []})
                by_gen[key]["x"].append(float(row["x"]))
                by_gen[key]["y"].append(float(row["y"]))
                by_gen[key]["z"].append(float(row["z"]))
        if not by_gen:
            return
        keys = sorted(by_gen.keys())
        labels = [f"C{c}G{g:03d}" for c, g in keys]
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        for ax, axis in zip(axes, ["x", "y", "z"]):
            data = [by_gen[k][axis] for k in keys]
            ax.boxplot(data, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#bcdff5", edgecolor="#2b6a9b"))
            med = [float(np.median(d)) for d in data]
            ax.plot(np.arange(1, len(data) + 1), med, color="#d62828", marker="o", linewidth=1.5, label="mediana")
            ax.set_ylabel(axis)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best")
        axes[-1].set_xticks(np.arange(1, len(keys) + 1))
        axes[-1].set_xticklabels(labels, rotation=60, ha="right")
        axes[-1].set_xlabel("Ciclo-Generacion")
        fig.suptitle("Distribucion XYZ por generacion")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "07_xyz_boxplot_by_generation.png"), dpi=150)
        plt.close()

    def _plot_diversity_metrics_by_generation(self):
        if not self.generation_stats:
            return
        labels = [f"C{int(s['cycle'])}G{int(s['generation']):03d}" for s in self.generation_stats]
        x = np.arange(len(labels))
        uniq_pct = [100.0 * (s["unique_xyz"] / max(1, s["size"])) for s in self.generation_stats]
        rep_prev = [s["repeated_vs_prev_pct"] for s in self.generation_stats]
        edge_x = [s["edge_x_pct"] for s in self.generation_stats]
        edge_y = [s["edge_y_pct"] for s in self.generation_stats]
        edge_z = [s["edge_z_pct"] for s in self.generation_stats]

        fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
        axes[0].plot(x, uniq_pct, "-o", label="unique_xyz %")
        axes[0].plot(x, rep_prev, "-o", label="repeated_vs_prev %")
        axes[0].set_ylabel("Porcentaje")
        axes[0].set_title("Metricas de diversidad por generacion")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="best")

        axes[1].plot(x, edge_x, "-o", label="edge_x %")
        axes[1].plot(x, edge_y, "-o", label="edge_y %")
        axes[1].plot(x, edge_z, "-o", label="edge_z %")
        axes[1].set_ylabel("Porcentaje")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(loc="best")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=60, ha="right")
        axes[1].set_xlabel("Ciclo-Generacion")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "08_diversity_metrics_by_generation.png"), dpi=150)
        plt.close()

    def _plot_rot_torsion_dispersion_by_generation(self):
        if not os.path.exists(self.cromosoma_file):
            return
        by_gen = {}
        torsion_cols: List[str] = []
        with open(self.cromosoma_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            torsion_cols = [c for c in (reader.fieldnames or []) if c.startswith("torsion_")]
            for row in reader:
                key = (int(row["cycle"]), int(row["generation"]))
                by_gen.setdefault(key, {"rx": [], "ry": [], "rz": [], "torsion_vals": []})
                by_gen[key]["rx"].append(float(row["rx"]))
                by_gen[key]["ry"].append(float(row["ry"]))
                by_gen[key]["rz"].append(float(row["rz"]))
                if torsion_cols:
                    by_gen[key]["torsion_vals"].append([float(row[c]) for c in torsion_cols])
        if not by_gen:
            return

        keys = sorted(by_gen.keys())
        labels = [f"C{c}G{g:03d}" for c, g in keys]
        x = np.arange(len(keys))
        rot_std = {"rx": [], "ry": [], "rz": []}
        tors_std = []
        for k in keys:
            rx_deg = np.degrees(np.array(by_gen[k]["rx"], dtype=float))
            ry_deg = np.degrees(np.array(by_gen[k]["ry"], dtype=float))
            rz_deg = np.degrees(np.array(by_gen[k]["rz"], dtype=float))
            rot_std["rx"].append(float(np.std(rx_deg)))
            rot_std["ry"].append(float(np.std(ry_deg)))
            rot_std["rz"].append(float(np.std(rz_deg)))
            if torsion_cols and by_gen[k]["torsion_vals"]:
                tor = np.array(by_gen[k]["torsion_vals"], dtype=float)
                tors_std.append(float(np.mean(np.std(tor, axis=0))))
            else:
                tors_std.append(0.0)

        fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
        axes[0].plot(x, rot_std["rx"], "-o", label="std(rx) deg")
        axes[0].plot(x, rot_std["ry"], "-o", label="std(ry) deg")
        axes[0].plot(x, rot_std["rz"], "-o", label="std(rz) deg")
        axes[0].set_ylabel("Desv. estandar (deg)")
        axes[0].set_title("Dispersion angular por generacion")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="best")

        axes[1].plot(x, tors_std, "-o", label="std torsion media (deg)")
        axes[1].set_ylabel("Desv. estandar (deg)")
        axes[1].set_xlabel("Ciclo-Generacion")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=60, ha="right")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(loc="best")
        if not torsion_cols:
            axes[1].text(0.01, 0.9, "Sin torsiones detectadas", transform=axes[1].transAxes)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "09_rot_torsion_dispersion_by_generation.png"), dpi=150)
        plt.close()

    def _plot_runtime_calls_by_generation(self):
        if not self.generation_stats:
            return
        labels = [f"C{int(s['cycle'])}G{int(s['generation']):03d}" for s in self.generation_stats]
        x = np.arange(len(labels))
        calls = [float(s.get("gen_calls", 0.0)) for s in self.generation_stats]
        t_ms = [float(s.get("gen_mattersim_s", 0.0)) for s in self.generation_stats]
        t_wall = [float(s.get("gen_wall_s", 0.0)) for s in self.generation_stats]

        fig, ax1 = plt.subplots(figsize=(15, 7))
        ax1.bar(x, calls, color="#4c78a8", alpha=0.6, label="MatterSim calls")
        ax1.set_ylabel("Calls")
        ax1.grid(True, axis="y", alpha=0.25)

        ax2 = ax1.twinx()
        ax2.plot(x, t_ms, "-o", color="#f58518", label="MatterSim s")
        ax2.plot(x, t_wall, "-o", color="#54a24b", label="Wall s")
        ax2.set_ylabel("Segundos")

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=60, ha="right")
        ax1.set_xlabel("Ciclo-Generacion")
        ax1.set_title("Costo computacional por generacion")

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "10_runtime_calls_by_generation.png"), dpi=150)
        plt.close()

    def generate_phase1_reports(self):
        self._plot_reasons_stacked_by_generation()
        self._plot_xyz_boxplot_by_generation()
        self._plot_diversity_metrics_by_generation()

    def generate_phase2_reports(self):
        self._plot_rot_torsion_dispersion_by_generation()
        self._plot_runtime_calls_by_generation()

    def _save_structure(self, chromosome: np.ndarray, generation: int, pop_idx: int, cycle: int, energy: float):
        if not self.structures_dir:
            return
        try:
            mol = apply_chromosome_to_molecule(self.evaluator.base_molecule, chromosome, self.evaluator.torsion_manager)
            combined = self.evaluator.surface + mol
            filename = os.path.join(
                self.structures_dir,
                f"estructura_C{cycle}G{generation:03d}_pop{pop_idx:03d}_E{energy:.2f}.cif",
            )
            ase_write(filename, combined)
        except Exception:
            pass

    def _save_generation_best(self, best_ind: Individual, cycle: int, generation: int):
        try:
            mol = apply_chromosome_to_molecule(self.evaluator.base_molecule, best_ind.chromosome, self.evaluator.torsion_manager)
            combined = self.evaluator.surface + mol
            filename = os.path.join(self.ga_structures_dir, f"C{cycle}_gen_{generation:02d}_E{best_ind.energy:.2f}.cif")
            ase_write(filename, combined)
        except Exception:
            pass

    def _expand_generations(self):
        raw = self.config.get("population_strategy", "generations", default=[])
        out = []
        for g in raw:
            gen = g["generation"]
            if isinstance(gen, str) and "-" in gen:
                a, b = map(int, gen.split("-"))
                for k in range(a, b + 1):
                    out.append({"generation": k, "size": int(g["size"]), "elite_fraction": float(g["elite_fraction"])})
            else:
                out.append({"generation": int(gen), "size": int(g["size"]), "elite_fraction": float(g["elite_fraction"])})
        return out

    def _random_chromosome(self, bounds: Dict[str, float], n_torsions: int) -> np.ndarray:
        xyz = np.array(
            [
                np.random.uniform(bounds["x_min"], bounds["x_max"]),
                np.random.uniform(bounds["y_min"], bounds["y_max"]),
                np.random.uniform(bounds["z_min"], bounds["z_max"]),
            ]
        )
        rot = np.random.uniform(0, 2 * np.pi, 3)
        tmin = self.config.get("torsions", "torsion_bounds_min", default=-180.0)
        tmax = self.config.get("torsions", "torsion_bounds_max", default=180.0)
        tors = np.random.uniform(tmin, tmax, n_torsions) if n_torsions > 0 else np.array([])
        return np.concatenate([xyz, rot, tors])

    def _evaluate_individual(self, chromosome: np.ndarray, generation: int, total_gens: int, cycle: int) -> Individual:
        e, f, fit, info = self.evaluator.evaluate(chromosome, generation, total_gens)
        if self.plotter is not None:
            self.plotter.add_evaluation(e, generation, cycle)
        ind = Individual(chromosome=chromosome.copy(), energy=e, f_max=f, fitness=fit, generation=generation, cycle=cycle, info=info)
        self.history.append(ind.copy())
        self._append_eval_trace(ind)
        return ind

    def _mutate(self, chrom: np.ndarray, bounds: Dict[str, float], progress: float) -> np.ndarray:
        out = chrom.copy()
        sched = self._mutation_schedule(progress, bounds)
        mutation_rate = sched["mutation_rate"]
        step_scale = sched["step_scale"]
        sigma_x = sched["sigma_x"]
        sigma_y = sched["sigma_y"]
        sigma_z = sched["sigma_z"]
        sigma_rot = sched["sigma_rot"]
        for i in range(len(out)):
            if np.random.rand() >= mutation_rate:
                continue
            if i == 0:
                out[i] = np.clip(out[i] + np.random.normal(0, sigma_x), bounds["x_min"], bounds["x_max"])
            elif i == 1:
                out[i] = np.clip(out[i] + np.random.normal(0, sigma_y), bounds["y_min"], bounds["y_max"])
            elif i == 2:
                out[i] = np.clip(out[i] + np.random.normal(0, sigma_z), bounds["z_min"], bounds["z_max"])
            elif i < 6:
                out[i] = (out[i] + np.random.normal(0, sigma_rot)) % (2 * np.pi)
            else:
                strength = self.config.get("torsions", "torsion_mutation_strength", default=25.0)
                if np.random.rand() < self.config.get("torsions", "torsion_mutation_rate", default=0.5):
                    out[i] += np.random.normal(0, strength * step_scale)
        return out

    def run_cycle(self, cycle: int, seed_chromosomes: Optional[List[np.ndarray]] = None) -> List[Individual]:
        gen_cfg = self._expand_generations()
        total_gens = len(gen_cfg)
        bounds = self.evaluator.surface_analyzer.get_bounds()
        n_tors = len(self.evaluator.torsion_manager.torsions) if self.evaluator.torsion_manager else 0

        for idx, g in enumerate(gen_cfg):
            gen = g["generation"]
            size = g["size"]
            elite_fraction = g["elite_fraction"]
            gen_t0 = _time.perf_counter()
            gen_calls0 = get_mattersim_call_count()
            gen_ms0 = get_mattersim_time()
            self.logger.info(f"Ciclo {cycle} Gen {gen}: size={size}, elite={elite_fraction:.2f}")
            if self.config.get("force_guidance", "enabled", default=False):
                lam = compute_adaptive_lambda(idx, max(1, total_gens), self.config)
                self.logger.info(f"Ciclo {cycle} Gen {gen}: lambda_force={lam:+.5f}")

            if idx == 0:
                self.population = []
                seeds = seed_chromosomes or []
                total_new = size
                progress_step = max(1, total_new // 10)
                for s in seeds[:size]:
                    ind = self._evaluate_individual(s, gen, total_gens, cycle)
                    self.population.append(ind)
                    self._save_structure(s, gen, len(self.population) - 1, cycle, ind.energy)
                    if len(self.population) % progress_step == 0 or len(self.population) == total_new:
                        self.logger.info(f"C{cycle} G{gen}: progreso {len(self.population)}/{total_new}")
                for _ in range(size - len(self.population)):
                    c = self._random_chromosome(bounds, n_tors)
                    ind = self._evaluate_individual(c, gen, total_gens, cycle)
                    self.population.append(ind)
                    self._save_structure(c, gen, len(self.population) - 1, cycle, ind.energy)
                    if len(self.population) % progress_step == 0 or len(self.population) == total_new:
                        self.logger.info(f"C{cycle} G{gen}: progreso {len(self.population)}/{total_new}")
            else:
                self.population.sort(key=lambda x: x.fitness)
                n_elite = max(1, int(size * elite_fraction))
                elites = [x.copy() for x in self.population[:n_elite]]
                new_pop = elites[:]
                progress_step = max(1, size // 10)

                if self.config.get("diversity_injection", "enabled", default=False):
                    freq = self.config.get("diversity_injection", "injection_frequency", default=3)
                    rate = self.config.get("diversity_injection", "injection_rate", default=0.15)
                    if gen > 1 and gen % freq == 0:
                        n_inj = max(1, int(size * rate))
                        for _ in range(n_inj):
                            c = self._random_chromosome(bounds, n_tors)
                            ind = self._evaluate_individual(c, gen, total_gens, cycle)
                            new_pop.append(ind)
                            self._save_structure(c, gen, len(new_pop) - 1, cycle, ind.energy)
                            if len(new_pop) % progress_step == 0 or len(new_pop) == size:
                                self.logger.info(f"C{cycle} G{gen}: progreso {len(new_pop)}/{size}")

                progress = idx / max(1, total_gens - 1)
                cross = self.config.get("genetic_operators", "crossover_rate", default=0.5)
                while len(new_pop) < size:
                    if np.random.rand() < cross and len(elites) > 1:
                        p1, p2 = random.sample(elites, 2)
                        cp = np.random.randint(1, len(p1.chromosome))
                        child = np.concatenate([p1.chromosome[:cp], p2.chromosome[cp:]])
                    else:
                        p = random.choice(elites)
                        child = p.chromosome.copy()
                    child = self._mutate(child, bounds, progress)
                    ind = self._evaluate_individual(child, gen, total_gens, cycle)
                    new_pop.append(ind)
                    self._save_structure(child, gen, len(new_pop) - 1, cycle, ind.energy)
                    if len(new_pop) % progress_step == 0 or len(new_pop) == size:
                        self.logger.info(f"C{cycle} G{gen}: progreso {len(new_pop)}/{size}")

                self.population = new_pop[:size]

            self.population.sort(key=lambda x: x.fitness)
            if self.best is None or self.population[0].fitness < self.best.fitness:
                self.best = self.population[0].copy()
            self.logger.info(f"Mejor Gen {gen}: E={self.population[0].energy:.6f} fit={self.population[0].fitness:.6f}")
            progress = idx / max(1, total_gens - 1)
            runtime = {
                "gen_calls": get_mattersim_call_count() - gen_calls0,
                "gen_mattersim_s": get_mattersim_time() - gen_ms0,
                "gen_wall_s": _time.perf_counter() - gen_t0,
            }
            self._log_generation_summary(gen, cycle, bounds, progress, runtime=runtime)
            self._save_generation_best(self.population[0], cycle, gen)
            self._save_chromosomes_generation(cycle, gen)

        return self.population


def extract_elite(history: List[Individual], n_elite: int = 15) -> List[np.ndarray]:
    return [x.chromosome.copy() for x in sorted(history, key=lambda x: x.energy)[:n_elite]]


def save_bfgs_trace_csv(path: str, trace: List[Dict[str, float]]):
    if not trace:
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write("step,energy,fmax\n")
        for row in trace:
            f.write(f"{int(row['step'])},{float(row['energy']):.8f},{float(row['fmax']):.8f}\n")


def plot_bfgs_traces(trace_records: List[Dict[str, object]], output_dir: str):
    if not trace_records:
        return
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for rec in trace_records:
        label = str(rec.get("label", "trace"))
        tr = rec.get("trace", [])
        if not tr:
            continue
        x = [int(r["step"]) for r in tr]
        e = [float(r["energy"]) for r in tr]
        f = [float(r["fmax"]) for r in tr]
        axes[0].plot(x, e, marker="o", markersize=2.5, linewidth=1.2, alpha=0.9, label=label)
        axes[1].plot(x, f, marker="o", markersize=2.5, linewidth=1.2, alpha=0.9, label=label)

    axes[0].set_ylabel("Energia (eV)")
    axes[0].set_title("Trazas BFGS por estructura minimizada")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[1].set_ylabel("Fmax")
    axes[1].set_xlabel("Paso BFGS")
    axes[1].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "11_bfgs_traces_topN.png"), dpi=150)
    plt.close()


def build_dashboard_report(output_dir: str):
    summary_path = os.path.join(output_dir, "results_hyperga_yaml.json")
    if not os.path.exists(summary_path):
        summary_path = os.path.join(output_dir, "summary_acumulativo.json")
    gen_summary_path = os.path.join(output_dir, "generation_summary.csv")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    gen_rows = []
    if os.path.exists(gen_summary_path):
        with open(gen_summary_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            gen_rows = list(reader)

    kpi_html = ""
    if summary:
        kpi_html += f"<li><b>Best energy:</b> {summary.get('best_energy')}</li>"
        kpi_html += f"<li><b>Best fmax:</b> {summary.get('best_fmax')}</li>"
        kpi_html += f"<li><b>N evaluations:</b> {summary.get('n_evaluations')}</li>"
        kpi_html += f"<li><b>N cycles:</b> {summary.get('n_cycles')}</li>"
        kpi_html += f"<li><b>N torsions:</b> {summary.get('n_torsions')}</li>"

    gen_html = ""
    if gen_rows:
        last = gen_rows[-1]
        gen_html = (
            f"<li><b>Ultima generacion:</b> C{last.get('cycle')} G{last.get('generation')}</li>"
            f"<li><b>Validos:</b> {last.get('n_valid')}/{last.get('size')}</li>"
            f"<li><b>BestE (ultima gen):</b> {last.get('bestE')}</li>"
            f"<li><b>Calls (ultima gen):</b> {last.get('gen_calls')}</li>"
            f"<li><b>Wall s (ultima gen):</b> {last.get('gen_wall_s')}</li>"
        )

    plot_files = [
        "01_ga_evolution_multiycle.png",
        "02_best_energy_trend.png",
        "03_energy_distribution_multicycle.png",
        "04_minimization_comparison.png",
        "05_negative_energy_evolution.png",
        "06_reasons_stacked_by_generation.png",
        "07_xyz_boxplot_by_generation.png",
        "08_diversity_metrics_by_generation.png",
        "09_rot_torsion_dispersion_by_generation.png",
        "10_runtime_calls_by_generation.png",
        "11_bfgs_traces_topN.png",
    ]
    imgs = [p for p in plot_files if os.path.exists(os.path.join(output_dir, p))]
    imgs_html = "\n".join(
        [f"<h3>{img}</h3><img src=\"{img}\" alt=\"{img}\" style=\"max-width:100%;border:1px solid #ddd;\"/>" for img in imgs]
    )

    html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8"/>
  <title>GA Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h1 {{ margin-bottom: 8px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{ border: 1px solid #ddd; padding: 12px; border-radius: 8px; }}
  </style>
</head>
<body>
  <h1>GA Progressive Dashboard</h1>
  <div class="grid">
    <div class="card"><h2>KPI global</h2><ul>{kpi_html}</ul></div>
    <div class="card"><h2>KPI ultima generacion</h2><ul>{gen_html}</ul></div>
  </div>
  <hr/>
  {imgs_html}
</body>
</html>
"""
    with open(os.path.join(output_dir, "dashboard_report.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser(description="GA nuevo estilo HyperGA + YAML generations")
    parser.add_argument("config_file", help="YAML de configuración")
    parser.add_argument("--cycles", type=int, default=1, help="Número de ciclos (default 1)")
    parser.add_argument("--output-dir", type=str, default=None, help="Directorio de salida")
    args = parser.parse_args()

    logger = ConsoleLogger(verbose=True)
    cfg = ConfigLoader(args.config_file)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or cfg.get("logging", "output_directory", default="results")
    if cfg.get("logging", "use_timestamp", default=True) and args.output_dir is None:
        out_dir = f"{out_dir}_{timestamp}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    cif_dir = cfg.get("files", "cif_directory", default=".")
    surface_file = os.path.join(cif_dir, cfg.get("files", "surface_file"))
    molecule_file = os.path.join(cif_dir, cfg.get("files", "molecule_file"))
    surface = ase_read(surface_file)
    original_molecule = ase_read(molecule_file)

    evaluator = StructureEvaluator(surface, molecule_file, cfg, logger)
    plotter = EnergyPlotter(out_dir)
    ga = FunnelGAHyper(evaluator, cfg, logger, out_dir, plotter=plotter)
    minimizer = LocalMinimizer(surface, evaluator, cfg, logger)

    all_history: List[Individual] = []
    best_global = None
    extracted_pool: List[np.ndarray] = []
    energies_before_all: List[float] = []
    energies_after_all: List[float] = []
    minimized_all: List[Individual] = []
    bfgs_trace_records: List[Dict[str, object]] = []
    ga_structures_dir = os.path.join(out_dir, "ga_estructuras")
    bfgs_traces_dir = os.path.join(out_dir, "bfgs_traces")
    Path(ga_structures_dir).mkdir(parents=True, exist_ok=True)
    Path(bfgs_traces_dir).mkdir(parents=True, exist_ok=True)

    for cycle in range(1, args.cycles + 1):
        logger.info(f"\n=== CICLO {cycle}/{args.cycles} ===")
        seed = None
        if cycle > 1:
            seed = extracted_pool + extract_elite(all_history, n_elite=15)
            logger.info(f"Semillas ciclo {cycle}: {len(seed)}")

        pop = ga.run_cycle(cycle=cycle, seed_chromosomes=seed)
        all_history = ga.history.copy()

        if cfg.get("local_minimization", "enabled", default=True):
            to_min = minimizer.deduplicate(pop)
            logger.info(f"Minimización de {len(to_min)} estructuras")
            extracted_pool = []
            for i, ind in enumerate(to_min, 1):
                min_atoms, min_energy, min_fmax = minimizer.minimize_individual(ind)
                if min_atoms is None:
                    continue
                trace = [dict(t) for t in minimizer.last_trace]
                trace_label = f"C{cycle}_top{i:02d}"
                trace_path = os.path.join(bfgs_traces_dir, f"{trace_label}_trace.csv")
                save_bfgs_trace_csv(trace_path, trace)
                if trace:
                    bfgs_trace_records.append({"label": trace_label, "trace": trace})
                energies_before_all.append(float(ind.energy))
                energies_after_all.append(float(min_energy))
                try:
                    chrom, rmsd = extract_chromosome_from_structure(
                        original_molecule, min_atoms, len(surface), evaluator.torsion_manager
                    )
                    info = {"minimized": True, "rmsd_extract": rmsd}
                    extracted_ind = Individual(
                        chromosome=chrom,
                        energy=min_energy,
                        f_max=min_fmax,
                        fitness=min_energy,
                        generation=ind.generation,
                        cycle=cycle,
                        info=info,
                        minimized_atoms=min_atoms.copy(),
                    )
                    minimized_all.append(extracted_ind.copy())
                    extracted_pool.append(chrom.copy())
                    if best_global is None or min_energy < best_global.energy:
                        best_global = extracted_ind.copy()
                    out_path = os.path.join(ga_structures_dir, f"C{cycle}_minimized_{i:02d}_E{min_energy:.2f}.cif")
                    ase_write(out_path, min_atoms)
                    logger.info(f"  {i}. E={min_energy:.6f} eV | RMSD={rmsd:.4f} A")
                except Exception as e:
                    logger.warning(f"Extracción de cromosoma falló: {e}")

    if best_global is None and ga.best is not None:
        best_global = ga.best

    if best_global is None:
        logger.error("No se obtuvo estructura final.")
        sys.exit(1)

    best_path = os.path.join(ga_structures_dir, f"BEST_FINAL_E{best_global.energy:.2f}.cif")
    if best_global.minimized_atoms is not None:
        ase_write(best_path, best_global.minimized_atoms)
    else:
        best_mol = apply_chromosome_to_molecule(evaluator.base_molecule, best_global.chromosome, evaluator.torsion_manager)
        ase_write(best_path, surface + best_mol)

    results = {
        "best_energy": float(best_global.energy),
        "best_fmax": float(best_global.f_max),
        "best_chromosome": [float(x) for x in best_global.chromosome],
        "n_evaluations": evaluator.eval_count,
        "n_cycles": int(args.cycles),
        "n_torsions": int(len(evaluator.torsion_manager.torsions) if evaluator.torsion_manager else 0),
        "output_dir": out_dir,
        "timestamp": timestamp,
        "algorithm": "hyperga_yaml_population_new",
    }
    with open(os.path.join(out_dir, "results_hyperga_yaml.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "results_v2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    if minimized_all:
        minimized_sorted = sorted(minimized_all, key=lambda x: x.energy)
        for rank, ind in enumerate(minimized_sorted, 1):
            if ind.minimized_atoms is None:
                continue
            filename = os.path.join(ga_structures_dir, f"GLOBAL_minimized_{rank:02d}_E{ind.energy:.2f}.cif")
            ase_write(filename, ind.minimized_atoms)

    plotter.plot_ga_evolution()
    plotter.plot_best_energy_trend()
    plotter.plot_energy_distribution_per_gen()
    plotter.plot_negative_energy_evolution()
    plotter.plot_minimization_comparison(energies_before_all, energies_after_all)
    ga.generate_phase1_reports()
    ga.generate_phase2_reports()
    plot_bfgs_traces(bfgs_trace_records, out_dir)
    build_dashboard_report(out_dir)

    logger.info(f"Terminado. Mejor energia: {best_global.energy:.6f} eV")
    logger.info(f"Resultados: {out_dir}")


if __name__ == "__main__":
    main()
