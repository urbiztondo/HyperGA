#!/usr/bin/env python3
"""
run_experiment.py — hybridGA_app experiment runner with live progress tracking.

Wraps the GA_progresive_V5_app experiment_acumulativo logic with:
  • Per-evaluation energy logging to a progress JSON file
  • Periodic snapshot recording (best CIF per seed)
  • ConsoleLogger subclass that echoes lines to the progress file

Usage:
    python run_experiment.py config.yaml \\
        --molecule aspartic_acid.cif --surface Cu111.cif \\
        --progress-file /tmp/progress_abc123.json \\
        [same GA args as experiment_acumulativo.py]
"""

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time as _time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

# ── Ensure local modules are found ───────────────────────────────────────────
_HERE    = Path(__file__).parent
# molecular_optimizer_hyperga_yaml.py and experiment_acumulativo.py
# are bundled directly inside this directory.
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ── Progress tracker ──────────────────────────────────────────────────────────

class ProgressTracker:
    """Maintains experiment progress state and writes it atomically to a JSON file."""

    def __init__(self, progress_file: str | None):
        self._file = progress_file
        self.state = {
            "status":            "starting",
            "call_count":        0,
            "best_energy":       None,
            "energy_history":    [],      # [[call_count, energy], ...]
            "current_seed_idx":  0,
            "total_seeds":       1,
            "current_seed":      None,
            "log_lines":         [],
            "snapshots":         [],      # [{seed, energy, cif_path, n_surf}]
            "output_dir":        "",
            "returncode":        None,
        }

    # ── state mutators ────────────────────────────────────────────────────────

    def log_energy(self, call_n: int, energy: float):
        if math.isnan(energy):
            return
        self.state["call_count"] = call_n
        self.state["energy_history"].append([call_n, energy])
        if self.state["best_energy"] is None or energy < self.state["best_energy"]:
            self.state["best_energy"] = energy
        # Flush every 5 calls to limit I/O
        if call_n % 5 == 0:
            self.flush()

    def log_line(self, line: str):
        self.state["log_lines"].append(line)
        if len(self.state["log_lines"]) > 300:
            self.state["log_lines"] = self.state["log_lines"][-300:]
        self.flush()

    def set_seed(self, idx: int, seed: int, total: int):
        self.state["current_seed_idx"] = idx
        self.state["current_seed"]     = seed
        self.state["total_seeds"]      = total
        self.flush()

    def add_snapshot(self, seed: int, energy: float, cif_path: str, n_surf: int):
        self.state["snapshots"].append({
            "seed":     seed,
            "energy":   energy,
            "cif_path": str(cif_path),
            "n_surf":   n_surf,
        })
        self.flush()

    def set_status(self, status: str):
        self.state["status"] = status
        self.flush()

    def set_output_dir(self, out_dir: str):
        self.state["output_dir"] = str(out_dir)

    def set_returncode(self, rc: int):
        self.state["returncode"] = rc
        self.flush()

    # ── I/O ───────────────────────────────────────────────────────────────────

    def flush(self):
        if not self._file:
            return
        try:
            dir_path = os.path.dirname(self._file) or "."
            with tempfile.NamedTemporaryFile(
                mode="w", dir=dir_path, delete=False, suffix=".tmp", encoding="utf-8"
            ) as tf:
                json.dump(self.state, tf)
                tmp_path = tf.name
            os.replace(tmp_path, self._file)
        except Exception:
            pass


_tracker = ProgressTracker(None)  # will be configured in main()


# ── Patched MatterSim calculator ──────────────────────────────────────────────
# Import molecular_optimizer first so we can patch its module-level namespace.

import molecular_optimizer_hyperga_yaml as _mo  # noqa: E402

_ProgressCalc = None

try:
    from mattersim.forcefield import MatterSimCalculator as _BaseMSCalc  # type: ignore

    class _ProgressCalcImpl(_BaseMSCalc):
        """Like _TrueCountingCalc but also streams energies to ProgressTracker."""

        def calculate(self, atoms=None, properties=None, system_changes=None):
            _mo._mattersim_call_counter[0] += 1
            t0 = _time.perf_counter()
            super().calculate(
                atoms=atoms, properties=properties, system_changes=system_changes
            )
            _mo._mattersim_time_counter[0] += _time.perf_counter() - t0
            try:
                energy   = float(self.results.get("energy", float("nan")))
                call_n   = _mo._mattersim_call_counter[0]
                _tracker.log_energy(call_n, energy)
            except Exception:
                pass

    _ProgressCalc = _ProgressCalcImpl

except ImportError:
    pass  # MatterSim not available; will fail later at runtime

# Patch the factory in the module so StructureEvaluator picks up our version.
if _ProgressCalc is not None:
    _mo.create_mattersim_calculator = lambda: _ProgressCalc()


# ── Import V5 symbols ─────────────────────────────────────────────────────────

from ase.io import read as ase_read
from ase.io import write as ase_write
import yaml

from molecular_optimizer_hyperga_yaml import (  # noqa: E402
    ConfigLoader,
    FunnelGAHyper,
    LocalMinimizer,
    StructureEvaluator,
    apply_chromosome_to_molecule,
    get_mattersim_call_count,
    get_mattersim_time,
    reset_mattersim_call_count,
)

from experiment_acumulativo import (  # noqa: E402
    STRATEGIES,
    filter_diverse_pool,
    generate_face_seed_chromosomes,
    _pool_composition_str,
    _pool_to_json,
)


# ── Progress-aware ConsoleLogger ──────────────────────────────────────────────

class ProgressLogger:
    """Logger that prints to stdout AND stores lines in ProgressTracker."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def info(self, msg: str):
        line = f"[INFO] {msg}"
        if self.verbose:
            print(line, flush=True)
        _tracker.log_line(line)

    def warning(self, msg: str):
        line = f"[WARN] {msg}"
        if self.verbose:
            print(line, flush=True)
        _tracker.log_line(line)

    def error(self, msg: str):
        line = f"[ERROR] {msg}"
        if self.verbose:
            print(line, flush=True)
        _tracker.log_line(line)


# ── Population strategies (mirrors experiment_acumulativo) ────────────────────

def build_light_strategy():
    gens = [
        {"generation": 1, "size": 400, "elite_fraction": 0.10},
        {"generation": 2, "size": 200, "elite_fraction": 0.12},
        {"generation": 3, "size": 100, "elite_fraction": 0.15},
    ]
    for g in range(4, 16):
        gens.append({"generation": g, "size": 50, "elite_fraction": 0.20})
    return gens


def build_heavy_strategy():
    gens = [
        {"generation": 1, "size": 800, "elite_fraction": 0.10},
        {"generation": 2, "size": 400, "elite_fraction": 0.10},
        {"generation": 3, "size": 200, "elite_fraction": 0.10},
        {"generation": 4, "size": 150, "elite_fraction": 0.10},
        {"generation": 5, "size": 100, "elite_fraction": 0.10},
    ]
    for g in range(6, 16):
        gens.append({"generation": g, "size": 60, "elite_fraction": 0.15})
    return gens


_STRATEGIES = {"light": build_light_strategy, "heavy": build_heavy_strategy}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _tracker

    parser = argparse.ArgumentParser(
        description="hybridGA_app — GA experiment runner with live progress tracking."
    )
    parser.add_argument("config_file", help="YAML base configuration file")

    # Progress tracking (new)
    parser.add_argument(
        "--progress-file", default=None,
        help="Path to write live progress JSON (used by the web app)"
    )

    # System
    parser.add_argument("--molecule", required=True)
    parser.add_argument("--surface",  required=True)
    parser.add_argument("--data-dir", default="data")

    # Seeds
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[5806, 34436, 40255, 50994, 53575,
                 55625, 62968, 64191, 67513, 99846],
    )

    # Strategy
    parser.add_argument("--strategy", choices=["light", "heavy"], default="light")

    # BFGS
    parser.add_argument("--n-top",          type=int,   default=5)
    parser.add_argument("--bfgs-max-steps", type=int,   default=200)

    # Pool
    parser.add_argument("--pool-size",      type=int,   default=20)
    parser.add_argument("--pool-min-xyz",   type=float, default=1.0)
    parser.add_argument("--pool-min-rot",   type=float, default=20.0)
    parser.add_argument("--pool-min-tor",   type=float, default=20.0)

    # Extended diversity
    parser.add_argument("--face-element-diversity",  action="store_true")
    parser.add_argument("--orientation-sectors",     type=int, default=0, metavar="K")
    parser.add_argument("--face-seed-per-element",   type=int, default=0, metavar="N")
    parser.add_argument("--face-seed-max-tries",     type=int, default=50, metavar="F")

    parser.add_argument("--output-dir", default=None)

    args = parser.parse_args()

    # ── Configure progress tracker ────────────────────────────────────────────
    _tracker = ProgressTracker(args.progress_file)
    _tracker.set_status("starting")

    n_seeds     = len(args.seeds)
    strategy_fn = _STRATEGIES[args.strategy]
    pool_active = args.pool_size > 0
    face_div    = args.face_element_diversity
    n_sectors   = args.orientation_sectors

    # ── Output directory ──────────────────────────────────────────────────────
    reset_mattersim_call_count()
    t_total_start = _time.perf_counter()

    logger  = ProgressLogger(verbose=True)
    mol_tag = os.path.splitext(args.molecule)[0]
    sur_tag = os.path.splitext(args.surface)[0]
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or f"exp_{mol_tag}_{sur_tag}_{ts}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir, "runs").mkdir(parents=True, exist_ok=True)
    Path(out_dir, "minimizados_globales").mkdir(parents=True, exist_ok=True)
    Path(out_dir, "pool_evolution").mkdir(parents=True, exist_ok=True)

    _tracker.set_output_dir(out_dir)
    _tracker.set_status("running")
    _tracker.flush()

    logger.info(
        f"\nExperimento hybridGA"
        f"\n  Sistema    : {mol_tag} / {sur_tag}"
        f"\n  Estrategia : {args.strategy}  |  Semillas: {n_seeds}"
        f"\n  Pool       : {'size=' + str(args.pool_size) if pool_active else 'DESACTIVADO'}"
        f"\n  Salida     : {out_dir}"
    )

    # ── Load config ───────────────────────────────────────────────────────────
    base_cfg = ConfigLoader(args.config_file)
    base_cfg.config.setdefault("files", {})
    base_cfg.config["files"]["cif_directory"] = args.data_dir
    base_cfg.config["files"]["molecule_file"]  = args.molecule
    base_cfg.config["files"]["surface_file"]   = args.surface

    with open(os.path.join(out_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg.config, f, sort_keys=False)

    # ── GA phase ──────────────────────────────────────────────────────────────
    calls_before_ga = get_mattersim_call_count()
    ms_before_ga    = get_mattersim_time()
    t_ga_start      = _time.perf_counter()

    accumulated_pool     = []
    all_final_population = []
    _ref_molecule        = None
    _ref_torsion_manager = None
    _ref_bounds          = None
    _ref_n_tors          = 0
    _face_seeds          = {}

    for i, seed in enumerate(args.seeds, 1):
        _tracker.set_seed(i, seed, n_seeds)

        run_dir = os.path.join(out_dir, "runs", f"seed_{seed}")
        Path(run_dir).mkdir(parents=True, exist_ok=True)

        cfg = copy.deepcopy(base_cfg)
        cfg.config.setdefault("population_strategy", {})["generations"] = strategy_fn()
        cfg.config["advanced"]["random_seed"]            = seed
        cfg.config["local_minimization"]["enabled"]      = False
        cfg.config.setdefault("logging", {})["output_directory"] = run_dir
        cfg.config["logging"]["use_timestamp"]                    = False

        cif_dir       = cfg.get("files", "cif_directory", default=".")
        surface_file  = os.path.join(cif_dir, cfg.get("files", "surface_file"))
        molecule_file = os.path.join(cif_dir, cfg.get("files", "molecule_file"))

        seed_chrs = [ind.chromosome.copy() for ind in accumulated_pool]
        for elem, chrs in _face_seeds.items():
            seed_chrs.extend(chrs)

        logger.info(
            f"\n[RUN {i}/{n_seeds}] semilla={seed}  pool_heredado={len(accumulated_pool)}"
        )

        evaluator = StructureEvaluator(ase_read(surface_file), molecule_file, cfg, logger)
        ga        = FunnelGAHyper(evaluator, cfg, logger, run_dir)
        final_pop = ga.run_cycle(cycle=1, seed_chromosomes=seed_chrs if seed_chrs else None)

        # Cache references for diversity computations
        if _ref_molecule is None:
            _ref_molecule        = evaluator.base_molecule
            _ref_torsion_manager = evaluator.torsion_manager
            _ref_bounds          = evaluator.surface_analyzer.get_bounds()
            _ref_n_tors = (
                len(evaluator.torsion_manager.torsions)
                if evaluator.torsion_manager else 0
            )
            if args.face_seed_per_element > 0:
                rng_seed = np.random.default_rng(args.seeds[0])
                _face_seeds = generate_face_seed_chromosomes(
                    _ref_molecule, _ref_torsion_manager,
                    _ref_bounds, _ref_n_tors,
                    n_per_element    = args.face_seed_per_element,
                    max_tries_factor = args.face_seed_max_tries,
                    rng              = rng_seed,
                )

        for ind in final_pop:
            ind.info["seed"] = seed
            all_final_population.append(ind.copy())

        # ── Write best structure of this seed ──────────────────────────────
        best = sorted(final_pop, key=lambda x: x.energy)[0]
        mol  = apply_chromosome_to_molecule(
            evaluator.base_molecule, best.chromosome, evaluator.torsion_manager
        )
        best_cif = os.path.join(run_dir, f"BEST_seed_{seed}_E{best.energy:.4f}.cif")
        ase_write(best_cif, evaluator.surface + mol)
        _tracker.add_snapshot(
            seed        = seed,
            energy      = float(best.energy),
            cif_path    = best_cif,
            n_surf      = len(evaluator.surface),
        )
        logger.info(f"  Snapshot → {best_cif}  E={best.energy:.4f}")

        # ── Update accumulated pool ────────────────────────────────────────
        if pool_active:
            combined = sorted(
                accumulated_pool + [ind.copy() for ind in final_pop],
                key=lambda x: x.energy,
            )
            accumulated_pool = filter_diverse_pool(
                combined, args.pool_size,
                args.pool_min_xyz, args.pool_min_rot, args.pool_min_tor,
                base_molecule   = _ref_molecule        if (face_div or n_sectors) else None,
                torsion_manager = _ref_torsion_manager if (face_div or n_sectors) else None,
                face_diversity  = face_div,
                n_sectors       = n_sectors,
            )
            logger.info(
                f"  Pool → {len(accumulated_pool)} individuos\n"
                + _pool_composition_str(accumulated_pool, n_sectors)
            )
            with open(
                os.path.join(out_dir, "pool_evolution", f"after_seed_{seed}.json"),
                "w", encoding="utf-8",
            ) as f:
                json.dump(
                    {"seed": seed, "run_index": i,
                     "pool": _pool_to_json(accumulated_pool, n_sectors)},
                    f, indent=2,
                )

    t_ga_end = _time.perf_counter()
    calls_ga = get_mattersim_call_count() - calls_before_ga
    ms_ga    = get_mattersim_time() - ms_before_ga

    # ── BFGS phase ────────────────────────────────────────────────────────────
    _tracker.set_status("bfgs")

    all_final_population.sort(key=lambda x: x.energy)
    if pool_active and accumulated_pool:
        top_n = accumulated_pool[:args.n_top]
    else:
        top_n = all_final_population[:args.n_top]

    logger.info(f"\nBFGS sobre top-{args.n_top} estructuras...")

    calls_before_bfgs = get_mattersim_call_count()
    ms_before_bfgs    = get_mattersim_time()
    t_bfgs_start      = _time.perf_counter()

    cif_dir       = base_cfg.get("files", "cif_directory", default=".")
    surface_file  = os.path.join(cif_dir, base_cfg.get("files", "surface_file"))
    molecule_file = os.path.join(cif_dir, base_cfg.get("files", "molecule_file"))
    min_cfg = copy.deepcopy(base_cfg)
    min_cfg.config["local_minimization"]["max_steps"] = args.bfgs_max_steps
    min_cfg.config["local_minimization"]["enabled"]   = True

    evaluator_min = StructureEvaluator(ase_read(surface_file), molecule_file, min_cfg, logger)
    minimizer     = LocalMinimizer(ase_read(surface_file), evaluator_min, min_cfg, logger)

    minimized = []
    for rank, ind in enumerate(top_n, 1):
        face_tag = ind.info.get("face_element", "?")
        logger.info(f"  Minimizando top{rank:02d}: cara={face_tag}  E_raw={ind.energy:.4f}")
        min_atoms, min_energy, min_fmax = minimizer.minimize_individual(ind)
        if min_atoms is None:
            continue
        out_cif = os.path.join(
            out_dir, "minimizados_globales",
            f"top{rank:02d}_seed{ind.info.get('seed')}_face{face_tag}_E{min_energy:.4f}.cif",
        )
        ase_write(out_cif, min_atoms)
        _tracker.add_snapshot(
            seed     = ind.info.get("seed"),
            energy   = float(min_energy),
            cif_path = out_cif,
            n_surf   = len(evaluator_min.surface),
        )
        minimized.append({
            "rank":          rank,
            "seed":          ind.info.get("seed"),
            "face_element":  face_tag,
            "energy_before": float(ind.energy),
            "energy_after":  float(min_energy),
            "fmax_after":    float(min_fmax),
            "file":          out_cif,
        })
        logger.info(
            f"  Top{rank:02d}: E_raw={ind.energy:.6f} → E_min={min_energy:.6f}  fmax={min_fmax:.4f}"
        )

    t_bfgs_end = _time.perf_counter()
    calls_bfgs = get_mattersim_call_count() - calls_before_bfgs
    ms_bfgs    = get_mattersim_time() - ms_before_bfgs

    # ── Summary ───────────────────────────────────────────────────────────────
    total_calls  = get_mattersim_call_count()
    total_ms     = get_mattersim_time()
    t_total_wall = _time.perf_counter() - t_total_start
    t_ga_wall    = t_ga_end   - t_ga_start
    t_bfgs_wall  = t_bfgs_end - t_bfgs_start

    summary = {
        "experiment":     "hybridGA_app",
        "molecule":       args.molecule,
        "surface":        args.surface,
        "strategy":       args.strategy,
        "seeds":          args.seeds,
        "n_top":          args.n_top,
        "bfgs_max_steps": args.bfgs_max_steps,
        "pool":           {"size": args.pool_size, "face_div": face_div, "sectors": n_sectors},
        "n_candidates":   len(all_final_population),
        "mattersim_calls": total_calls,
        "wall_time_s":    t_total_wall,
        "phases": {
            "ga":   {"calls": calls_ga,   "ms_s": ms_ga,   "wall_s": t_ga_wall},
            "bfgs": {"calls": calls_bfgs, "ms_s": ms_bfgs, "wall_s": t_bfgs_wall},
        },
        "top_minimized": minimized,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _tracker.set_status("done")
    _tracker.set_returncode(0)

    if minimized:
        best_min = min(minimized, key=lambda x: x["energy_after"])
        logger.info(
            f"\n  Mejor (post-BFGS): {best_min['energy_after']:.6f} eV  "
            f"cara={best_min['face_element']}  seed={best_min['seed']}"
        )
    logger.info(f"\nExperimento completado.  Salida: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"[FATAL] {e}", flush=True)
        traceback.print_exc()
        if _tracker:
            _tracker.set_status("error")
            _tracker.log_line(f"[FATAL] {e}")
        sys.exit(1)
