#!/usr/bin/env python3
"""
experiment_acumulativo.py

GA multisemilla con pool acumulativo y diversidad forzada en tres dimensiones:
  1. Cromosoma     : distancia en espacio de traslación/rotación/torsión
  2. Cara química  : elemento del átomo de molécula más cercano a la superficie
  3. Sector rotac. : ángulo del eje de mínima varianza molecular con la normal

Cromosoma: [translation(3 Å), rotation(3 rad), torsions(n deg)]

Uso básico:
  python experiment_acumulativo.py config.yaml \\
      --molecule CO.cif --surface Pt111.cif

Modo completo con diversidad de cara y orientación:
  python experiment_acumulativo.py config.yaml \\
      --molecule porphine.cif --surface Cu211.cif \\
      --seeds 101 202 303 404 505 \\
      --strategy light --n-top 5 --bfgs-max-steps 200 \\
      --pool-size 20 \\
      --face-element-diversity \\
      --orientation-sectors 6

Sin pool acumulativo (comportamiento original, para comparar):
  python experiment_acumulativo.py config.yaml \\
      --molecule CO.cif --surface Pt111.cif \\
      --seeds 101 202 303 404 505 --pool-size 0
"""

import argparse
import copy
import json
import os
import time as _time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from ase.io import read as ase_read
from ase.io import write as ase_write

from molecular_optimizer_hyperga_yaml import (
    ConfigLoader,
    ConsoleLogger,
    FunnelGAHyper,
    LocalMinimizer,
    StructureEvaluator,
    apply_chromosome_to_molecule,
    build_dashboard_report,
    get_mattersim_call_count,
    get_mattersim_time,
    plot_bfgs_traces,
    reset_mattersim_call_count,
    save_bfgs_trace_csv,
)


# ── Estrategias de población ──────────────────────────────────────────────────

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


def build_ultralight_strategy():
    # 400 + 150 + 50×5 = 800 evals/seed
    gens = [
        {"generation": 1, "size": 400, "elite_fraction": 0.10},
        {"generation": 2, "size": 150, "elite_fraction": 0.10},
    ]
    for g in range(3, 8):
        gens.append({"generation": g, "size": 50, "elite_fraction": 0.15})
    return gens


STRATEGIES = {"light": build_light_strategy, "heavy": build_heavy_strategy,
              "ultralight": build_ultralight_strategy}


# ── Generación de cromosomas con cara forzada (rejection sampling) ────────────

def _random_chromosome_simple(bounds: dict, n_tors: int, rng: np.random.Generator) -> np.ndarray:
    """Cromosoma aleatorio uniforme usando los bounds de la superficie."""
    x   = rng.uniform(bounds.get("x_min", 0.0),   bounds.get("x_max", 40.0))
    y   = rng.uniform(bounds.get("y_min", 0.0),   bounds.get("y_max", 20.0))
    z   = rng.uniform(bounds.get("z_min", 1.5),   bounds.get("z_max", 5.0))
    rot = rng.uniform(-np.pi, np.pi, size=3)
    tor = rng.uniform(-180.0, 180.0, size=n_tors) if n_tors > 0 else np.array([])
    return np.concatenate([[x, y, z], rot, tor])


def generate_face_seed_chromosomes(base_molecule, torsion_manager, bounds, n_tors,
                                    n_per_element: int,
                                    max_tries_factor: int = 50,
                                    rng: np.random.Generator = None):
    """
    Genera cromosomas donde un elemento específico (no-H) es el átomo de la molécula
    más cercano a la superficie, usando rejection sampling:
      - Genera un cromosoma aleatorio
      - Lo aplica a la molécula (sin MatterSim, solo geometría)
      - Comprueba si el átomo con z mínimo pertenece al elemento objetivo
      - Si sí, lo guarda; si no, descarta y reintenta

    Devuelve un dict {element: [chromosomes]} para todos los elementos únicos no-H
    de la molécula que tengan al menos 1 cromosoma generado con éxito.
    """
    if rng is None:
        rng = np.random.default_rng()

    symbols  = base_molecule.get_chemical_symbols()
    elements = sorted(set(s for s in symbols if s != "H"))

    result = {}
    for elem in elements:
        collected = []
        max_tries = n_per_element * max_tries_factor
        for _ in range(max_tries):
            c   = _random_chromosome_simple(bounds, n_tors, rng)
            mol = apply_chromosome_to_molecule(base_molecule, c, torsion_manager)
            pos = mol.get_positions()
            min_idx = int(np.argmin(pos[:, 2]))
            if mol[min_idx].symbol == elem:
                collected.append(c)
            if len(collected) >= n_per_element:
                break
        result[elem] = collected

    return result


# ── Anotación de individuos ───────────────────────────────────────────────────

def _annotate_individual(ind, base_molecule, torsion_manager, n_sectors):
    """
    Calcula y cachea en ind.info:
      - face_element     : símbolo del átomo de molécula más cercano a la superficie (z mínimo)
      - orientation_sector: índice de sector (0..n_sectors-1) según ángulo del eje de
                            mínima varianza de la molécula con la normal a la superficie (z).
                            Para moléculas planas (porphine, benceno…) este eje es la normal
                            al plano molecular. Para moléculas lineales es el eje "delgado".
    Solo evalúa geometría, sin llamadas a MatterSim.
    """
    needs_face   = "face_element" not in ind.info
    needs_sector = n_sectors > 0 and "orientation_sector" not in ind.info

    if not (needs_face or needs_sector):
        return

    mol = apply_chromosome_to_molecule(base_molecule, ind.chromosome, torsion_manager)
    pos = mol.get_positions()

    if needs_face:
        min_idx = int(np.argmin(pos[:, 2]))
        ind.info["face_element"] = mol[min_idx].symbol

    if needs_sector:
        centered = pos - pos.mean(axis=0)
        # SVD: columnas de V^T son los ejes principales ordenados por varianza descendente.
        # El último (vt[-1]) es el eje de mínima varianza = normal al plano molecular.
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        min_var_axis = vt[-1]
        # cos(θ) con el eje z; abs() porque ±eje son caras opuestas equivalentes.
        cos_theta = abs(float(min_var_axis[2]))
        sector = min(int(cos_theta * n_sectors), n_sectors - 1)
        ind.info["orientation_sector"] = sector


def annotate_candidates(candidates, base_molecule, torsion_manager, n_sectors):
    for ind in candidates:
        _annotate_individual(ind, base_molecule, torsion_manager, n_sectors)


# ── Diversidad de cromosomas ──────────────────────────────────────────────────

def _chromosomes_diverse(c1: np.ndarray, c2: np.ndarray,
                         min_xyz: float, min_rot_deg: float, min_tor: float) -> bool:
    """
    True si los dos cromosomas difieren suficientemente en CUALQUIER componente:
    traslación (Å), rotación (°) o torsiones (°, con periodicidad).
    """
    if float(np.max(np.abs(c1[:3] - c2[:3]))) > min_xyz:
        return True
    if float(np.max(np.degrees(np.abs(c1[3:6] - c2[3:6])))) > min_rot_deg:
        return True
    if len(c1) > 6 and min_tor > 0:
        d = np.abs(c1[6:] - c2[6:])
        if float(np.max(np.minimum(d, 360.0 - d))) > min_tor:
            return True
    return False


# ── Selección de pool con diversidad en dos fases ─────────────────────────────

def filter_diverse_pool(candidates, pool_size,
                        min_xyz, min_rot_deg, min_tor,
                        base_molecule=None, torsion_manager=None,
                        face_diversity=False, n_sectors=0):
    """
    Selección greedy en dos fases sobre `candidates` (ordenados por energía asc.).

    Fase 1 — Cobertura (sin restricción de distancia de cromosoma):
      1a. Face-element diversity: un representante por cada elemento distinto
          que aparezca como átomo más cercano a la superficie.
      1b. Sector rotacional: un representante por cada sector orientacional
          no cubierto aún.

    Fase 2 — Relleno por diversidad de cromosoma:
      Añade individuos no incluidos en Fase 1 que sean suficientemente distintos
      (en cromosoma) de todos los ya seleccionados, hasta completar pool_size.

    La Fase 1 garantiza exploración de todos los modos químicos/orientacionales.
    La Fase 2 maximiza diversidad estructural en el espacio restante.
    """
    if pool_size == 0:
        return []

    need_annotation = (face_diversity or n_sectors > 0) and base_molecule is not None
    if need_annotation:
        annotate_candidates(candidates, base_molecule, torsion_manager, n_sectors)

    selected     = []
    selected_ids = set()

    # ── Fase 1a: un mejor representante por face-element ──────────────────────
    if face_diversity and need_annotation:
        seen_faces = set()
        for ind in candidates:
            face = ind.info.get("face_element", "")
            if face and face not in seen_faces and len(selected) < pool_size:
                selected.append(ind)
                selected_ids.add(id(ind))
                seen_faces.add(face)

    # ── Fase 1b: un mejor representante por sector orientacional ──────────────
    if n_sectors > 0 and need_annotation:
        seen_sectors = set()
        for ind in candidates:
            sector = ind.info.get("orientation_sector", -1)
            if (sector >= 0 and sector not in seen_sectors
                    and id(ind) not in selected_ids
                    and len(selected) < pool_size):
                selected.append(ind)
                selected_ids.add(id(ind))
                seen_sectors.add(sector)

    # ── Fase 2: relleno por diversidad de cromosoma ───────────────────────────
    for ind in candidates:
        if len(selected) >= pool_size:
            break
        if id(ind) in selected_ids:
            continue
        c = ind.chromosome
        if not selected or all(
            _chromosomes_diverse(c, s.chromosome, min_xyz, min_rot_deg, min_tor)
            for s in selected
        ):
            selected.append(ind)
            selected_ids.add(id(ind))

    return selected


# ── Utilidades ────────────────────────────────────────────────────────────────

def _pool_composition_str(pool, n_sectors):
    """Resumen de composición del pool para logging."""
    faces   = Counter(ind.info.get("face_element",    "?") for ind in pool)
    energies = sorted(ind.energy for ind in pool)
    lines = [
        f"  Cara química  : {dict(faces)}",
        f"  Rango energía : [{energies[0]:.4f}, {energies[-1]:.4f}] eV",
    ]
    if n_sectors > 0:
        sectors = Counter(ind.info.get("orientation_sector", -1) for ind in pool)
        covered = len([k for k in sectors if k >= 0])
        lines.insert(1, f"  Sector orient : {dict(sectors)} ({covered}/{n_sectors} cubiertos)")
    return "\n".join(lines)


def _pool_to_json(pool, n_sectors):
    return [
        {
            "seed":               ind.info.get("seed"),
            "energy":             float(ind.energy),
            "generation":         ind.generation,
            "face_element":       ind.info.get("face_element"),
            "orientation_sector": ind.info.get("orientation_sector") if n_sectors > 0 else None,
        }
        for ind in pool
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GA multisemilla con pool acumulativo y diversidad forzada.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config_file", help="YAML base de configuración")

    # Sistema
    parser.add_argument("--molecule", required=True,
                        help="Fichero CIF de la molécula (ej. CO.cif)")
    parser.add_argument("--surface",  required=True,
                        help="Fichero CIF de la superficie (ej. Pt111.cif)")
    parser.add_argument("--data-dir", default="data",
                        help="Directorio con los CIFs (default: data)")

    # Semillas
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[5806, 34436, 40255, 50994, 53575,
                                 55625, 62968, 64191, 67513, 99846],
                        help="Semillas GA (default: 10 no correlacionadas)")

    # Estrategia GA
    parser.add_argument("--strategy", choices=["light", "heavy", "ultralight"], default="light",
                        help="Estrategia de población (default: light)")

    # BFGS
    parser.add_argument("--n-top", type=int, default=5,
                        help="Top-N estructuras del pool a minimizar con BFGS (default: 5)")
    parser.add_argument("--bfgs-max-steps", type=int, default=200,
                        help="Pasos máximos BFGS por estructura (default: 200)")

    # Pool acumulativo — base
    parser.add_argument("--pool-size", type=int, default=20,
                        help="Tamaño del pool heredado entre semillas (0=desactivado, default: 20)")
    parser.add_argument("--pool-min-xyz", type=float, default=1.0,
                        help="Diferencia mín. traslación (Å) para considerar diverso (default: 1.0)")
    parser.add_argument("--pool-min-rot", type=float, default=20.0,
                        help="Diferencia mín. rotación (°) para considerar diverso (default: 20.0)")
    parser.add_argument("--pool-min-tor", type=float, default=20.0,
                        help="Diferencia mín. torsión (°) para considerar diverso (default: 20.0)")

    # Pool acumulativo — diversidad extendida
    parser.add_argument("--face-element-diversity", action="store_true",
                        help="Garantizar al menos un individuo por elemento que enfrenta la superficie "
                             "(Fase 1a). Universal: no requiere conocer la molécula a priori.")
    parser.add_argument("--orientation-sectors", type=int, default=0, metavar="K",
                        help="Dividir orientaciones en K sectores angulares y garantizar cobertura "
                             "(Fase 1b). K=6 recomendado. 0=desactivado (default).")

    # Inyección de cromosomas con cara forzada
    parser.add_argument("--face-seed-per-element", type=int, default=0, metavar="N",
                        help="Inyectar N cromosomas por elemento no-H donde ese elemento "
                             "enfrenta la superficie (rejection sampling, sin MatterSim). "
                             "Se añaden a seed_chromosomes en CADA semilla. 0=desactivado (default).")
    parser.add_argument("--face-seed-max-tries", type=int, default=50, metavar="F",
                        help="Factor máximo de intentos para face-seed (N × F intentos, default: 50)")

    parser.add_argument("--output-dir", default=None,
                        help="Directorio de salida (default: auto con timestamp)")
    args = parser.parse_args()

    n_seeds      = len(args.seeds)
    strategy_fn  = STRATEGIES[args.strategy]
    pool_active  = args.pool_size > 0
    face_div     = args.face_element_diversity
    n_sectors    = args.orientation_sectors

    # ── Setup ─────────────────────────────────────────────────────────────────
    reset_mattersim_call_count()
    t_total_start = _time.perf_counter()
    logger = ConsoleLogger(verbose=True)

    mol_tag = os.path.splitext(args.molecule)[0]
    sur_tag = os.path.splitext(args.surface)[0]
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or f"exp_acum_{mol_tag}_{sur_tag}_{ts}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(out_dir, "runs")).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(out_dir, "minimizados_globales")).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(out_dir, "pool_evolution")).mkdir(parents=True, exist_ok=True)

    div_flags = []
    if face_div:   div_flags.append("cara-química")
    if n_sectors:  div_flags.append(f"sectores-orient({n_sectors})")
    if not div_flags: div_flags.append("solo-cromosoma")

    logger.info(
        f"\nExperimento acumulativo"
        f"\n  Sistema    : {mol_tag} / {sur_tag}"
        f"\n  Estrategia : {args.strategy}  |  Semillas: {n_seeds}"
        f"\n  Pool       : {'size=' + str(args.pool_size) if pool_active else 'DESACTIVADO'}"
        f"\n  Diversidad : {', '.join(div_flags)}"
        f"  [xyz>{args.pool_min_xyz}Å  rot>{args.pool_min_rot}°  tor>{args.pool_min_tor}°]"
        f"\n  BFGS       : top-{args.n_top}, {args.bfgs_max_steps} pasos"
        f"\n  Salida     : {out_dir}"
    )

    # Cargar config base y sobreescribir molécula/superficie
    import yaml
    base_cfg = ConfigLoader(args.config_file)
    base_cfg.config.setdefault("files", {})
    base_cfg.config["files"]["cif_directory"] = args.data_dir
    base_cfg.config["files"]["molecule_file"]  = args.molecule
    base_cfg.config["files"]["surface_file"]   = args.surface

    with open(os.path.join(out_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(base_cfg.config, f, sort_keys=False)

    # ── Fase GA con pool acumulativo ──────────────────────────────────────────
    calls_before_ga = get_mattersim_call_count()
    ms_before_ga    = get_mattersim_time()
    t_ga_start      = _time.perf_counter()

    accumulated_pool     = []
    all_final_population = []
    bfgs_trace_records = []
    _ref_molecule        = None   # base_molecule para anotación (sin MatterSim)
    _ref_torsion_manager = None
    _ref_bounds          = None   # bounds de la superficie para face-seed
    _ref_n_tors          = 0
    _face_seeds          = {}     # {element: [chromosomes]} precalculados

    for i, seed in enumerate(args.seeds, 1):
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

        # Cromosomas heredados: pool acumulativo + face-biased seeds
        seed_chrs = [ind.chromosome.copy() for ind in accumulated_pool]
        face_chrs_added = {}
        for elem, chrs in _face_seeds.items():
            seed_chrs.extend(chrs)
            face_chrs_added[elem] = len(chrs)

        logger.info(
            f"\n[RUN {i}/{n_seeds}] semilla={seed}  "
            f"pool_heredado={len(accumulated_pool)}"
            + (f"  face_seeds={face_chrs_added}" if face_chrs_added else "")
        )

        evaluator = StructureEvaluator(ase_read(surface_file), molecule_file, cfg, logger)
        ga        = FunnelGAHyper(evaluator, cfg, logger, run_dir)
        final_pop = ga.run_cycle(cycle=1, seed_chromosomes=seed_chrs if seed_chrs else None)
        ga.generate_phase1_reports()
        ga.generate_phase2_reports()
        build_dashboard_report(run_dir)

        # Guardar referencias (iguales para todas las semillas, extraer solo la primera vez)
        if _ref_molecule is None:
            _ref_molecule        = evaluator.base_molecule
            _ref_torsion_manager = evaluator.torsion_manager
            _ref_bounds          = evaluator.surface_analyzer.get_bounds()
            _ref_n_tors          = len(evaluator.torsion_manager.torsions) if evaluator.torsion_manager else 0

            # Generar cromosomas face-biased una sola vez (valen para todas las semillas)
            if args.face_seed_per_element > 0:
                rng_seed = np.random.default_rng(args.seeds[0])
                _face_seeds = generate_face_seed_chromosomes(
                    _ref_molecule, _ref_torsion_manager,
                    _ref_bounds, _ref_n_tors,
                    n_per_element    = args.face_seed_per_element,
                    max_tries_factor = args.face_seed_max_tries,
                    rng              = rng_seed,
                )
                for elem, chrs in _face_seeds.items():
                    logger.info(
                        f"  Face-seed '{elem}': {len(chrs)}/{args.face_seed_per_element} "
                        f"cromosomas generados"
                    )

        # Etiquetar con semilla y acumular
        for ind in final_pop:
            ind.info["seed"] = seed
            all_final_population.append(ind.copy())

        # Mejor de esta semilla → CIF
        best = sorted(final_pop, key=lambda x: x.energy)[0]
        mol  = apply_chromosome_to_molecule(
            evaluator.base_molecule, best.chromosome, evaluator.torsion_manager
        )
        ase_write(
            os.path.join(run_dir, f"BEST_seed_{seed}_E{best.energy:.4f}.cif"),
            evaluator.surface + mol,
        )

        # ── Actualizar pool acumulativo ────────────────────────────────────────
        if pool_active:
            combined = sorted(
                accumulated_pool + [ind.copy() for ind in final_pop],
                key=lambda x: x.energy,
            )
            accumulated_pool = filter_diverse_pool(
                combined, args.pool_size,
                args.pool_min_xyz, args.pool_min_rot, args.pool_min_tor,
                base_molecule    = _ref_molecule        if (face_div or n_sectors) else None,
                torsion_manager  = _ref_torsion_manager if (face_div or n_sectors) else None,
                face_diversity   = face_div,
                n_sectors        = n_sectors,
            )
            logger.info(
                f"  Pool actualizado → {len(accumulated_pool)} individuos\n"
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

    # ── Selección para BFGS ───────────────────────────────────────────────────
    all_final_population.sort(key=lambda x: x.energy)
    if pool_active and accumulated_pool:
        top_n = accumulated_pool[:args.n_top]
        logger.info(
            f"\nBFGS sobre pool acumulativo diverso: "
            f"{len(top_n)} estructuras de {len(accumulated_pool)} disponibles\n"
            + _pool_composition_str(top_n, n_sectors)
        )
        if len(top_n) < args.n_top:
            logger.info(
                f"  Aviso: pool tiene solo {len(accumulated_pool)} individuos "
                f"(< --n-top={args.n_top}). Considera reducir los umbrales de diversidad."
            )
    else:
        top_n = all_final_population[:args.n_top]
        logger.info(
            f"\nBFGS sobre top-{args.n_top} por energía "
            f"de {len(all_final_population)} candidatos (pool desactivado)"
        )

    # ── Fase BFGS ─────────────────────────────────────────────────────────────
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
    bfgs_traces_dir = os.path.join(out_dir, "bfgs_traces")
    Path(bfgs_traces_dir).mkdir(parents=True, exist_ok=True)
    for rank, ind in enumerate(top_n, 1):
        face_tag = ind.info.get("face_element", "?")
        sec_tag  = ind.info.get("orientation_sector", "?") if n_sectors else ""
        sec_str  = f"  sector={sec_tag}" if n_sectors else ""
        logger.info(f"  Minimizando top{rank:02d}: cara={face_tag}{sec_str}  E_raw={ind.energy:.4f}")

        min_atoms, min_energy, min_fmax = minimizer.minimize_individual(ind)
        if min_atoms is None:
            continue
        trace = [dict(t) for t in minimizer.last_trace]
        trace_label = f"top{rank:02d}_seed{ind.info.get('seed')}"
        save_bfgs_trace_csv(os.path.join(bfgs_traces_dir, f"{trace_label}_trace.csv"), trace)
        if trace:
            bfgs_trace_records.append({"label": trace_label, "trace": trace})
        out_cif = os.path.join(
            out_dir, "minimizados_globales",
            f"top{rank:02d}_seed{ind.info.get('seed')}_face{face_tag}_E{min_energy:.4f}.cif",
        )
        ase_write(out_cif, min_atoms)
        minimized.append({
            "rank":               rank,
            "seed":               ind.info.get("seed"),
            "face_element":       face_tag,
            "orientation_sector": ind.info.get("orientation_sector") if n_sectors else None,
            "energy_before":      float(ind.energy),
            "energy_after":       float(min_energy),
            "fmax_after":         float(min_fmax),
            "file":               out_cif,
        })
        logger.info(
            f"  Top{rank:02d}: E_raw={ind.energy:.6f} → E_min={min_energy:.6f}  fmax={min_fmax:.4f}"
        )

    t_bfgs_end = _time.perf_counter()
    calls_bfgs = get_mattersim_call_count() - calls_before_bfgs
    ms_bfgs    = get_mattersim_time() - ms_before_bfgs

    # ── Totales ───────────────────────────────────────────────────────────────
    total_calls   = get_mattersim_call_count()
    total_ms_time = get_mattersim_time()
    t_total_wall  = _time.perf_counter() - t_total_start
    t_ga_wall     = t_ga_end   - t_ga_start
    t_bfgs_wall   = t_bfgs_end - t_bfgs_start

    # ── Tabla de tiempos ──────────────────────────────────────────────────────
    def _fila(fase, calls, t_ms, t_wall):
        ms_per = (t_ms / calls * 1000) if calls > 0 else 0.0
        return (f"  {fase:<24} {calls:>10}  {t_ms:>9.1f}s  "
                f"{t_wall:>9.1f}s  {ms_per:>10.1f}ms")

    print("\n" + "─" * 79)
    print(f"  {'Fase':<24} {'Llamadas':>10}  {'t_MatterSim':>10}  "
          f"{'t_total':>9}  {'ms/llamada':>10}")
    print("─" * 79)
    print(_fila(f"GA ({n_seeds} seeds, acum.)", calls_ga,    ms_ga,         t_ga_wall))
    print(_fila(f"BFGS (top-{args.n_top})",    calls_bfgs,  ms_bfgs,       t_bfgs_wall))
    print(_fila("TOTAL",                       total_calls, total_ms_time, t_total_wall))
    print("─" * 79)

    if minimized:
        best_min = min(minimized, key=lambda x: x["energy_after"])
        print(
            f"\n  E_mejor (post-BFGS) : {best_min['energy_after']:.6f} eV"
            f"  cara={best_min['face_element']}"
            f"  seed={best_min['seed']}"
            f"  fmax={best_min['fmax_after']:.4f}"
        )

    # ── JSON summary ──────────────────────────────────────────────────────────
    summary = {
        "experiment":    "acumulativo",
        "molecule":      args.molecule,
        "surface":       args.surface,
        "strategy":      args.strategy,
        "seeds":         args.seeds,
        "n_top":         args.n_top,
        "bfgs_max_steps": args.bfgs_max_steps,
        "pool": {
            "size":                    args.pool_size,
            "face_element_div":        face_div,
            "orientation_sectors":     n_sectors,
            "face_seed_per_element":   args.face_seed_per_element,
            "face_seeds_generated":    {e: len(c) for e, c in _face_seeds.items()},
            "min_xyz_A":               args.pool_min_xyz,
            "min_rot_deg":             args.pool_min_rot,
            "min_tor_deg":             args.pool_min_tor,
        },
        "n_candidates":            len(all_final_population),
        "mattersim_calculate_calls": total_calls,
        "mattersim_time_total_s":    total_ms_time,
        "wall_time_total_s":         t_total_wall,
        "phases": {
            "ga":   {"calls": calls_ga,   "mattersim_s": ms_ga,   "wall_s": t_ga_wall},
            "bfgs": {"calls": calls_bfgs, "mattersim_s": ms_bfgs, "wall_s": t_bfgs_wall},
        },
        "top_minimized": minimized,
    }
    summary_path = os.path.join(out_dir, "summary_acumulativo.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_bfgs_traces(bfgs_trace_records, out_dir)
    build_dashboard_report(out_dir)

    logger.info(f"\nExperimento acumulativo completado.")
    logger.info(f"Salida  : {out_dir}")
    logger.info(f"Summary : {summary_path}")


if __name__ == "__main__":
    main()
