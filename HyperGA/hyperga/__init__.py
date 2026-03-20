"""
HyperGA — Genetic Algorithm optimizer for molecular adsorption on surfaces.

ASE-compatible interface. Usage mirrors ASE's MinimaHopping:

    from ase.io import read
    from hyperga import HyperGAAdsorption

    molecule = read('CO.cif')
    surface  = read('Pt111.cif')

    ga = HyperGAAdsorption(molecule, surface,
                           strategy='light',
                           fmax=0.01,
                           output_dir='results')
    best = ga(seeds=[42, 101, 202, 303, 404])   # returns list of ASE Atoms

    # Best structure (lowest energy):
    print(best[0].get_potential_energy())

The calculation backend defaults to MatterSim.  Pass a custom ASE calculator
via the ``calculator`` keyword (experimental — requires matching the
MatterSim interface footprint used internally).
"""

import os

import numpy as np
from ase.atoms import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write

# ── Re-export the main building blocks so that
#    ``from hyperga import FunnelGAHyper`` works directly. ────────────────────
from molecular_optimizer_hyperga_yaml import (  # noqa: F401
    ConfigLoader,
    ConsoleLogger,
    EnergyPlotter,
    FunnelGAHyper,
    Individual,
    LocalMinimizer,
    StructureEvaluator,
    TorsionManager,
    apply_chromosome_to_molecule,
    get_mattersim_call_count,
    get_mattersim_time,
    reset_mattersim_call_count,
)

__all__ = [
    "HyperGAAdsorption",
    # low-level building blocks
    "FunnelGAHyper",
    "StructureEvaluator",
    "LocalMinimizer",
    "ConfigLoader",
    "ConsoleLogger",
    "EnergyPlotter",
    "TorsionManager",
    "Individual",
    "apply_chromosome_to_molecule",
    "get_mattersim_call_count",
    "get_mattersim_time",
    "reset_mattersim_call_count",
]


# ── Built-in population strategies (mirrors experiment_acumulativo.py) ───────

def _strategy_light():
    gens = [
        {"generation": 1, "size": 400, "elite_fraction": 0.10},
        {"generation": 2, "size": 200, "elite_fraction": 0.12},
        {"generation": 3, "size": 100, "elite_fraction": 0.15},
    ]
    for g in range(4, 16):
        gens.append({"generation": g, "size": 50, "elite_fraction": 0.20})
    return gens


def _strategy_heavy():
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


def _strategy_ultralight():
    gens = [
        {"generation": 1, "size": 400, "elite_fraction": 0.10},
        {"generation": 2, "size": 150, "elite_fraction": 0.10},
    ]
    for g in range(3, 8):
        gens.append({"generation": g, "size": 50, "elite_fraction": 0.15})
    return gens


_STRATEGIES = {
    "light": _strategy_light,
    "heavy": _strategy_heavy,
    "ultralight": _strategy_ultralight,
}


class HyperGAAdsorption:
    """Genetic Algorithm optimizer for molecular adsorption on surfaces.

    Designed to be used like ASE's ``MinimaHopping``: create an instance with
    the relevant ``Atoms`` objects and keyword parameters, then call it to run
    the search.

    Parameters
    ----------
    molecule : ase.Atoms
        The adsorbate molecule.
    surface : ase.Atoms
        The substrate surface (atoms will be frozen during evaluation).
    strategy : {'light', 'heavy', 'ultralight'}
        Preset population schedule.  'light' (~1050 evaluations/seed) is the
        default balance between exploration and computational cost.
    fmax : float
        Force convergence threshold (eV/Å) for the final local minimisation.
    max_steps : int
        Maximum LBFGS steps for local minimisation.
    n_top : int
        Number of best structures to locally minimise and return.
    pool_size : int
        Size of the chromosome pool carried between seeds (cumulative GA).
        Set to 0 to disable inter-seed memory.
    crossover_rate : float
        Probability of crossover vs. cloning.
    initial_mutation_rate : float
        Mutation probability at generation 0.
    final_mutation_rate : float
        Mutation probability at the last generation.
    surface_buffer : float
        Minimum vertical clearance (Å) between molecule and surface.
    search_range : float
        Vertical search window above the surface (Å).
    use_torsions : bool
        Whether to include dihedral torsions in the chromosome (requires
        RDKit and at least one rotatable bond in the molecule).
    force_guidance : bool
        Enable force-guided pseudo-energy fitness.
    diversity_injection : bool
        Periodic injection of random chromosomes to maintain diversity.
    output_dir : str
        Directory where logs, CSV files, and structure trajectories are saved.
    verbose : bool
        Print progress information to stdout.

    Examples
    --------
    Basic usage::

        from ase.io import read
        from hyperga import HyperGAAdsorption

        mol  = read('CO.cif')
        surf = read('Pt111.cif')

        ga = HyperGAAdsorption(mol, surf, strategy='ultralight', fmax=0.05)
        best_structures = ga(seeds=[42, 101, 202])

        # Save the best one
        from ase.io import write
        write('best.cif', best_structures[0])

    Using a custom seed list and retrieving energies::

        ga = HyperGAAdsorption(mol, surf, strategy='light', n_top=3)
        results = ga(seeds=list(range(10)))
        for atoms in results:
            print(atoms.get_potential_energy(), 'eV')
    """

    _default_settings = {
        # population
        "strategy": "light",
        "pool_size": 20,
        # local minimisation
        "fmax": 0.01,
        "max_steps": 200,
        "n_top": 5,
        # genetic operators
        "crossover_rate": 0.5,
        "initial_mutation_rate": 0.9,
        "final_mutation_rate": 0.4,
        "mutation_step_scale_initial": 1.0,
        "mutation_step_scale_final": 0.25,
        # search geometry
        "surface_buffer": 1.5,
        "search_range": 3.0,
        # molecule
        "use_torsions": True,
        # fitness
        "force_guidance": True,
        # diversity
        "diversity_injection": True,
        # output
        "output_dir": "hyperga_output",
        "verbose": True,
    }

    def __init__(self, molecule: Atoms, surface: Atoms, **kwargs):
        """Initialise the optimizer.

        Parameters are documented in the class docstring.
        """
        self._molecule = molecule.copy()
        self._surface = surface.copy()

        unknown = set(kwargs) - set(self._default_settings)
        if unknown:
            raise RuntimeError(f"Unknown keyword(s): {', '.join(sorted(unknown))}")

        for k, v in self._default_settings.items():
            setattr(self, f"_{k}", kwargs.get(k, v))

        if self._strategy not in _STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{self._strategy}'. "
                f"Choose from: {list(_STRATEGIES)}"
            )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __call__(
        self,
        seeds=None,
        n_top: int = None,
    ):
        """Run the multi-seed GA search.

        Parameters
        ----------
        seeds : list of int, optional
            Random seeds for each independent GA run.  Defaults to
            ``[42, 101, 202, 303, 404]``.
        n_top : int, optional
            How many best structures to return.  Overrides the value set at
            construction time.

        Returns
        -------
        list of ase.Atoms
            The ``n_top`` lowest-energy structures found, ordered by energy
            (lowest first).  Each ``Atoms`` object contains both surface and
            molecule atoms and has a MatterSim calculator attached so that
            ``atoms.get_potential_energy()`` works immediately.
        """
        if seeds is None:
            seeds = [42, 101, 202, 303, 404]
        if n_top is None:
            n_top = self._n_top

        os.makedirs(self._output_dir, exist_ok=True)
        logger = ConsoleLogger(verbose=self._verbose)

        # Write Atoms to CIF so that StructureEvaluator / TorsionManager can
        # read them (they require file paths internally).
        mol_path = os.path.join(self._output_dir, "_hyperga_molecule.cif")
        surf_path = os.path.join(self._output_dir, "_hyperga_surface.cif")
        ase_write(mol_path, self._molecule)
        ase_write(surf_path, self._surface)

        surface = ase_read(surf_path)
        config = self._build_config()

        pool = []        # accumulated chromosomes across seeds
        all_results = []  # Individual objects from every seed

        for run_idx, seed in enumerate(seeds):
            logger.info(f"=== Seed {seed} ({run_idx + 1}/{len(seeds)}) ===")
            config.config["advanced"]["random_seed"] = seed

            seed_dir = os.path.join(self._output_dir, f"seed_{seed:06d}")
            os.makedirs(seed_dir, exist_ok=True)

            plotter = EnergyPlotter(seed_dir)
            evaluator = StructureEvaluator(surface, mol_path, config, logger)
            ga = FunnelGAHyper(evaluator, config, logger, seed_dir, plotter)

            seed_chroms = pool[: self._pool_size] if pool else None
            results = ga.run_cycle(cycle=run_idx + 1, seed_chromosomes=seed_chroms)
            all_results.extend(results)

            # Update the shared pool with the best chromosomes from this seed.
            valid = [
                r for r in results
                if np.isfinite(r.energy) and r.energy < 0.0
            ]
            top_seed = sorted(valid, key=lambda r: r.energy)
            pool = [r.chromosome for r in top_seed[: self._pool_size]] + pool
            pool = pool[: self._pool_size]

        # ── Local minimisation of the global best ────────────────────────────
        valid_all = [
            r for r in all_results
            if np.isfinite(r.energy) and r.energy < 0.0
        ]
        top_inds = sorted(valid_all, key=lambda r: r.energy)[:n_top]

        if top_inds:
            config.config["local_minimization"]["n_structures_to_minimize"] = len(top_inds)
            evaluator_final = StructureEvaluator(surface, mol_path, config, logger)
            minimizer = LocalMinimizer(surface, evaluator_final, config, logger)
            deduped = minimizer.deduplicate(top_inds)

            minimized = []
            for ind in deduped:
                atoms, e, fmax = minimizer.minimize_individual(ind)
                if atoms is not None:
                    minimized.append((e, atoms))
                    logger.info(f"Minimised: E={e:.4f} eV  fmax={fmax:.4f} eV/Å")

            minimized.sort(key=lambda x: x[0])
            return [atoms for _, atoms in minimized]

        # Fallback if no negative-energy structures were found.
        logger.warning(
            "No structures with negative energy found. "
            "Returning raw GA best (not locally minimised)."
        )
        top_raw = sorted(all_results, key=lambda r: r.energy)[:n_top]
        mol_base = ase_read(mol_path)
        evaluator_fb = StructureEvaluator(surface, mol_path, config, logger)
        return [
            surface + apply_chromosome_to_molecule(
                mol_base, ind.chromosome, evaluator_fb.torsion_manager
            )
            for ind in top_raw
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_config(self) -> "ConfigLoader":
        """Build a *ConfigLoader* from the current settings (no YAML file needed)."""
        generations = _STRATEGIES[self._strategy]()
        config_data = {
            "genetic_operators": {
                "crossover_rate": self._crossover_rate,
                "initial_mutation_rate": self._initial_mutation_rate,
                "final_mutation_rate": self._final_mutation_rate,
                "mutation_step_scale_initial": self._mutation_step_scale_initial,
                "mutation_step_scale_final": self._mutation_step_scale_final,
                "mutation_step_scale_exponent": 1.0,
            },
            "search_parameters": {
                "surface_buffer": self._surface_buffer,
                "search_range": self._search_range,
                "adsorbate_threshold": 0.15,
                "layer_tolerance": 0.8,
                "surface_detection_threshold": 0.5,
            },
            "torsions": {
                "use_torsions": self._use_torsions,
                "torsion_mutation_rate": 0.6,
                "torsion_mutation_strength": 30.0,
                "torsion_bounds_min": -180,
                "torsion_bounds_max": 180,
            },
            "energy_limits": {
                "max_valid_energy": 100000,
                "penalty_collision": 100,
                "penalty_below_surface": 300,
                "penalty_too_high": 200,
                "penalty_out_of_bounds": 150,
            },
            "force_guidance": {
                "enabled": self._force_guidance,
                "lambda_initial": -0.3,
                "lambda_final": 0.3,
                "adaptation_exponent": 1.0,
                "force_max_cap": 5.0,
            },
            "diversity_injection": {
                "enabled": self._diversity_injection,
                "injection_frequency": 2,
                "injection_rate": 0.15,
            },
            "local_minimization": {
                "fmax": self._fmax,
                "max_steps": self._max_steps,
                "n_structures_to_minimize": self._n_top,
                "progress_log_enabled": self._verbose,
                "progress_log_interval": 10,
                "deduplication": True,
                "dedup_tolerance_xyz": 0.01,
                "dedup_tolerance_rot": 0.1,
                "dedup_tolerance_torsions": 0.2,
                "save_all_structures": False,
            },
            "advanced": {
                "bond_detection_factor": 1.3,
                "safety_factor_collision": 0.8,
                "atomic_radii": {},
                "covalent_radii": {},
                "random_seed": 42,  # overwritten per seed in __call__
            },
            "population_strategy": {
                "generations": generations,
            },
        }
        # Bypass ConfigLoader.__init__ (which expects a file path) and inject
        # the dict directly — ConfigLoader.get() only accesses self.config.
        cfg = ConfigLoader.__new__(ConfigLoader)
        cfg.config = config_data
        return cfg
