"""
Optimization Engines for EC-Earth.

This module contains the BaseTuner interface and its concrete implementations 
for 1D (scalar) and 2D (spatial) tuning. It acts as the orchestration layer 
between the loaded data and the SciPy minimization algorithms.
"""
import math
import numpy as np
from scipy import optimize
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Union, Optional, TYPE_CHECKING

from .result import TuningResult
from .utils import REGION_BOUNDS, normalize_metric, build_targets_1d


if TYPE_CHECKING:
    import xarray as xr


class BaseTuner(ABC):
    """
    Base class for EC-Earth tuning. 
    
    Handles the initialization of parameters, the calculation of boundary 
    limits based on fractional increments, and the SciPy optimizer setup.

    Attributes:
        config: The ECtuner configuration object.
        logger: The initialized logging object.
        inc: Fractional maximum parameter change relative to the current value.
        penalty: Penalty weight for distance from reference parameters.
        params_names: Names of all loaded parameters.
        current_values: Current values of the parameters.
        ref_params: Reference baseline values for parameters.
        frozen_params: Parameters locked out of optimization.
        opt_params: Parameters actively undergoing optimization.
        bounds: Calculated min/max limits for SciPy.
    """

    def __init__(self, inc: float, penalty: float,logger: Any) -> None:
        """
        Initializes the base tuner with configuration and logger.

        Args:
            inc: Fractional maximum parameter change relative to the current value.
            penalty: Penalty weight for distance from reference parameters.
            logger: The configured logger instance.
        """
        self.logger = logger
        self.inc = float(inc)
        self.penalty = float(penalty)
        self.custom_inc: Dict[str, float] = {}

        # Parameter structures
        self.params_names: List[str] = []
        self.current_values: Dict[str, float] = {}
        self.ref_params: Dict[str, float] = {}
        self.frozen_params: Dict[str, float] = {}
        self.opt_params: List[str] = []
        self.bounds: List[Tuple[float, float]] = []
        self.bounds_around: str = 'current'  # Options: 'ref' or 'current'
        self.drift_cap: Optional[float] = None   
        self.seed: Optional[int] = None

    def setup_parameters(self, param_dict: Dict[str, float], ref_dict: Dict[str, float], frozen_config: Union[List[str], Dict[str, Any]]) -> None:
        """
        Organizes parameters into free and frozen sets.
        
        Handles both legacy lists and new dictionary formats for frozen parameters.

        Args:
            param_dict: Current values of parameters.
            ref_dict: Reference baseline values of parameters.
            frozen_config: List of frozen parameter names, or dictionary mapping names 
                to custom frozen values (or "default").
        """
        self.params_names = list(param_dict.keys())
        self.current_values = {k: float(v) for k, v in param_dict.items()}
        self.ref_params = {k: float(v) for k, v in ref_dict.items()}
        
        self.frozen_params = {}
        
        if isinstance(frozen_config, list):
            frozen_config = {p: "default" for p in frozen_config}
            
        for p, val in frozen_config.items():
            if p in self.current_values:
                if val == "default":
                    self.frozen_params[p] = self.ref_params[p]
                else:
                    self.frozen_params[p] = float(val)

        self.opt_params = [p for p in self.params_names if p not in self.frozen_params]
        self._setup_bounds()

    def _setup_bounds(self) -> None:
        if self.bounds_around not in ('ref', 'current'):
            raise ValueError(f"bounds_around must be 'ref' or 'current', got '{self.bounds_around}'")
        self.bounds = []
        for p in self.opt_params:
            v_ref = self.ref_params[p]
            v_curr = self.current_values[p]
            param_inc = float(self.custom_inc.get(p, self.inc))
            center = v_ref if self.bounds_around == 'ref' else v_curr
            lo, hi = sorted((center * (1.0 - param_inc), center * (1.0 + param_inc)))
    
            if self.drift_cap is not None and v_ref != 0:
                cap_lo, cap_hi = sorted((v_ref * (1.0 - self.drift_cap), v_ref * (1.0 + self.drift_cap)))
                tol = 1e-3 * abs(v_ref)  
                if v_curr < cap_lo - tol or v_curr > cap_hi + tol:
                    self.logger.warning(f"Parameter '{p}' ({v_curr:.4e}) is outside the drift cap "
                                        f"[{cap_lo:.4e}, {cap_hi:.4e}]: it can only move back towards it.")
                lo = max(lo, min(cap_lo, v_curr))
                hi = min(hi, max(cap_hi, v_curr))

            lo_change, hi_change = lo - v_curr, hi - v_curr
            if lo_change > 0 or hi_change < 0:
                self.logger.warning(
                    f"Parameter '{p}': current value {v_curr:.4e} is outside its bounds "
                    f"[{lo:.4e}, {hi:.4e}]; zero change is not feasible."
                )
            self.bounds.append((lo_change, hi_change))

    def _record_run_info(self, result, free_changes) -> None:
        new_params = result.get_new_parameters()
        rel = [(new_params[p] - self.ref_params[p]) / self.ref_params[p]
            for p in self.params_names if self.ref_params[p] != 0]
        n_bound = 0
        for (lo, hi), c in zip(self.bounds, free_changes):
            tol = 0.01 * (hi - lo)
            if (c - lo) <= tol or (hi - c) <= tol:
                n_bound += 1
        result.metrics['seed'] = self.seed
        result.metrics['drift_cap'] = self.drift_cap
        result.metrics['drift_rms'] = float(np.sqrt(np.mean(np.square(rel))))
        result.metrics['drift_max'] = float(np.max(np.abs(rel)))
        result.metrics['n_at_bound'] = n_bound
        self.logger.info(f"Drift from reference: rms {result.metrics['drift_rms']:.1%}, "
                        f"max {result.metrics['drift_max']:.1%}; parameters at bound: "
                        f"{n_bound}/{len(self.opt_params)}")

    @abstractmethod        
    def _objective_function(self, changes: np.ndarray) -> float:
        """
        The objective cost function to be minimized by SciPy.

        Args:
            changes: An array of numerical changes proposed by the optimizer.

        Returns:
            The calculated cost (error + penalty) to be minimized.
        """
        pass

    def run_optimizer(self, method: str = 'dual_annealing') -> np.ndarray:
        """
        Executes the SciPy minimization algorithm.

        Args:
            method: The optimization algorithm to use. Supported values: 'L-BFGS-B', 
                'dual_annealing', 'differential_evolution', 'shgo'.

        Returns:
            An array containing the optimal changes found for the free parameters.

        Raises:
            ValueError: If an unsupported optimization method is provided.
        """
        self.logger.info(f"Starting Optimization ({method})...")
        
        if method == 'L-BFGS-B':
            initial_guess = np.zeros(len(self.opt_params))
            result = optimize.minimize(
                self._objective_function,
                x0=initial_guess,
                method='L-BFGS-B',
                bounds=self.bounds,
                options={"ftol": 1e-12, "gtol": 1e-12, "maxls": 50}
            )
            
            if not result.success:
                self.logger.warning(f"L-BFGS-B did not fully converge. Message: {result.message}")

        elif method == 'dual_annealing':
            m_kwargs = {
                "method": "L-BFGS-B", 
                "options": {"ftol": 1e-12, "gtol": 1e-12, "maxls": 50}
            }
            # Robustness: dual_annealing is stochastic. For the (convex,
            # piecewise-linear) l1 objective, different annealing runs can land on
            # different points of an optimal flat face -> non-monotonic-looking
            # results for the same hyperparameters. Run several restarts
            # (seeds = base_seed + i if a seed is set) and keep the best, then
            # polish it locally so the solution is fully (locally) converged.
            maxiter = int(getattr(self, 'maxiter_da', 1000))
            n_restarts = max(1, int(getattr(self, 'n_restarts', 1)))
            seeds = ([None] * n_restarts if self.seed is None
                     else [self.seed + i for i in range(n_restarts)])
            self._da_restarts_log = []
            # Tie-break for near-degenerate optimal faces (piecewise-linear l1
            # objective): among restarts on the (near-)optimal value, prefer the
            # one with the smallest parameter penalty P. Tuner2D exposes it as
            # self._tiebreak; other tuners skip the tie-break.
            tiebreak = getattr(self, '_tiebreak', None)
            self.logger.info(f"Dual-annealing: {n_restarts} restart(s), maxiter={maxiter}, seeds={seeds}")
            best = None
            for i, s in enumerate(seeds):
                r_i = optimize.dual_annealing(
                    self._objective_function,
                    bounds=self.bounds,
                    minimizer_kwargs=m_kwargs,
                    maxiter=maxiter, seed=s
                )
                anneal_obj = float(r_i.fun)
                # local polish; keep the better of the two points
                pol = optimize.minimize(
                    self._objective_function, r_i.x, method='L-BFGS-B',
                    bounds=self.bounds, options=m_kwargs['options'])
                pol_obj = float(pol.fun) if np.isfinite(pol.fun) else float('inf')
                obj_i = min(anneal_obj, pol_obj)
                x_i = pol.x if obj_i < anneal_obj else r_i.x
                tb_i = float(tiebreak(np.asarray(x_i))) if tiebreak is not None else 0.0
                self._da_restarts_log.append({
                    'restart': i, 'seed': s, 'objective': obj_i,
                    'anneal_obj': anneal_obj, 'polish_obj': pol_obj, 'penalty_P': tb_i,
                    'polish_success': bool(pol.success),
                    'nit': int(r_i.nit), 'nfev': int(r_i.nfev)})
                key_i = (obj_i, tb_i)
                if best is None or key_i < (best['objective'], best['penalty_P']):
                    best = {'x': np.asarray(x_i), 'objective': obj_i, 'penalty_P': tb_i}
                if obj_i < anneal_obj:
                    self.logger.info(f"  restart {i} (seed={s}): polish improved {anneal_obj:.6f} -> {pol_obj:.6f}")
            best_x, best_obj = best['x'], best['objective']
            objs = [d['objective'] for d in self._da_restarts_log]
            self._da_spread_pct = (max(objs) / min(objs) - 1.0) * 100.0 if min(objs) > 0 else float('inf')
            self.logger.info("Dual-annealing restarts (polished, best kept):")
            for d in self._da_restarts_log:
                tag = '  <-- best' if abs(d['objective'] - best_obj) < 1e-12 else ''
                self.logger.info("  restart %d (seed=%s): anneal %.6f | polished %.6f, nit %d, nfev %d%s",
                                 d['restart'], d['seed'], d['anneal_obj'], d['objective'], d['nit'], d['nfev'], tag)
            if self._da_spread_pct > 1.0:
                self.logger.warning(
                    f"Polished restart spread {self._da_spread_pct:.3f}%: restarts landed on "
                    f"different local optima. Objective value is reliable (convex problem, "
                    f"all near-global); the exact parameter point may sit on an optimal flat face.")
            elif len(objs) > 1:
                self.logger.info(f"Polished restart spread {self._da_spread_pct:.4f}%: converged robustly.")
            self._da_polish = {
                'objective': best_obj,
                'improved': bool(any(d['polish_obj'] < d['anneal_obj'] - 1e-12 for d in self._da_restarts_log)),
                'success': bool(all(d['polish_success'] for d in self._da_restarts_log)),
            }
            # run_optimizer's contract is `return result.x` (shared below);
            # return the polished best point via a light result wrapper.
            class _R: pass
            result = _R()
            result.x = best_x
            result.fun = float(best_obj)
        elif method == 'differential_evolution':
            result = optimize.differential_evolution(
                self._objective_function, 
                bounds=self.bounds, seed=self.seed
            )
        elif method == 'shgo':
            result = optimize.shgo(self._objective_function, self.bounds)
        else:
            raise ValueError(f"Method {method} not supported.")
            
        return result.x 


class Tuner1D(BaseTuner):
    """
    1D Tuner evaluating the cost function on global and regional mean scalars.
    """

    def __init__(self, inc: float, penalty: float, logger: Any) -> None:
        super().__init__(inc, penalty, logger)
        self.sensitivity = {}
        self.difference = {}
        self.reference = {}
        self.weights_flux = {}
        self.weights_season = {}
        self.weights_region = {}

    def _apply_frozen_shift(self) -> None:
        """
        Shifts the initial baseline biases if any frozen parameters 
        are forced to a custom value different from their reference.
        """
        for p, custom_val in self.frozen_params.items():
            curr_val = self.current_values[p]
            ref_val = self.ref_params[p]
            
            if custom_val == curr_val:
                continue
                
            delta_p = custom_val - curr_val

            center = ref_val if self.bounds_around == 'ref' else curr_val
            if center != 0:
                limit = float(self.custom_inc.get(p, self.inc))
                rel_shift = abs(custom_val - center) / abs(center)
                if rel_shift > limit:
                    self.logger.warning(
                        f"CRITICAL: Frozen parameter '{p}' is shifted by {rel_shift:.1%} "
                        f"from {self.bounds_around} (max linear bound is {limit:.1%}). "
                    )

            self.logger.info(f"[Pre-Shift 1D] Absorbing frozen parameter '{p}' (delta_p: {delta_p:e})")
            
            for fluxname in self.difference:
                for season in self.difference[fluxname]:
                    for region in self.difference[fluxname][season]:
                        slope = self.sensitivity.get(p, {}).get(fluxname, {}).get(season, {}).get(region, [0.0])[0]
                        
                        shift = slope * delta_p
                        self.difference[fluxname][season][region] += shift

    def prepare_data(
        self, 
        sensitivity: Dict[str, Any], 
        difference: Dict[str, Any], 
        reference: Dict[str, Any],
        weights_flux: Dict[str, float], 
        weights_season: Dict[str, float], 
        weights_region: Dict[str, float],
        targets: Optional[Dict[Tuple[str, str, str], float]] = None
    ) -> None:
        """
        Injects data and builds the target arrays used by the objective function.

        Args:
            sensitivity: Pre-calculated sensitivity coefficients.
            difference: Realized biases between model and observations.
            reference: Observational references for final output evaluations.
            weights_flux: Weights for the tuning target variables.
            weights_season: Weights for the seasonal intervals.
            weights_region: Weights for the spatial regions.
            targets: {(variable, season, region): weight}, from ``utils.build_targets_1d``.
                If None, built from the product of the three weight dictionaries.
        """
        self.sensitivity = sensitivity
        self.difference = difference
        self.reference = reference
        self.weights_flux = {k: float(v) for k, v in weights_flux.items()}
        self.weights_season = {k: float(v) for k, v in weights_season.items()}
        self.weights_region = {k: float(v) for k, v in weights_region.items()}
        if targets is None:
            targets, notes = build_targets_1d(sensitivity, None, weights_flux, weights_season, weights_region)
            for n in notes:
                self.logger.warning(n)
        self.targets = dict(targets)
        self._apply_frozen_shift()
        self._build_target_arrays()

    def _build_target_arrays(self) -> None:
        """
        One row per target: bias (after the frozen shift), weight and slopes of all parameters,
        so that the cost is a few vector operations.
        """
        keys, diffs, weights, rows = [], [], [], []
        for (v, s, r), w in self.targets.items():
            diff = self.difference.get(v, {}).get(s, {}).get(r, np.nan)
            if diff is None or math.isnan(diff):
                self.logger.warning(f"Target ({v}, {s}, {r}): no model-reference difference, skipped.")
                continue
            keys.append((v, s, r))
            diffs.append(diff)
            weights.append(w)
            rows.append([self.sensitivity[p][v][s][r][0] for p in self.params_names])
        if not keys:
            raise ValueError("No valid 1D target: check weights / targets in the config.")
        self._t_keys = keys
        self._t_diff = np.asarray(diffs, dtype=float)
        self._t_w = np.asarray(weights, dtype=float)
        self._t_sens = np.asarray(rows, dtype=float).reshape(len(keys), len(self.params_names))
        self._opt_idx = np.array([self.params_names.index(p) for p in self.opt_params], dtype=int)

    def _objective_function(self, changes: np.ndarray) -> float:
        """
        Calculates the scalar cost function: sum over the targets of
        weight * (bias + predicted change)**2, plus the parameter penalty.
        """
        c = np.zeros(len(self.params_names))          # frozen parameters: no change
        c[self._opt_idx] = changes
        residual = self._t_diff + self._t_sens @ c
        total_difference = float(np.sum(self._t_w * residual ** 2))
        # Note: a perfect paraboloid. A gradient solver like L-BFGS-B finds the same
        # global minimum as dual_annealing in a fraction of the time.

        param_penalty = 0.0
        for i, param in enumerate(self.params_names):
            ref_val = self.ref_params[param]
            if ref_val != 0:
                new_val = self.current_values[param] + c[i]
                param_penalty += ((ref_val - new_val) / ref_val) ** 2

        return total_difference + (param_penalty * self.penalty)

    def optimize(self, method: str = 'dual_annealing') -> TuningResult:
        """
        Executes the optimization process for 1D targets.

        Args:
            method: The chosen optimizer.

        Returns:
            An object containing metrics and the calculated optimal parameters.
        """
        free_changes = self.run_optimizer(method)
        
        optimal_changes_dict = {p: 0.0 for p in self.params_names}
        for i, p in enumerate(self.opt_params):
            optimal_changes_dict[p] = free_changes[i]

        bounds_dict = {p: b for p, b in zip(self.opt_params, self.bounds)}
        
        initial_guess_free = np.zeros(len(self.opt_params))
        score_init = self._objective_function(initial_guess_free)
        score_final = self._objective_function(free_changes)

        bias_evaluation = self.evaluate_biases(optimal_changes_dict)

        result = TuningResult(
            target_vars=sorted({v for v, _, _ in self.targets}),
            param_names=self.params_names,
            optimal_changes=optimal_changes_dict,
            initial_values=self.current_values,
            ref_values=self.ref_params,
            bounds=bounds_dict,
            frozen_params=self.frozen_params
        )

        self._record_run_info(result, free_changes)
        result.targets = dict(self.targets)
        result.metrics['metric_name'] = '1D_scalars'
        result.metrics['penalty'] = self.penalty
        result.metrics['inc'] = self.inc
        result.metrics['bounds_around'] = self.bounds_around
        result.metrics['score_init'] = score_init
        result.metrics['score_final'] = score_final
        result.bias_evaluation = bias_evaluation
        
        self.logger.info(f"Optimization finished. Final Global Score: {score_final:.4f}")
        return result
    
    def evaluate_biases(self, optimal_changes_dict: dict) -> dict:
        """
        Calculates initial and final biases for all targets and diagnostics.

        Args:
            optimal_changes_dict: Mapping of parameter names to their optimal changes.

        Returns:
            A structured dictionary containing 'targets' and 'diagnostics' evaluations.
        """
        evaluation = {
            'targets': [],
            'diagnostics': []
        }

        ref_param_name = self.params_names[0]

        for fluxname in self.difference:
            if fluxname not in self.sensitivity.get(ref_param_name, {}): continue

            for season in self.difference[fluxname]:
                for region in self.difference[fluxname][season]:
                    bias_init = self.difference[fluxname][season][region]
                    if math.isnan(bias_init): continue

                    # Calcolo bias finale
                    flux_change = sum(
                        self.sensitivity[p][fluxname][season][region][0] * optimal_changes_dict[p] 
                        for p in self.params_names
                    )
                    bias_final = bias_init + flux_change
                    
                    combined_weight = self.targets.get((fluxname, season, region), 0.0)

                    ref_val = self.reference.get(fluxname, {}).get(season, {}).get(region, None)
                    
                    row_data = {
                        'variable': fluxname,
                        'season': season,
                        'region': region,
                        'weight': combined_weight,
                        'ref_val': ref_val,
                        'model_init': ref_val + bias_init if ref_val is not None else None,
                        'model_final': ref_val + bias_final if ref_val is not None else None,
                        'bias_init': bias_init,
                        'bias_final': bias_final,
                        'status': 'IMPROVED' if abs(bias_final) < abs(bias_init) else 'WORSENED'
                    }
                    
                    if combined_weight > 0:
                        evaluation['targets'].append(row_data)
                    else:
                        evaluation['diagnostics'].append(row_data)
                        
        return evaluation


class Tuner2D(BaseTuner):
    """
    2D Spatial Tuner implementing a hybrid global/spatial objective function.
    
    This class leverages vectorized numpy operations to efficiently evaluate
    the cost function across thousands of grid points simultaneously.
    """

    def __init__(self, inc: float, penalty: float, alpha: float, metric: str, logger: Any,
                 beta: 'Optional[float]' = None, gamma: 'Optional[float]' = None) -> None:
        """
        Initializes the 2D Tuner.

        Args:
            inc: Fractional maximum parameter change relative to the current value.
            penalty: Legacy penalty weight for distance from reference parameters
                     (used only if gamma is None).
            alpha: Weight of the GLOBAL cost.
            beta: Weight of the SPATIAL cost. Defaults to (1 - alpha).
            gamma: Weight of the parameter penalty (drift from reference).
                   If set, the objective is computed on costs NORMALIZED by their
                   initial (zero-change) value:
                       obj = alpha*(G/G0) + beta*(S/S0) + gamma*(P/P0)
                   If None, the legacy objective is used:
                       obj = (1-alpha)*S + alpha*G + penalty*P
            metric: Error metric to compute ('l2'/'rmse' for RMSE, 'l1'/'mae' for MAE).
            logger: The configured logger instance.
        """
        super().__init__(inc, penalty, logger)
        self.alpha = float(alpha)
        self.beta = float(beta) if beta is not None else (1.0 - self.alpha)
        self.gamma = float(gamma) if gamma is not None else None
        self.metric = normalize_metric(metric)
        self.normalization = self.gamma is not None

        self.bias_flat = {}
        self.sens_matrices_spatial = {}
        self.sens_matrices_global = {}
        self.weights_vector_var = {}
        self.mask_2d: Any = None
        # Initial (zero-change) costs, populated by prepare_data, used to
        # normalize the objective when gamma is set.
        self.cost0 = {'spatial': 0.0, 'global': 0.0, 'penalty': 0.0}

        # Quadratic 'g_qp' mode (mode A): min S/S0 + gamma*P/P0 s.t. G <= (1+X%)*Gmin
        # (smooth l2 QCQP solved deterministically; N equivalent alternative sets
        # on the optimal face are returned). Set by run_2d_tuning from
        # spatial_tuning.mode / args.method='quadratic_qp'.
        self.gqp_mode: bool = False
        self.gqp_allowance: float = 10.0       # X in percent
        self.gqp_n_alternatives: int = 10
        self._qp_forms_cache: Any = None

    def _apply_frozen_shift(self) -> None:
        """
        Shifts the 2D bias maps for custom frozen parameters.
        """
        for p, custom_val in self.frozen_params.items():
            curr_val = self.current_values[p]
            ref_val = self.ref_params[p]
            
            if custom_val == curr_val:
                continue
                
            delta_p = custom_val - curr_val

            center = ref_val if self.bounds_around == 'ref' else curr_val
            if center != 0:
                limit = float(self.custom_inc.get(p, self.inc))
                rel_shift = abs(custom_val - center) / abs(center)
                if rel_shift > limit:
                    self.logger.warning(
                        f"CRITICAL: Frozen parameter '{p}' is shifted by {rel_shift:.1%} "
                        f"from {self.bounds_around} (max linear bound is {limit:.1%}). "
                    )

            self.logger.info(f"[Pre-Shift 2D] Absorbing frozen parameter '{p}' (delta_p: {delta_p:e})")
            
            for var in self.target_vars:
                if p in self.ds_sens.parameter.values and var in self.ds_sens.variable.values:
                    slope_map = self.ds_sens.sel(variable=var, parameter=p).slope
                    self.bias_maps_2d[var] += (slope_map.fillna(0) * delta_p)
        
    def prepare_data(
        self, 
        bias_maps: Dict[str, 'xr.DataArray'], 
        ref_maps: Dict[str, 'xr.DataArray'],
        ds_sens: 'xr.Dataset', 
        mask_2d: 'xr.DataArray',
        weights_flux: Dict[str, float], 
        weights_region: Dict[str, float]
    ) -> None: 
        """
        Flattens the 2D geospatial maps into 1D arrays for fast matrix operations.

        Args:
            bias_maps: Dictionary mapping variable names to their 2D bias arrays.
            ref_maps: Dictionary mapping variable names to their reference arrays.
            ds_sens: The 2D sensitivity dataset.
            mask_2d: The regional and area-weighted mask.
            weights_flux: Weights for the tuning target variables.
            weights_region: Weights for the spatial regions.
        """
        self.logger.info("Flattening data")
        self.bias_maps_2d = bias_maps
        self.ref_maps_2d = ref_maps
        self.ds_sens = ds_sens
        self.mask_2d = mask_2d

        self.weights_flux = {k: float(v) for k, v in weights_flux.items()}
        self.weights_region = {k: float(v) for k, v in weights_region.items()}
        self.target_vars = list(bias_maps.keys())

        self._apply_frozen_shift()

        mask_ordered = self.mask_2d.transpose('lat', 'lon').sortby(['lat', 'lon'])
        
        for var in self.target_vars:
            b_ordered = bias_maps[var].transpose('lat', 'lon').sortby(['lat', 'lon'])
            
            actual_valid_mask = (~np.isnan(mask_ordered)) & (~np.isnan(b_ordered))
            valid_pix = actual_valid_mask.values.flatten()
            
            self.weights_vector_var[var] = mask_ordered.values.flatten()[valid_pix]
            self.bias_flat[var] = b_ordered.values.flatten()[valid_pix]

            slopes = []
            for p in self.opt_params:
                s_ds = ds_sens.sel(variable=var, parameter=p).sortby(['lat', 'lon'])
                slopes.append(np.nan_to_num(s_ds.slope.values.flatten()[valid_pix], nan=0.0))

            self.sens_matrices_spatial[var] = np.column_stack(slopes)
            self.sens_matrices_global[var] = self.sens_matrices_spatial[var]  # stesso array, mai modificato in place

        # Initial (zero-change) costs of the tuned simulation; denominators of the
        # normalized objective (used when gamma is set).
        S0 = 0.0
        G0 = 0.0
        for var in self.target_vars:
            w_flux = self.weights_flux.get(var, 0.0)
            if w_flux <= 0:
                continue
            w_v = self.weights_vector_var[var]
            if self.metric == 'l2':
                c_s = np.average(self.bias_flat[var] ** 2, weights=w_v)
                c_g = np.average(self.bias_flat[var], weights=w_v) ** 2
            else:
                c_s = np.average(np.abs(self.bias_flat[var]), weights=w_v)
                c_g = np.abs(np.average(self.bias_flat[var], weights=w_v))
            S0 += w_flux * c_s
            G0 += w_flux * c_g
        P0 = 0.0
        for p in self.opt_params:
            refv = self.ref_params[p]
            if refv == 0:
                continue
            P0 += ((refv - self.current_values[p]) / refv) ** 2
        self.cost0 = {'spatial': float(S0), 'global': float(G0), 'penalty': float(P0)}
        self.logger.info(f"Initial costs (zero change): spatial {S0:.4f} | global {G0:.4f} | penalty {P0:.4f}")

    def _decomposed_costs(self, changes: np.ndarray) -> 'tuple[float, float, float]':
        """
        Returns (spatial_total, global_total, param_penalty) for the given
        parameter changes, with the same per-variable/parameter definitions
        used by Tuner1D/Tuner2D (weights, metric, free params only).
        """
        S_tot = 0.0
        G_tot = 0.0
        for var in self.target_vars:
            w_flux = self.weights_flux.get(var, 0.0)
            if w_flux <= 0:
                continue

            w_v = self.weights_vector_var[var]
            delta_pred_spatial = np.dot(self.sens_matrices_spatial[var], changes)
            residual_spatial = self.bias_flat[var] + delta_pred_spatial

            sens_global_mean = np.average(self.sens_matrices_global[var], axis=0, weights=w_v)
            bias_global_final = np.average(self.bias_flat[var], weights=w_v) + np.dot(sens_global_mean, changes)

            if self.metric == 'l2':  # MSE
                S_tot += w_flux * np.average(residual_spatial ** 2, weights=w_v)
                G_tot += w_flux * bias_global_final ** 2
            else:  # MAE, W/m^2
                S_tot += w_flux * np.average(np.abs(residual_spatial), weights=w_v)
                G_tot += w_flux * np.abs(bias_global_final)

        P = 0.0
        for i, p in enumerate(self.opt_params):
            refv = self.ref_params[p]
            if refv != 0:
                newv = self.current_values[p] + changes[i]
                P += ((refv - newv) / refv) ** 2

        return S_tot, G_tot, P

    def _objective_function(self, changes: np.ndarray) -> float:
        """
        Hybrid cost function combining spatial and global errors.

        With gamma set (normalized mode):
            obj = alpha*(G/G0) + beta*(S/S0) + gamma*(P/P0)
        where S0, G0, P0 are the initial (zero-change) spatial cost, global cost
        and parameter penalty of the tuned simulation, alpha weights the global
        cost, beta (= 1 - alpha by default) the spatial cost, and gamma the
        penalty. Each term therefore counts as a fraction of the initial cost.

        Legacy mode (gamma None):
            obj = (1-alpha)*S + alpha*G + penalty*P
        """
        S, G, P = self._decomposed_costs(changes)

        if self.gamma is not None:
            c0 = self.cost0
            s0 = c0['spatial'] if c0['spatial'] > 0 else 1.0
            g0 = c0['global'] if c0['global'] > 0 else 1.0
            p0 = c0['penalty'] if c0['penalty'] > 0 else 1.0
            return self.alpha * (G / g0) + self.beta * (S / s0) + self.gamma * (P / p0)

        return (1.0 - self.alpha) * S + self.alpha * G + self.penalty * P

    def optimize(self, method: str = 'dual_annealing') -> TuningResult:
        """
        Executes the optimization process for 2D spatial targets.

        Args:
            method: The chosen optimizer (used in 'weighted' mode; 'g_qp' mode
                    solves the l2 QCQP directly and ignores this argument).

        Returns:
            An object containing all spatial and global metrics, along with
            the calculated optimal parameters. In 'g_qp' mode the result also
            carries `result.alternatives`: a list of `gqp_n_alternatives`
            equivalent parameter sets on the optimal face.
        """
        # Tie-break on near-degenerate optimal faces: smallest parameter penalty
        # (see BaseTuner.run_optimizer dual_annealing branch).
        self._tiebreak = lambda ch: float(self._decomposed_costs(np.asarray(ch))[2])

        if getattr(self, 'gqp_mode', False):
            self.logger.info(
                f"Mode 'g_qp': anchor min G/S0 + gamma*(P/P0); then min S/S0 + gamma*(P/P0) "
                f"s.t. G <= (1+{self.gqp_allowance:g}%)*G_anchor, "
                f"box; deterministic l2 QCQP solve, {self.gqp_n_alternatives} alternative sets")
            free_changes, qp_info = self._solve_gqp()
        else:
            free_changes = self.run_optimizer(method)
            qp_info = None

        result = self._build_result(free_changes)

        if qp_info is not None:
            m = result.metrics
            m['optimizer_mode'] = 'g_qp'
            m['g_allowance_pct'] = self.gqp_allowance
            m['g_min_over_init'] = qp_info['Gmin_frac']
            m['g_anchor_over_init'] = qp_info['G_anchor_frac']
            m['g_anchor_penalty_over_init'] = qp_info['P_anchor_frac']
            m['g_budget_over_init'] = qp_info['budget']
            m['g_qp_lambda_star'] = qp_info['lam_star']
            m['g_qp_face_dim'] = qp_info['face_dim']
            m['g_qp_dual_rel_gap'] = qp_info['dual_rel_gap']
            m['g_qp_alternatives_degenerate'] = qp_info['deg_alternatives']
            m['objective_spatial_part'] = qp_info['S_frac']
            m['objective_global_part'] = 0.0      # G enters as a constraint, not a weight
            m['objective_penalty_part'] = (self.gamma or 0.0) * qp_info['P_frac']
            m['objective_final'] = qp_info['F_star']
            # n_alternatives = 1 (main solution) + gqp_n_alternatives - 1 alternatives
            result.alternatives = qp_info['alternatives']
            self.logger.info(
                f"g_qp solved: S/S0={qp_info['S_frac']:.6f} G/G0={qp_info['G_frac']:.6f} "
                f"(budget {qp_info['budget']:.6f}, anchor G/G0 {qp_info['G_anchor_frac']:.6f}, "
                f"pure Gmin {qp_info['Gmin_frac']:.6f}) "
                f"P/P0={qp_info['P_frac']:.6f} | lambda*={qp_info['lam_star']:.4g} "
                f"face_dim={qp_info['face_dim']} dual_rel_gap={qp_info['dual_rel_gap']:.2e} "
                f"alternatives={len(qp_info['alternatives'])}")
        return result

    def _build_result(self, free_changes: np.ndarray) -> TuningResult:
        """
        Builds the TuningResult for a solved change vector (shared by the
        'weighted' and 'g_qp' paths): parameter dict, standard metrics,
        per-variable metrics and bias evaluation.
        """
        initial_guess_free = np.zeros(len(self.opt_params))
        score_init = self._objective_function(initial_guess_free)

        optimal_changes_dict = {p: 0.0 for p in self.params_names}
        for i, p in enumerate(self.opt_params):
            optimal_changes_dict[p] = free_changes[i]
            
        bounds_dict = {p: b for p, b in zip(self.opt_params, self.bounds)}
        
        result = TuningResult(
            target_vars=self.target_vars,
            param_names=self.params_names,
            optimal_changes=optimal_changes_dict,
            initial_values=self.current_values,
            ref_values=self.ref_params,
            bounds=bounds_dict,
            frozen_params=self.frozen_params
        )

        self._record_run_info(result, free_changes)
        result.metrics['alpha'] = self.alpha
        result.metrics['beta'] = self.beta
        result.metrics['gamma'] = self.gamma
        result.metrics['metric_name'] = self.metric
        result.metrics['penalty'] = self.penalty
        result.metrics['inc'] = self.inc
        result.metrics['bounds_around'] = self.bounds_around
        result.metrics['score_init'] = score_init
        result.metrics['spatial_cost_init_obj'] = self.cost0['spatial']
        result.metrics['global_cost_init_obj'] = self.cost0['global']
        result.metrics['penalty_init_obj'] = self.cost0['penalty']

        # Convergence robustness (dual_annealing restarts + local polish)
        rlog = getattr(self, '_da_restarts_log', None)
        if rlog:
            result.metrics['n_restarts'] = len(rlog)
            result.metrics['restart_objs'] = [d['objective'] for d in rlog]
            result.metrics['restart_nit'] = [d['nit'] for d in rlog]
            result.metrics['restart_nfev'] = [d['nfev'] for d in rlog]
            result.metrics['restart_seeds'] = [d['seed'] for d in rlog]
            result.metrics['restart_objs_raw'] = [d.get('anneal_obj', d['objective']) for d in rlog]
            result.metrics['restart_penalties'] = [d.get('penalty_P', float('nan')) for d in rlog]
            objs = [d['objective'] for d in rlog]
            result.metrics['restart_spread_pct'] = (max(objs) / min(objs) - 1.0) * 100.0 if min(objs) > 0 else float('nan')
        result.metrics['polish'] = getattr(self, '_da_polish', {})
        result.metrics['objective_best_restart'] = min([d['objective'] for d in rlog]) if rlog else None

        # Decomposition of the objective function at the optimum
        S_f, G_f, P_f = self._decomposed_costs(free_changes)
        s0 = self.cost0['spatial'] if self.cost0['spatial'] > 0 else 1.0
        g0 = self.cost0['global'] if self.cost0['global'] > 0 else 1.0
        p0 = self.cost0['penalty'] if self.cost0['penalty'] > 0 else 1.0
        result.metrics['spatial_cost_final_obj'] = S_f
        result.metrics['global_cost_final_obj'] = G_f
        result.metrics['penalty_final_obj'] = P_f
        result.metrics['spatial_over_init'] = S_f / s0
        result.metrics['global_over_init'] = G_f / g0
        result.metrics['penalty_over_init'] = P_f / p0
        if self.gamma is not None:  # normalized mode
            result.metrics['objective_spatial_part'] = self.beta * (S_f / s0)
            result.metrics['objective_global_part'] = self.alpha * (G_f / g0)
            result.metrics['objective_penalty_part'] = self.gamma * (P_f / p0)
            result.metrics['objective_final'] = (result.metrics['objective_spatial_part']
                                                + result.metrics['objective_global_part']
                                                + result.metrics['objective_penalty_part'])
            self.logger.info(f"Objective (normalized): {result.metrics['objective_final']:.6f} = "
                             f"{result.metrics['objective_spatial_part']:.6f} (spatial) + "
                             f"{result.metrics['objective_global_part']:.6f} (global) + "
                             f"{result.metrics['objective_penalty_part']:.6f} (penalty)")
        else:  # legacy mode
            result.metrics['objective_spatial_part'] = (1.0 - self.alpha) * S_f
            result.metrics['objective_global_part'] = self.alpha * G_f
            result.metrics['objective_penalty_part'] = self.penalty * P_f
            result.metrics['objective_final'] = (result.metrics['objective_spatial_part']
                                                + result.metrics['objective_global_part']
                                                + result.metrics['objective_penalty_part'])
        
        tot_spat = 0.0
        tot_glob = 0.0
        tot_spat_init = 0.0
        tot_glob_init = 0.0
        
        for var in self.target_vars:
            w_flux = self.weights_flux.get(var, 0.0)
            w_v = self.weights_vector_var[var]

            res_spat_init = self.bias_flat[var]
            res_glob_init = np.average(self.bias_flat[var], weights=w_v)
            
            d_spat = np.dot(self.sens_matrices_spatial[var], free_changes)
            res_spat = self.bias_flat[var] + d_spat
            
            sens_glob_v = np.average(self.sens_matrices_global[var], axis=0, weights=w_v)
            res_glob = np.average(self.bias_flat[var], weights=w_v) + np.dot(sens_glob_v, free_changes)
            
            if self.metric == 'l2':
                v_spat_init = np.sqrt(np.average(res_spat_init**2, weights=w_v))
                v_spat = np.sqrt(np.average(res_spat**2, weights=w_v))
            else:
                v_spat_init = np.average(np.abs(res_spat_init), weights=w_v)
                v_spat = np.average(np.abs(res_spat), weights=w_v)
            v_glob_init, v_glob = np.abs(res_glob_init), np.abs(res_glob)

            tot_spat += w_flux * v_spat;  tot_glob += w_flux * v_glob
            tot_spat_init += w_flux * v_spat_init;  tot_glob_init += w_flux * v_glob_init

            result.set_var_metrics(var, res_glob, v_spat, v_glob,
                                initial_global_bias=res_glob_init,
                                initial_spatial_cost=v_spat_init)
            self.logger.info(f"[{var}] INIT: global bias {res_glob_init:+.3f}, spatial {v_spat_init:.3f} "
                            f"-> FINAL: global bias {res_glob:+.3f}, spatial {v_spat:.3f}")

        result.metrics['total_spatial_cost'] = tot_spat
        result.metrics['total_global_cost'] = tot_glob
        result.metrics['total_spatial_cost_init'] = tot_spat_init
        result.metrics['total_global_cost_init'] = tot_glob_init

        result.bias_evaluation = self.evaluate_biases(optimal_changes_dict)
        
        self.logger.info(f"Optimization finished. Spatial Cost: {tot_spat:.4f} | Global Cost: {tot_glob:.4f}")
        return result

    # ─────────────────────── g_qp mode (mode A): l2 QCQP ───────────────────────
    def _qp_forms(self):
        """
        Compact l2 quadratic forms of the three cost terms, C(d) = d'Hd + h'd + c
        with d the vector of free parameter changes (n = len(opt_params)):

          S: spatial cost  (weighted average over cells of (x_j . d + b_j)^2)
          G: global cost   (sum over active variables of (xbar . d + bbar)^2)
          P: parameter penalty (squared relative drift from reference)

        The ~10^5 per-cell terms collapse into n x n Hessians, so the whole
        optimization becomes a small-dimension smooth convex program.
        Built to match _decomposed_costs exactly (l2 branch).
        """
        n = len(self.opt_params)
        Hs = np.zeros((n, n)); hs = np.zeros(n); cs = 0.0
        Hg = np.zeros((n, n)); hg = np.zeros(n); cg = 0.0
        Hp = np.zeros((n, n)); hp = np.zeros(n); cp = 0.0
        for var in self.target_vars:
            w = self.weights_flux.get(var, 0.0)
            if w <= 0:
                continue
            X = np.asarray(self.sens_matrices_spatial[var], dtype=float)  # (m, n)
            a = np.asarray(self.weights_vector_var[var], dtype=float)     # (m,)
            b = np.asarray(self.bias_flat[var], dtype=float)              # (m,)
            A = float(a.sum())
            Xa = X * a[:, None]
            Hs += w * (Xa.T @ X) / A
            hs += 2.0 * w * (Xa.T @ b) / A
            cs += w * float(b @ (a * b)) / A
            xbar = Xa.sum(axis=0) / A                                     # (n,)
            bbar = float(a @ b) / A
            Hg += w * np.outer(xbar, xbar)
            hg += 2.0 * w * bbar * xbar
            cg += w * bbar * bbar
        for i, p in enumerate(self.opt_params):
            refv = self.ref_params.get(p)
            if refv is None or refv == 0:
                continue
            dref = refv - self.current_values[p]
            r2 = refv * refv
            Hp[i, i] += 1.0 / r2
            hp[i] += -2.0 * dref / r2
            cp += (dref / refv) ** 2
        return Hs, hs, cs, Hg, hg, cg, Hp, hp, cp

    def _solve_box_qp(self, Q: np.ndarray, q: np.ndarray, x0: np.ndarray) -> np.ndarray:
        """
        Minimize d'Qd + q'd (convex, Q symmetric PSD) over the parameter box.

        Exact active-set (Hildreth) method: finite termination, deterministic,
        KKT certificate at machine precision. It is required here because these
        QPs have condition numbers ~1e15-1e16 (S-Hessian: ~18 active curvature
        directions out of 22), where L-BFGS-B / SLSQP / trust-constr stall with
        O(10%–100%) KKT residuals (measured on this exact problem set).
        Returns the change vector d* (a minimum-norm representative where the
        optimum is a face).
        """
        n = len(q)
        C = Q + Q.T                                  # grad f = C d + q
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        d = np.clip(np.asarray(x0, dtype=float), lo, hi).copy()
        active = np.zeros(n, dtype=bool)
        at_hi = np.zeros(n, dtype=bool)
        for i in range(n):
            if d[i] <= lo[i]:
                active[i] = True
            elif d[i] >= hi[i]:
                active[i] = True
                at_hi[i] = True
        for _ in range(3 * n + 20):
            Fw = np.where(~active)[0]
            if len(Fw) == 0:
                break
            Aw = np.where(active)[0]
            rhs = -q[Fw] - (C[np.ix_(Fw, Aw)] @ d[Aw] if Aw.size else 0.0)
            CFF = C[np.ix_(Fw, Fw)]
            try:
                dF = np.linalg.solve(CFF, rhs)
            except np.linalg.LinAlgError:
                dF = np.linalg.lstsq(CFF, rhs, rcond=None)[0]
            d_new = d.copy()
            d_new[Fw] = dF
            # ratio test: largest step that hits the nearest bound
            alpha, hit = 1.0, None
            for k, i in enumerate(Fw):
                dd = dF[k] - d[i]
                if dd < 0:
                    t = (lo[i] - d[i]) / dd
                    if t < alpha:
                        alpha, hit = t, i
                elif dd > 0:
                    t = (hi[i] - d[i]) / dd
                    if t < alpha:
                        alpha, hit = t, i
            d = d + alpha * (d_new - d)
            if hit is not None:
                at_hi[hit] = d[hit] > 0.5 * (lo[hit] + hi[hit])
                active[hit] = True
                continue
            # full step taken: KKT? release the worst violated active multiplier
            g = C @ d + q
            mult = np.array([g[i] if not at_hi[i] else -g[i] for i in Aw]) \
                if Aw.size else np.array([])
            tol = 1e-9 * (np.abs(g).max() if g.size else 0.0) + 1e-12
            bad_mask = mult < -tol
            if not bad_mask.any():
                break   # KKT satisfied
            bad_idx = np.nonzero(bad_mask)[0]
            i_rel = Aw[bad_idx[int(np.argmin(mult[bad_mask]))]]
            active[i_rel] = False
        return d

    def _solve_gqp(self):
        """
        Mode A: the global cost is anchored and then treated as a HARD
        constraint; the spatial cost is minimized along the resulting surface:

            1) anchor   d_a = argmin  G/G0 + gamma * P/P0          (box bounds)
            2) result   d   = argmin  S/S0 + gamma * P/P0
                         s.t.  G/G0 <= (1 + X%) * G(d_a)/G0 ,      box bounds

        (gamma = 0 in step 1 reproduces the pure min-G anchor.)
        Gmin (pure, gamma-free) is still reported as a diagnostic reference.
        Solved exactly via Lagrangian bisection on the constraint multiplier
        (convex duality -> zero gap, no restarts, no heuristics). The resulting
        optimal face (null space of Hs + gamma*Hp + lambda*Hg) contains all
        equivalent solutions; `gqp_n_alternatives` of them are sampled and
        returned (first entry = the main solution).

        Returns (best_free_changes, info_dict).
        """
        if self._qp_forms_cache is None:
            self._qp_forms_cache = self._qp_forms()
        Hs, hs, cs, Hg, hg, cg, Hp, hp, cp = self._qp_forms_cache
        n = len(self.opt_params)

        s0 = cs if cs > 0 else 1.0
        g0 = cg if cg > 0 else 1.0
        p0 = cp if cp > 0 else 1.0
        gamma = float(self.gamma) if self.gamma is not None else 0.0

        Hsn, hsn = Hs / s0, hs / s0
        Hgn, hgn = Hg / g0, hg / g0
        Hpn, hpn = Hp / p0, hp / p0

        def S_frac(d): return float(d @ Hs @ d + hs @ d + cs) / s0
        def G_frac(d): return float(d @ Hg @ d + hg @ d + cg) / g0
        def P_frac(d): return float(d @ Hp @ d + hp @ d + cp) / p0
        def F_val(d):  return S_frac(d) + gamma * P_frac(d)

        # Objective Hessian of the Lagrangian at lambda=0; add a tiny ridge if
        # it is not positive definite so that every inner solve has a unique
        # solution (values are unaffected at working precision).
        Hf0 = Hsn + gamma * Hpn
        ridge = 0.0
        if np.linalg.eigvalsh(Hf0).min() < 1e-9:
            ridge = 1e-10 * max(1.0, float(np.trace(Hf0)) / max(n, 1))
            Hf0 = Hf0 + ridge * np.eye(n)
            self.logger.warning(
                "g_qp: objective Hessian not positive definite; added ridge "
                f"{ridge:.1e} (value unaffected at working precision).")

        # (1) Anchor the G surface with the drift-aware objective:
        #         argmin   G/G0 + gamma * P/P0    (box bounds)
        #     gamma = 0 -> the pure min-G corner (previous behaviour). The
        #     anchor fixes the G-level that the X% allowance band is applied to.
        d_anchor = self._solve_box_qp(Hgn + gamma * Hpn, hgn + gamma * hpn, np.zeros(n))
        G_anchor_frac = G_frac(d_anchor)
        P_anchor_frac = P_frac(d_anchor)
        # Pure (gamma-free) best global cost under the box — diagnostic reference
        d_g = self._solve_box_qp(Hg, hg, np.zeros(n))
        Gmin_frac = G_frac(d_g)
        budget = (1.0 + self.gqp_allowance / 100.0) * G_anchor_frac
        self.logger.info(
            f"g_qp: anchor argmin(G/G0 + {gamma:g}*P/P0) at G/G0={G_anchor_frac:.6f} "
            f"(P/P0={P_anchor_frac:.6f}; pure Gmin/G0={Gmin_frac:.6f}); "
            f"budget = (1 + {self.gqp_allowance:g}%) * G_anchor = {budget:.6f}")

        def inner(lam):
            return self._solve_box_qp(Hf0 + lam * Hgn, hsn + gamma * hpn + lam * hgn, warm)

        warm = np.zeros(n)
        d0 = self._solve_box_qp(Hf0, hsn + gamma * hpn, warm)
        G_at_0 = G_frac(d0)

        # (2) Bisection on lambda: G(d(lambda)) is non-increasing in lambda
        if G_at_0 <= budget:
            lam_star = 0.0
            d_star = d0
            self.logger.info("g_qp: S-optimal point already satisfies the G budget; constraint inactive.")
        else:
            lo, hi = 0.0, 1.0
            warm = d0
            while G_frac(inner(hi)) > budget and hi < 1e6:
                lo = hi
                hi *= 2.0
                warm = self._solve_box_qp(Hf0 + hi * Hgn, hsn + gamma * hpn + hi * hgn, warm)
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                warm = self._solve_box_qp(Hf0 + mid * Hgn, hsn + gamma * hpn + mid * hgn, warm)
                if G_frac(warm) > budget:
                    lo = mid
                else:
                    hi = mid
            lam_star = 0.5 * (lo + hi)
            # Safeguard feasibility (guards against any flat/numerical edge)
            warm = np.zeros(n)
            d_star = self._solve_box_qp(Hf0 + lam_star * Hgn, hsn + gamma * hpn + lam_star * hgn, warm)
            guard = 0
            while G_frac(d_star) > budget * (1.0 + 1e-9) and guard < 40:
                lam_star *= 1.5
                d_star = self._solve_box_qp(Hf0 + lam_star * Hgn, hsn + gamma * hpn + lam_star * hgn, warm)
                warm = d_star
                guard += 1
        F_star = F_val(d_star)
        G_star = G_frac(d_star)
        # Duality certificate: strong duality holds (convex + Slater), so the
        # dual value at lambda* must match the primal value.
        dual_val = F_val(d_star) + lam_star * (G_star - budget)
        dual_rel_gap = abs(F_star - dual_val) / max(F_star, 1e-300)

        # (3) Equivalent solutions on the optimal face (null space of the
        #     active Lagrangian Hessian); sample gqp_n_alternatives - 1 of them
        A = Hf0 + lam_star * Hgn
        eigvals, E = np.linalg.eigh(A)
        smax = float(np.abs(eigvals).max()) if eigvals.size else 0.0
        tol = smax * max(n, 1) * np.finfo(float).eps * 100.0
        null_mask = np.abs(eigvals) < tol
        dim = int(null_mask.sum())
        Q = E[:, null_mask].T if dim > 0 else np.empty((0, n))

        lo_box = np.array([f[0] for f in self.bounds])
        hi_box = np.array([f[1] for f in self.bounds])
        n_alt = max(1, int(self.gqp_n_alternatives))
        alts = [d_star]
        if dim > 0 and n_alt > 1:
            seed_base = int(self.seed) if self.seed is not None else 0
            rng = np.random.default_rng(seed_base + 1_000_003)
            for _ in range(4000):
                if len(alts) >= n_alt:
                    break
                z = rng.uniform(-0.25, 0.25, size=dim)
                d = d_star + Q.T @ z
                if np.any(d < lo_box - 1e-12) or np.any(d > hi_box + 1e-12):
                    continue
                if G_frac(d) > budget * (1.0 + 1e-9):
                    continue
                if F_val(d) > F_star + 1e-8:
                    continue
                alts.append(d)
        while len(alts) < n_alt:
            alts.append(d_star)
        degenerate = all(a is d_star for a in alts[1:])
        if degenerate:
            msg = ("g_qp: optimal point is isolated (face dimension 0 or alternatives "
                   "outside the box); returned set degenerates to the main solution.")
            self.logger.warning(msg)
        else:
            self.logger.info(f"g_qp: optimal face dimension = {dim}; sampled {len(alts)} alternative sets.")

        idx = {p: i for i, p in enumerate(self.opt_params)}
        alternatives = []
        for d in alts:
            params = {}
            for p in self.params_names:
                if p in idx:
                    params[p] = float(self.current_values[p] + d[idx[p]])
                else:
                    params[p] = float(self.current_values[p])
            alternatives.append({
                'params': params,
                'spatial_over_init': float(S_frac(d)),
                'global_over_init': float(G_frac(d)),
                'penalty_over_init': float(P_frac(d)),
                'objective': float(F_val(d)),
            })

        info = {
            'Gmin_frac': Gmin_frac,
            'G_anchor_frac': G_anchor_frac,
            'P_anchor_frac': P_anchor_frac,
            'd_anchor': d_anchor,
            'budget': budget,
            'lam_star': lam_star,
            'face_dim': dim,
            'dual_rel_gap': dual_rel_gap,
            'ridge': ridge,
            'F_star': F_star,
            'S_frac': S_frac(d_star),
            'G_frac': G_star,
            'P_frac': P_frac(d_star),
            'alternatives': alternatives,
            'deg_alternatives': degenerate,
        }
        return d_star, info

    def evaluate_biases(self, optimal_changes_dict: dict) -> dict:
        """
        Calculates initial and final regional biases from 2D maps.

        Args:
            optimal_changes_dict: Mapping of parameter names to optimal changes.

        Returns:
            A structured dictionary populating the unified TuningResult tables.
        """
        import xarray as xr
        import numpy as np
        
        evaluation = {'targets': [], 'diagnostics': []}

        for var in self.target_vars:
            b_init_map = self.bias_maps_2d[var]
            ref_map = self.ref_maps_2d.get(var)
            delta_pred = xr.zeros_like(b_init_map)

            # Reconstruct the full predicted 2D map
            for p in self.opt_params:
                slope = self.ds_sens.sel(variable=var, parameter=p).slope
                delta_pred += slope.fillna(0) * optimal_changes_dict[p]

            b_final_map = b_init_map + delta_pred
            var_w = self.weights_flux.get(var, 0.0)

            for region, bounds in REGION_BOUNDS.items():
                reg_w = self.weights_region.get(region, 0.0)
                combined_w = var_w * reg_w

                low, high = bounds
                lat = b_init_map.lat
                
                # Area-weighted regional mask
                cos_lat = np.cos(np.deg2rad(lat))
                reg_mask = cos_lat.where((lat >= low) & (lat <= high), 0.0)

                init_val = float(b_init_map.weighted(reg_mask).mean().values)
                final_val = float(b_final_map.weighted(reg_mask).mean().values)
                ref_val = float(ref_map.weighted(reg_mask).mean().values) if ref_map is not None else None

                row_data = {
                    'variable': var,
                    'season': 'ALL',
                    'region': region,
                    'weight': combined_w,
                    'ref_val': ref_val,
                    'model_init': ref_val + init_val if ref_val is not None else None,
                    'model_final': ref_val + final_val if ref_val is not None else None,
                    'bias_init': init_val,
                    'bias_final': final_val,
                    'status': 'IMPROVED' if abs(final_val) < abs(init_val) else 'WORSENED'
                }

                if combined_w > 0:
                    evaluation['targets'].append(row_data)
                else:
                    evaluation['diagnostics'].append(row_data)

        return evaluation