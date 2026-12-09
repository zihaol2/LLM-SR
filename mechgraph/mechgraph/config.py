"""Search budgets and scoped configuration for the public MechGraph API."""
import os
import copy
from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading

DEFAULT_SETTINGS={
 'method_name':'MechGraph',
 'prior_level':'D0V1',
 'rounds':10,
 'temperature':0.6,
 'early_stop_enabled':False,
 'allow_nonformal_single_split':False,
 'compact_prompt':True,
 'stateless_llm_context':True,
 'json_mode':True,
 'frontier_limit':10,
 'bootstrap_frontier_limit':4,
 'bootstrap_stlsq_thresholds':[1e-3,1e-2,.05,.1,.5],
 'bootstrap_stlsq_iterations':8,
 'bootstrap_ridge_alpha':1e-5,
 'bootstrap_collinearity_threshold':.999,
 'bootstrap_max_terms':8,
 'max_terms':8,
 'probe_parameter_values':[-1.,-.1,.1,.5,1.,2.],
 'probe_cache_bytes':2*1024**3,
 'probe_cache_dtype':'float32',
 'probe_rank_floor':1e-30,
 'coarse_parameters':[-1.,-.1,.1,.5,1.,2.],
 'nonlinear_parameter_bounds':[-20.,20.],
 'linear_fits_per_field_round':50,
 'nonlinear_fits_per_field_round':100,
 'reduce_fits_per_field_round':40,
 'score_eps':1e-11,
 'final_refit_candidates':5,
 'final_refit_max_nfev':200,
 'new_roots_per_call':4,
 'core_reduce_enabled':False,
 'lambda':.1,
 'seed':4204,
 'llm_enabled':False,
 'decode_roles':True,
 'windows_1d':40,
 'noise_sigma':'auto',
 'numerical_backend':'compiled_chain',
 'model':'deepseek-flash-1017',
 'base_url':'',
 'max_tokens':4096,
 'max_input_tokens':32000,
 'reference_access':False,
 'final_rule':'Top-5 Train high-budget VarPro, frozen Val score minimum',
 'sampling_schedule':'All active graph nodes probed every round; best multiscale parameter variant per parent extension',
 'parent_extensions_per_queue':10,
 'candidate_ranking':'Global independent linear/nonlinear NSGA-II nondominated fronts of (probe_relative_MSE, complexity); boundary complexity then MSE; parent Top-10 generation retained',
 'queue_schedule':'merge four queues, deduplicate supports, independent Pareto front selection for linear 50 / nonlinear 100',
 'frontier_scope':'Previous frontier plus all valid current-round fits; complete Archive for recombination',
 'frontier_rule':'Val Pareto first, then Val score fill to 10; Pareto overflow resolved by Val score',
 'API_failure_policy':'No automatic retry; record unavailable expansion/role; initialization failure is explicit',
}

SETTINGS = copy.deepcopy(DEFAULT_SETTINGS)
_SEARCH_LOCK = threading.RLock()


@dataclass(frozen=True)
class SearchConfig:
    """The method defaults; smaller budgets may be chosen for a smoke demo.

    ``use_llm=False`` disables initialization, expansion, and semantic calls.
    Fits in a single Python process are serialized because the numerical
    modules share a scoped settings dictionary. Use processes for parallelism.
    """

    rounds: int = 10
    seed: int = 4204
    use_llm: bool = False
    decode_roles: bool = True
    temperature: float = 0.6
    model: str | None = None
    base_url: str | None = None
    max_tokens: int = 4096
    max_input_tokens: int = 32000
    json_mode: bool = True
    linear_fits_per_field_round: int = 50
    nonlinear_fits_per_field_round: int = 100
    reduce_fits_per_field_round: int = 40
    final_refit_candidates: int = 5
    final_refit_max_nfev: int = 200
    max_terms: int = 8
    frontier_limit: int = 10
    numerical_backend: str = "compiled_chain"
    noise_sigma: float | str = "auto"
    allow_explicit_time: bool = False

    def __post_init__(self):
        for name in ("use_llm", "decode_roles", "json_mode", "allow_explicit_time"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name in ("rounds", "max_tokens", "max_input_tokens", "max_terms",
                     "frontier_limit", "final_refit_candidates", "final_refit_max_nfev"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("linear_fits_per_field_round", "nonlinear_fits_per_field_round",
                     "reduce_fits_per_field_round"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if self.max_terms > 8 or self.frontier_limit > 10:
            raise ValueError("The method supports max_terms<=8 and frontier_limit<=10")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be finite and in [0, 2]")
        if self.numerical_backend not in ("reference", "compiled_chain", "guarded_fused_2d"):
            raise ValueError("Unknown numerical backend")
        if self.noise_sigma != "auto":
            sigma = float(self.noise_sigma)
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError("noise_sigma must be 'auto' or a nonnegative finite number")

    def settings(self):
        settings = copy.deepcopy(DEFAULT_SETTINGS)
        for name in ("rounds", "seed", "temperature", "max_tokens", "max_input_tokens",
                     "json_mode", "linear_fits_per_field_round", "nonlinear_fits_per_field_round",
                     "reduce_fits_per_field_round", "final_refit_candidates", "final_refit_max_nfev",
                     "max_terms", "frontier_limit", "numerical_backend", "noise_sigma", "decode_roles"):
            settings[name] = getattr(self, name)
        settings["llm_enabled"] = self.use_llm
        settings["bootstrap_max_terms"] = min(DEFAULT_SETTINGS["bootstrap_max_terms"], self.max_terms)
        settings["bootstrap_frontier_limit"] = min(DEFAULT_SETTINGS["bootstrap_frontier_limit"], self.frontier_limit)
        settings["model"] = self.model or os.environ.get("MECHGRAPH_MODEL") or DEFAULT_SETTINGS["model"]
        settings["base_url"] = self.base_url or os.environ.get("MECHGRAPH_BASE_URL", "")
        return settings


@contextmanager
def configured(config, cache_dir):
    """Preserve the shared dictionary identity used by the numerical modules."""
    with _SEARCH_LOCK:
        previous = copy.deepcopy(SETTINGS)
        try:
            SETTINGS.clear()
            SETTINGS.update(config.settings())
            SETTINGS["cache_dir"] = str(cache_dir)
            yield
        finally:
            SETTINGS.clear()
            SETTINGS.update(previous)
