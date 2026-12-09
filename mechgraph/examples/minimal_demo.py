"""Small synthetic Fisher-KPP travelling wave; no files or API requests.

Run after installing the package: python -B examples/minimal_demo.py
This is a reduced-budget smoke run, not a performance benchmark.
"""
import numpy as np
from mechgraph import MechGraphSearcher, SearchConfig, Trajectory


def main():
    x = np.linspace(-6.0, 6.0, 32)
    t = np.linspace(0.0, 0.6, 16)

    def observation(shift):
        # Exact travelling wave for u_t = u_xx + u*(1-u).
        argument = (x[:, None] - 5/np.sqrt(6)*t[None, :] + shift)/np.sqrt(6)
        return Trajectory(t=t, fields={"u0": 1/(1+np.exp(argument))**2}, coordinates={"x": x})

    config = SearchConfig(use_llm=False, rounds=1, noise_sigma=0.0,
        linear_fits_per_field_round=2, nonlinear_fits_per_field_round=0,
        reduce_fits_per_field_round=2, final_refit_candidates=1, max_terms=3)
    result = MechGraphSearcher(config).fit(observation(0.0), observation(0.8))
    for name, rhs in result.equations.items():
        print(f"d({name})/dt = {rhs}")
    print("Completed rounds:", result.diagnostics["completed_rounds"])
    print("HTTP calls:", result.diagnostics["total_API_calls"])
    print("Fits:", result.diagnostics["fit_calls"])


if __name__ == "__main__":
    main()
