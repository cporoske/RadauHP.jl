# Changelog

All notable changes to RadauHP are documented in this file.

## [0.2.0] - 2026-12-27

### Breaking changes

- Rename `MeshOptions` keyword arguments to consistent names and remove the old names: `method` → `refinement`, `iteration` → `max_refinements`, `nodes_min` → `min_nodes_per_interval`, `nodes_max` → `max_nodes_per_interval`, `splitmult` → `split_factor`, and `rho` → `ratio_threshold`.
- Rename the mesh-refinement strategies to canonical names: `:hp_curvature` → `:hp_curvature_uniform`, `:hp_darby2_cdf` → `:hp_curvature_cdf`, `:hp_darby2_cdf_maxcurv` → `:hp_curvature_cdf_multistate`, `:hp_residual_peak` → `:hp_error_peaks`, `:ph_log` → `:p_then_h_log`, `:hp_legendre_decay` → `:hp_legendre_decay_uniform`, and `:hp_legendre_curvature` → `:hp_legendre_decay_cdf`. Unknown names now raise an `ArgumentError`.
- Rename the `solve` keyword `mesh_method` to `mesh_refinement`.
- Remove the `OCPProblem(derivatives=...)` option; select the Hessian with `solve(...; hessian=:exact)` or `hessian=:limited_memory`.
- Reported costates now follow the standard minimization convention `H = L + λᵀf`; their sign is reversed relative to v0.1.0, and the reported Hamiltonian is computed consistently with them.
- Default mesh settings now use `initial_nodes_per_interval = 5` and `tolerance = 1e-6` (with `max_refinements = 10` and `:hp_curvature_uniform` as the default strategy).

### Added

- Structured constraint and bound multipliers through `res.multipliers` (also `res.nlp.multipliers`), covering state, control, path, time, parameter, event, duration, and linkage constraints.
- Validated `ipopt_options` pass-through, explicit `hessian` selection, and per-solve `mesh_refinement` configuration.
- Per-mesh diagnostics in `res.mesh_history`: iteration count, elapsed and NLP times, NLP size, and raw solver status.
- PMP regression coverage for Darby, Dubins, Brachistochrone, and Moonlander, including closed-form costates and transversality/complementarity checks.
- KKT and complementarity tests for the structured multipliers across representative examples.

### Fixed

- Correct the transformed-adjoint costate mapping to `λ_nodes = μ / w` and terminal `λ = Dᵀμ`, and correct the analytic reference costate in the Darby example.
- Fix README math rendering and update installation instructions for the registered package.

### Documentation

- Document the PMP sign convention, solver configuration, mesh diagnostics, and structured multiplier conventions.
- Regenerate the example, benchmark, and mesh-method reports with the corrected costates and updated defaults.
