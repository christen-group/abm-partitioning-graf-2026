# Changelog

All notable changes to this repository are documented here. Versions follow
[Semantic Versioning](https://semver.org/); each GitHub release is archived on
Zenodo under the concept DOI [10.5281/zenodo.25292488](https://doi.org/10.5281/zenodo.25292488).

## [1.1.0] – 2026-12-17

Accompanies arXiv:2612.26621v2.

### Added
- `controlled/supplier_turnover.py`: per-timestep supplier-relation retention,
  eligibility, turnover and retained-edge share for the four controlled scenarios
  and the paired regional supply-disruption scenario (pre/post windows).
  Run with `python -m controlled.supplier_turnover`.
- `controlled/output/tables/supplier_turnover_summary.csv`: its output.
- `CHANGELOG.md`.

### Changed
- `CITATION.cff`: version, release date, repository URL, DOI and preferred citation.
- `README.md`: reproduction step for the turnover analysis; arXiv reference.

### Unchanged
- Simulation code, configurations, and all v1.0.0 tables and figures. The new
  script re-runs the controlled simulations with the published seeds; it
  reproduces the published supplier-retention values exactly.

## [1.0.0] – 2026-12-16

Initial release accompanying arXiv:2612.26621v1.
