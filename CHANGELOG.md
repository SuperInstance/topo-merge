# Changelog
## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet version synced; README related-crates cross-links.

## 0.2.0

### Fixed
- H1 is now persistent homology over Z/2. A square's loop dies at its diagonal instead of never.
- `bottleneck_distance` is exact (it was a greedy estimate) and returns a `Result`.
- `MergeParams::consensus_threshold` is used: fewer agents than this is never `Confirmed`.
- Confidence scores no longer depend on the unit of the coordinates.
- Non-finite coordinates and weights are errors. A weight of zero or less is no longer replaced by 1.
- An empty distance matrix gives an empty diagram.

### Changed
- `PersistenceDiagram::compute` returns a `Result`; at most 256 points. `merge` has the same limit.
- `VietorisRipsComplex::build` and `filtration` return `Option` (limits 256 and 40 points).
- `DistanceMatrix::set` returns a `Result`; `get` returns NaN for a pair that does not exist.
- Cosine distance rejects zero vectors.

## [0.1.0] - 2026-06-08
### Added
- Initial release
