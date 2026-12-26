//! Persistent homology computation (H0 and H1) for filtrations.

use crate::distance::DistanceMatrix;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// A persistent feature: born at some epsilon, dies at another.
#[derive(Debug, Clone, PartialEq)]
pub struct PersistenceFeature {
    /// Dimension of the feature (0 = connected component, 1 = loop).
    pub dim: usize,
    /// Epsilon value where the feature appears.
    pub birth: f64,
    /// Epsilon value where the feature dies (f64::INFINITY if it persists forever).
    pub death: f64,
}

impl Serialize for PersistenceFeature {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("PersistenceFeature", 3)?;
        state.serialize_field("dim", &self.dim)?;
        state.serialize_field("birth", &self.birth)?;
        if self.death == f64::INFINITY {
            state.serialize_field("death", &None::<f64>)?;
        } else {
            state.serialize_field("death", &Some(self.death))?;
        }
        state.end()
    }
}

impl<'de> Deserialize<'de> for PersistenceFeature {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Helper {
            dim: usize,
            birth: f64,
            death: Option<f64>,
        }
        let h = Helper::deserialize(deserializer)?;
        Ok(PersistenceFeature {
            dim: h.dim,
            birth: h.birth,
            death: h.death.unwrap_or(f64::INFINITY),
        })
    }
}

impl PersistenceFeature {
    /// Persistence = death - birth. Higher means more significant.
    pub fn persistence(&self) -> f64 {
        self.death - self.birth
    }

    /// Whether this feature persists to infinity (never dies).
    pub fn is_infinite(&self) -> bool {
        self.death == f64::INFINITY
    }
}

/// The most points a diagram is computed for. Work grows with their cube.
pub const MAX_POINTS: usize = 256;

/// The most bars `bottleneck_distance` accepts in one diagram.
pub const MAX_BARS: usize = 1024;

/// Why a diagram or a distance between diagrams could not be computed.
#[derive(Debug, thiserror::Error)]
pub enum DiagramError {
    #[error("{points} points exceed the limit of {limit}")]
    TooManyPoints { points: usize, limit: usize },
    #[error("distances are missing, negative or not finite")]
    InvalidDistances,
    #[error("{bars} bars exceed the limit of {limit}")]
    TooManyBars { bars: usize, limit: usize },
    #[error("a feature has a non-finite birth or dies before it is born")]
    InvalidFeature,
}

/// A persistence diagram: collection of persistent features.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PersistenceDiagram {
    /// The features.
    pub features: Vec<PersistenceFeature>,
}

/// Barcode representation of persistence.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Barcode {
    /// Bars sorted by birth time.
    pub bars: Vec<PersistenceFeature>,
}

impl PersistenceDiagram {
    /// Create an empty diagram.
    pub fn empty() -> Self {
        Self { features: vec![] }
    }

    /// Compute the H0 and H1 persistence diagram of the Vietoris-Rips filtration.
    ///
    /// Every finite H0 bar and one infinite one are listed, plus each H1 bar with
    /// `death > birth`. In the full filtration every loop is eventually filled,
    /// so no H1 bar is infinite. More than [`MAX_POINTS`] points, or a matrix
    /// with missing, negative or non-finite distances, is an error.
    pub fn compute(dm: &DistanceMatrix) -> Result<Self, DiagramError> {
        let n = dm.n;
        if n > MAX_POINTS {
            return Err(DiagramError::TooManyPoints {
                points: n,
                limit: MAX_POINTS,
            });
        }
        if dm.data.len() != n * n.saturating_sub(1) / 2
            || !dm.data.iter().all(|d| d.is_finite() && *d >= 0.0)
        {
            return Err(DiagramError::InvalidDistances);
        }
        if n == 0 {
            return Ok(Self::empty());
        }

        let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(dm.data.len());
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j, dm.get(i, j)));
            }
        }
        edges.sort_by(|a, b| a.2.total_cmp(&b.2));

        // H0: each edge that joins two components ends one bar.
        let mut features = Vec::new();
        let mut parent: Vec<usize> = (0..n).collect();
        let mut positive = 0; // edges that close a loop
        for &(a, b, dist) in &edges {
            let ra = find(&mut parent, a);
            let rb = find(&mut parent, b);
            if ra == rb {
                positive += 1;
            } else {
                parent[ra] = rb;
                features.push(PersistenceFeature {
                    dim: 0,
                    birth: 0.0,
                    death: dist,
                });
            }
        }
        features.push(PersistenceFeature {
            dim: 0,
            birth: 0.0,
            death: f64::INFINITY,
        });
        features.extend(compute_h1(&edges, n, positive));
        Ok(Self { features })
    }

    /// Get features of a specific dimension.
    pub fn features_by_dim(&self, dim: usize) -> Vec<&PersistenceFeature> {
        self.features.iter().filter(|f| f.dim == dim).collect()
    }

    /// Number of H0 features (connected components over the filtration).
    pub fn h0_count(&self) -> usize {
        self.features.iter().filter(|f| f.dim == 0).count()
    }

    /// Number of H1 features (loops).
    pub fn h1_count(&self) -> usize {
        self.features.iter().filter(|f| f.dim == 1).count()
    }

    /// Convert to barcode representation.
    pub fn barcode(&self) -> Barcode {
        let mut bars = self.features.clone();
        bars.sort_by(|a, b| {
            a.birth
                .partial_cmp(&b.birth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Barcode { bars }
    }

    /// The bottleneck distance to another diagram, computed separately for each
    /// dimension, taking the largest.
    ///
    /// Points are compared in the max norm, and a finite bar may be matched to
    /// the diagonal at cost `persistence / 2`. Infinite bars can only be matched
    /// to infinite bars; if their numbers differ the distance is infinite.
    pub fn bottleneck_distance(&self, other: &PersistenceDiagram) -> Result<f64, DiagramError> {
        for f in self.features.iter().chain(&other.features) {
            if !(f.birth.is_finite() && f.death >= f.birth) {
                return Err(DiagramError::InvalidFeature);
            }
        }
        let total = self.features.len().max(other.features.len());
        if total > MAX_BARS {
            return Err(DiagramError::TooManyBars {
                bars: total,
                limit: MAX_BARS,
            });
        }
        let dims: std::collections::BTreeSet<usize> = self
            .features
            .iter()
            .chain(&other.features)
            .map(|f| f.dim)
            .collect();
        Ok(dims.into_iter().fold(0.0, |worst, dim| {
            worst.max(bottleneck(&self.features, &other.features, dim))
        }))
    }

    /// Most persistent feature (highest persistence value).
    pub fn most_persistent(&self) -> Option<&PersistenceFeature> {
        self.features
            .iter()
            .filter(|f| f.death != f64::INFINITY)
            .max_by(|a, b| {
                a.persistence()
                    .partial_cmp(&b.persistence())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// H1 by column reduction of the triangle boundary matrix over Z/2.
///
/// `edges` are in filtration order. Each triangle is visited when its longest
/// edge (the last one in that order) appears. A column that does not reduce to
/// zero ends the loop born at its latest edge.
fn compute_h1(edges: &[(usize, usize, f64)], n: usize, positive: usize) -> Vec<PersistenceFeature> {
    let mut order = vec![0usize; n * n];
    for (e, &(a, b, _)) in edges.iter().enumerate() {
        order[a * n + b] = e;
        order[b * n + a] = e;
    }
    let mut columns: Vec<Option<Vec<usize>>> = vec![None; edges.len()];
    let mut features = Vec::new();
    let mut paired = 0;
    for (e, &(a, b, diameter)) in edges.iter().enumerate() {
        for c in 0..n {
            if paired == positive {
                return features;
            }
            if c == a || c == b {
                continue;
            }
            let (x, y) = (order[a * n + c], order[b * n + c]);
            if x > e || y > e {
                continue;
            }
            // Edge indices of the boundary, ascending: the pivot is the last.
            let mut column = vec![x.min(y), x.max(y), e];
            while let Some(&pivot) = column.last() {
                match &columns[pivot] {
                    Some(other) => column = symmetric_difference(&column, other),
                    None => {
                        let birth = edges[pivot].2;
                        if diameter > birth {
                            features.push(PersistenceFeature {
                                dim: 1,
                                birth,
                                death: diameter,
                            });
                        }
                        columns[pivot] = Some(column);
                        paired += 1;
                        break;
                    }
                }
            }
        }
    }
    features
}

/// Sum over Z/2 of two ascending index lists.
fn symmetric_difference(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Exact bottleneck distance in one dimension.
fn bottleneck(a: &[PersistenceFeature], b: &[PersistenceFeature], dim: usize) -> f64 {
    let split = |all: &[PersistenceFeature]| {
        let mut finite = Vec::new();
        let mut births = Vec::new();
        for f in all.iter().filter(|f| f.dim == dim) {
            if f.death.is_finite() {
                finite.push((f.birth, f.death));
            } else {
                births.push(f.birth);
            }
        }
        births.sort_by(f64::total_cmp);
        (finite, births)
    };
    let (a, a_inf) = split(a);
    let (b, b_inf) = split(b);
    if a_inf.len() != b_inf.len() {
        return f64::INFINITY;
    }
    let infinite_cost = a_inf
        .iter()
        .zip(&b_inf)
        .fold(0.0, |m: f64, (x, y)| m.max((x - y).abs()));

    let (n, m) = (a.len(), b.len());
    let half = |p: (f64, f64)| p.1 / 2.0 - p.0 / 2.0;
    let pair = |i: usize, j: usize| (a[i].0 - b[j].0).abs().max((a[i].1 - b[j].1).abs());
    // Left: the bars of `a`, then one diagonal slot per bar of `b`.
    // Right: the bars of `b`, then one diagonal slot per bar of `a`.
    let cost = |l: usize, r: usize| match (l < n, r < m) {
        (true, true) => pair(l, r),
        (true, false) if r - m == l => half(a[l]),
        (false, true) if l - n == r => half(b[r]),
        (false, false) => 0.0,
        _ => f64::INFINITY,
    };
    let size = n + m;
    let mut candidates = vec![0.0];
    for (i, &p) in a.iter().enumerate() {
        candidates.push(half(p));
        candidates.extend((0..m).map(|j| pair(i, j)));
    }
    candidates.extend(b.iter().map(|&p| half(p)));
    candidates.sort_by(f64::total_cmp);
    candidates.dedup();

    let (mut lo, mut hi) = (0, candidates.len() - 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if perfect_matching(size, |l, r| cost(l, r) <= candidates[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    infinite_cost.max(candidates[lo])
}

/// Is there a perfect matching? Breadth-first augmenting paths, no recursion.
fn perfect_matching(size: usize, allowed: impl Fn(usize, usize) -> bool) -> bool {
    let mut left_of = vec![usize::MAX; size];
    let mut right_of = vec![usize::MAX; size];
    for start in 0..size {
        let mut from = vec![usize::MAX; size];
        let mut queue = vec![start];
        let mut head = 0;
        let mut free = None;
        'search: while head < queue.len() {
            let l = queue[head];
            head += 1;
            for r in 0..size {
                if from[r] == usize::MAX && allowed(l, r) {
                    from[r] = l;
                    if left_of[r] == usize::MAX {
                        free = Some(r);
                        break 'search;
                    }
                    queue.push(left_of[r]);
                }
            }
        }
        let Some(mut r) = free else {
            return false;
        };
        while r != usize::MAX {
            let l = from[r];
            let next = right_of[l];
            left_of[r] = l;
            right_of[l] = r;
            r = next;
        }
    }
    true
}

impl fmt::Display for PersistenceDiagram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PersistenceDiagram(H0={}, H1={})",
            self.h0_count(),
            self.h1_count()
        )
    }
}

impl fmt::Display for PersistenceFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let death_str = if self.death == f64::INFINITY {
            "∞".to_string()
        } else {
            format!("{:.3}", self.death)
        };
        write!(
            f,
            "H{}({:.3} → {}, pers={:.3})",
            self.dim,
            self.birth,
            death_str,
            self.persistence()
        )
    }
}

impl fmt::Display for Barcode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Barcode({} bars):", self.bars.len())?;
        for bar in &self.bars {
            writeln!(f, "  {}", bar)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::Metric;

    #[test]
    fn test_single_point() {
        let dm = DistanceMatrix::compute(&[vec![0.0, 0.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        assert_eq!(pd.h0_count(), 1);
        assert!(pd.features[0].is_infinite());
    }

    #[test]
    fn test_two_points() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        assert_eq!(pd.h0_count(), 2);
        // One component dies at dist=1.0, one persists
        let h0: Vec<_> = pd.features_by_dim(0);
        let finite: Vec<_> = h0.iter().filter(|f| !f.is_infinite()).collect();
        assert_eq!(finite.len(), 1);
        assert!((finite[0].death - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_three_points_line() {
        let dm =
            DistanceMatrix::compute(&[vec![0.0], vec![1.0], vec![2.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        let h0 = pd.features_by_dim(0);
        assert_eq!(h0.len(), 3);
        // Two finite components die, one persists
        let finite: Vec<_> = h0.iter().filter(|f| !f.is_infinite()).collect();
        assert_eq!(finite.len(), 2);
    }

    #[test]
    fn test_triangle_h0() {
        let dm = DistanceMatrix::compute(
            &[vec![0.0, 0.0], vec![1.0, 0.0], vec![0.5, 0.866]],
            Metric::Euclidean,
        )
        .unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        assert_eq!(pd.h0_count(), 3); // 2 finite + 1 infinite
    }

    #[test]
    fn test_empty_diagram() {
        let pd = PersistenceDiagram::empty();
        assert_eq!(pd.features.len(), 0);
    }

    #[test]
    fn test_persistence_value() {
        let f = PersistenceFeature {
            dim: 0,
            birth: 1.0,
            death: 3.0,
        };
        assert!((f.persistence() - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_infinite_persistence() {
        let f = PersistenceFeature {
            dim: 0,
            birth: 0.0,
            death: f64::INFINITY,
        };
        assert!(f.is_infinite());
        assert_eq!(f.persistence(), f64::INFINITY);
    }

    #[test]
    fn test_barcode() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        let bc = pd.barcode();
        assert!(!bc.bars.is_empty());
        // Bars should be sorted by birth
        for i in 1..bc.bars.len() {
            assert!(bc.bars[i].birth >= bc.bars[i - 1].birth);
        }
    }

    #[test]
    fn test_most_persistent() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0], vec![10.0]], Metric::Euclidean)
            .unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        let mp = pd.most_persistent().unwrap();
        // Most persistent finite feature should be the merge of the close pair
        assert!(mp.persistence() > 0.0);
    }

    #[test]
    fn test_bottleneck_identical() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0]], Metric::Euclidean).unwrap();
        let pd1 = PersistenceDiagram::compute(&dm).unwrap();
        let pd2 = PersistenceDiagram::compute(&dm).unwrap();
        let dist = pd1.bottleneck_distance(&pd2).unwrap();
        assert!(
            dist < 1e-10,
            "identical diagrams should have zero bottleneck distance, got {}",
            dist
        );
    }

    #[test]
    fn test_display_diagram() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        let s = format!("{}", pd);
        assert!(s.contains("H0="));
    }

    #[test]
    fn test_display_feature() {
        let f = PersistenceFeature {
            dim: 0,
            birth: 1.0,
            death: 2.0,
        };
        let s = format!("{}", f);
        assert!(s.contains("H0"));
    }

    #[test]
    fn test_display_barcode() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        let bc = pd.barcode();
        let s = format!("{}", bc);
        assert!(s.contains("bars"));
    }

    #[test]
    fn test_serialize_deserialize() {
        let dm = DistanceMatrix::compute(&[vec![0.0], vec![1.0]], Metric::Euclidean).unwrap();
        let pd = PersistenceDiagram::compute(&dm).unwrap();
        let json = serde_json::to_string(&pd).unwrap();
        let pd2: PersistenceDiagram = serde_json::from_str(&json).unwrap();
        assert_eq!(pd, pd2);
    }
}
