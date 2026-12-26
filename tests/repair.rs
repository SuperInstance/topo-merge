use topo_merge::confidence::ConfidenceLevel;
use topo_merge::persistence::{PersistenceDiagram, PersistenceFeature};
use topo_merge::{BeliefState, MergeParams, Metric, TopologicalMerger, WeightedPoint};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) % n
    }
}

fn diagram(points: &[Vec<f64>]) -> PersistenceDiagram {
    let b = BeliefState::from_coords(points).unwrap();
    TopologicalMerger::new().merge(&[b]).unwrap().merged_diagram
}

#[test]
fn square_loop_dies_at_the_diagonal() {
    let d = diagram(&[vec![0., 0.], vec![1., 0.], vec![1., 1.], vec![0., 1.]]);
    let h1 = d.features_by_dim(1);
    assert_eq!(h1.len(), 1, "{d}");
    assert_eq!(h1[0].birth, 1.0);
    assert!((h1[0].death - 2f64.sqrt()).abs() < 1e-12);
}

/// Rank over Z/2 of a matrix given as bit rows.
fn rank(mut rows: Vec<u128>) -> usize {
    let mut r = 0;
    while let Some(row) = rows.pop() {
        if row != 0 {
            r += 1;
            let low = row & row.wrapping_neg();
            for other in rows.iter_mut().filter(|o| **o & low != 0) {
                *other ^= row;
            }
        }
    }
    r
}

/// Betti_1 of the Rips complex at scale `eps`, by plain linear algebra.
fn betti1(p: &[Vec<f64>], eps: f64) -> usize {
    let close = |i: usize, j: usize| {
        let s: f64 = p[i].iter().zip(&p[j]).map(|(a, b)| (a - b) * (a - b)).sum();
        s.sqrt() <= eps
    };
    let n = p.len();
    let mut edges = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            if close(i, j) {
                edges.push((i, j));
            }
        }
    }
    let id = |a, b| 1u128 << edges.iter().position(|&e| e == (a, b)).unwrap();
    let mut tri = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                if close(i, j) && close(i, k) && close(j, k) {
                    tri.push(id(i, j) | id(i, k) | id(j, k));
                }
            }
        }
    }
    let d1 = edges
        .iter()
        .map(|&(i, j)| (1u128 << i) | (1 << j))
        .collect();
    edges.len() - rank(d1) - rank(tri)
}

#[test]
fn h1_bars_match_betti_numbers_at_every_scale() {
    let mut rng = Lcg(7);
    let mut loops = 0;
    for _ in 0..300 {
        let n = 4 + rng.next(8) as usize;
        let p: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![rng.next(12) as f64, rng.next(12) as f64])
            .collect();
        let d = diagram(&p);
        for a in &p {
            for b in &p {
                let eps = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
                let alive = d
                    .features_by_dim(1)
                    .iter()
                    .filter(|f| f.birth <= eps && eps < f.death)
                    .count();
                assert_eq!(alive, betti1(&p, eps), "points {p:?} eps {eps}");
                loops += alive;
            }
        }
    }
    assert!(loops > 100);
}

/// Every way of pairing bars with each other or with the diagonal.
fn brute(a: &[(f64, f64)], b: &[(f64, f64)], used: &mut Vec<bool>) -> f64 {
    let half = |f: (f64, f64)| (f.1 - f.0) / 2.0;
    let Some((&x, rest)) = a.split_first() else {
        let left = b.iter().zip(used.iter()).filter(|(_, u)| !**u);
        return left.map(|(&f, _)| half(f)).fold(0.0, f64::max);
    };
    let mut best = half(x).max(brute(rest, b, used));
    for j in 0..b.len() {
        if !used[j] {
            used[j] = true;
            let c = (x.0 - b[j].0).abs().max((x.1 - b[j].1).abs());
            best = best.min(c.max(brute(rest, b, used)));
            used[j] = false;
        }
    }
    best
}

#[test]
fn bottleneck_matches_brute_force() {
    let mut rng = Lcg(11);
    for _ in 0..300 {
        let mut draw = || -> Vec<(f64, f64)> {
            let n = rng.next(5);
            (0..n)
                .map(|_| {
                    let b = rng.next(8) as f64;
                    (b, b + 1.0 + rng.next(8) as f64)
                })
                .collect()
        };
        let (a, b) = (draw(), draw());
        let make = |v: &[(f64, f64)]| PersistenceDiagram {
            features: v
                .iter()
                .map(|&(birth, death)| PersistenceFeature {
                    dim: 1,
                    birth,
                    death,
                })
                .collect(),
        };
        let got = make(&a).bottleneck_distance(&make(&b)).unwrap();
        let want = brute(&a, &b, &mut vec![false; b.len()]);
        assert!((got - want).abs() < 1e-12, "{a:?} {b:?}: {got} != {want}");
    }
}

#[test]
fn consensus_threshold_is_read() {
    let agent = || BeliefState::from_coords(&[vec![0.0], vec![1.0]]).unwrap();
    let merger = TopologicalMerger::with_params(MergeParams {
        metric: Metric::Euclidean,
        consensus_threshold: 3,
    });
    let result = merger.merge(&[agent(), agent()]).unwrap();
    assert!(result
        .confidence
        .at_level(ConfidenceLevel::Confirmed)
        .is_empty());
}

#[test]
fn impossible_input_is_an_error() {
    assert!(BeliefState::from_coords(&[vec![f64::NAN]]).is_err());
    assert!(BeliefState::new(vec![WeightedPoint::new(vec![0.0], -1.0)]).is_err());
    assert!(BeliefState::new(vec![WeightedPoint::new(vec![0.0], f64::NAN)]).is_err());
    let far = BeliefState::from_coords(&[vec![1e308], vec![-1e308]]).unwrap();
    assert!(TopologicalMerger::new().merge(&[far]).is_err());
}

#[test]
fn too_many_points_is_an_error() {
    let p: Vec<Vec<f64>> = (0..300).map(|i| vec![i as f64]).collect();
    let b = BeliefState::from_coords(&p).unwrap();
    assert!(TopologicalMerger::new().merge(&[b]).is_err());
}
