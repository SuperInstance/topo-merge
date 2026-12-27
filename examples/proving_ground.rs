use topo_merge::{BeliefState, TopologicalMerger};
fn main() {
    let a = BeliefState::from_coords(&[vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]])
        .unwrap()
        .with_agent_id("sensor-1");
    let b = BeliefState::from_coords(&[vec![0.1, 0.1], vec![1.1, 0.1], vec![0.1, 1.1]])
        .unwrap()
        .with_agent_id("sensor-2");
    let result = TopologicalMerger::new().merge(&[a, b]).unwrap();
    let checksum = (result.merged_belief.len() as i64) * 1000 + result.agent_count as i64;
    println!(
        "PROVING topo-merge merged_points={} agents={} checksum={}",
        result.merged_belief.len(),
        result.agent_count,
        checksum
    );
}
