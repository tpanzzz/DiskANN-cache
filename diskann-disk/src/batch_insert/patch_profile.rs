// Copyright (c) Microsoft Corporation. Licensed under the MIT license.

//! Offline diagnosis only. Reconstruct the proposals from the appended nodes:
//! the batch algorithm never patches a new node with another new node's edges.
use super::*;
use std::{
    cell::Cell,
    io::{Seek, SeekFrom},
};

struct Counted<'a>(&'a PqDistance, Cell<u64>);

impl DistanceFunction<&[u8], &[u8], f32> for Counted<'_> {
    fn evaluate_similarity(&self, a: &[u8], b: &[u8]) -> f32 {
        self.1.set(self.1.get() + 1);
        self.0.evaluate_similarity(a, b)
    }
}

#[derive(Default)]
struct Profile {
    touched: u64,
    pruned: u64,
    proposals: u64,
    scores: u64,
    pairs: u64,
    prepare: Duration,
    score: Duration,
    occlude: Duration,
    encode: Duration,
}

fn profile_block(
    layout: &Layout,
    block: &mut [u8],
    first: usize,
    reverse: &ReverseEdges,
    pruner: &PqPruner<'_>,
) -> Profile {
    let mut stats = Profile::default();
    let counted = Counted(&pruner.distance, Cell::new(0));
    for (i, record) in block.chunks_exact_mut(layout.node).enumerate() {
        let id = first + i;
        let start = Instant::now();
        let Some(proposals) = reverse.get(id) else {
            stats.prepare += start.elapsed();
            continue;
        };
        let mut ids = layout.neighbors(record).unwrap();
        ids.extend(proposals.iter().copied());
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|&n| n != id as u32);
        stats.prepare += start.elapsed();
        stats.touched += 1;
        stats.proposals += proposals.len() as u64;
        let selected;
        let neighbors: &[u32] = if ids.len() > layout.degree {
            stats.pruned += 1;
            stats.scores += ids.len() as u64;
            let start = Instant::now();
            let code = pruner.codes.get(id as u32).unwrap();
            let candidates = ids
                .into_iter()
                .map(|n| {
                    Neighbor::new(
                        n,
                        pruner
                            .distance
                            .evaluate_similarity(code, pruner.codes.get(n).unwrap()),
                    )
                })
                .collect();
            stats.score += start.elapsed();
            let start = Instant::now();
            selected = prune_candidates(
                &pruner.config,
                id as u32,
                candidates,
                pruner.codes,
                &counted,
            );
            stats.occlude += start.elapsed();
            &selected
        } else {
            &ids
        };
        let start = Instant::now();
        layout.set_neighbors(record, neighbors).unwrap();
        stats.encode += start.elapsed();
    }
    stats.pairs = counted.1.get();
    stats
}

// The caller must verify both snapshots and hold the benchmark device lock.
#[test]
#[ignore = "requires a verified SIFT100M batch pair"]
fn replay_patch_windows() {
    let base = std::env::var("PATCH_BASE").unwrap();
    let merged = std::env::var("PATCH_MERGED").unwrap();
    let mut src = File::open(get_disk_index_file(&base)).unwrap();
    let mut dst = File::open(get_disk_index_file(&merged)).unwrap();
    let layout = Layout::read::<f32>(&mut src).unwrap();
    let result = Layout::read::<f32>(&mut dst).unwrap();
    assert_eq!(
        (
            layout.count,
            result.count,
            layout.node,
            layout.block,
            layout.per_block
        ),
        (95_000_000, 100_000_000, 772, 4096, 5)
    );
    assert_eq!(
        (result.node, result.block, result.per_block),
        (772, 4096, 5)
    );
    let pivots = get_pq_pivot_file(&merged);
    let codes = get_compressed_pq_file(&merged);
    let pq = DiskIndexReader::new(pivots.clone(), codes.clone(), &FileStorageProvider)
        .unwrap()
        .get_pq_data();
    let threads = rayon::ThreadPoolBuilder::new()
        .num_threads(32)
        .build()
        .unwrap();
    let pool = RayonThreadPoolRef::new(&threads);
    let dummy = [0f32; 128];
    let (_, distance) = encode_for_pruning(
        &pq,
        &pivots,
        &codes,
        MatrixView::try_from(&dummy, 1, 128).unwrap(),
        pool,
    )
    .unwrap();
    let config = config::Builder::new_with(
        64,
        config::MaxDegree::Same,
        100,
        config::PruneKind::TriangleInequality,
        |b| {
            b.alpha(1.2);
            b.saturate_after_prune(true);
        },
    )
    .build()
    .unwrap();
    let pruner = PqPruner {
        config,
        distance,
        codes: Codes {
            base: &pq,
            appended: &[],
            base_count: result.count,
            chunks: 16,
        },
    };
    dst.seek(SeekFrom::Start(src.metadata().unwrap().len()))
        .unwrap();
    let mut block = vec![0; layout.block];
    let mut outgoing = Vec::with_capacity(5_000_000);
    for _ in 0..1_000_000 {
        dst.read_exact(&mut block).unwrap();
        for record in block.chunks_exact(layout.node) {
            let mut list = AdjacencyList::new();
            list.overwrite_trusted(&result.neighbors(record).unwrap());
            outgoing.push(list);
        }
    }
    let reverse = ReverseEdges::build(layout.count, &outgoing).unwrap();
    drop(outgoing);
    const WINDOW: usize = 4096;
    let windows = layout.count as usize / layout.per_block / WINDOW;
    let mut bytes = vec![0; WINDOW * layout.block];
    let mut expected = bytes.clone();
    let mut total = Profile::default();
    let mut wall = Duration::ZERO;
    let mut read = Duration::ZERO;
    for sample in 0..64 {
        let first = ((2 * sample + 1) * windows / 128) * WINDOW;
        let offset = ((first + 1) * layout.block) as u64;
        src.seek(SeekFrom::Start(offset)).unwrap();
        let start = Instant::now();
        src.read_exact(&mut bytes).unwrap();
        read += start.elapsed();
        let start = Instant::now();
        let stats = bytes
            .par_chunks_mut(layout.block)
            .enumerate()
            .map(|(i, b)| {
                profile_block(
                    &layout,
                    b,
                    (first + i) * layout.per_block,
                    &reverse,
                    &pruner,
                )
            })
            .collect_in_pool::<Vec<_>>(pool);
        wall += start.elapsed();
        dst.seek(SeekFrom::Start(offset)).unwrap();
        dst.read_exact(&mut expected).unwrap();
        assert!(bytes == expected, "mismatch at block {first}");
        for s in stats {
            total.touched += s.touched;
            total.pruned += s.pruned;
            total.scores += s.scores;
            total.proposals += s.proposals;
            total.pairs += s.pairs;
            total.prepare += s.prepare;
            total.score += s.score;
            total.occlude += s.occlude;
            total.encode += s.encode;
        }
    }
    println!(
        "matched_blocks={} touched={} proposals={} pruned={} scores={} pairs={}",
        WINDOW * 64,
        total.touched,
        total.proposals,
        total.pruned,
        total.scores,
        total.pairs
    );
    println!(
        "worker_seconds prepare={} score={} occlude={} encode={} wall_merge={} read={}",
        total.prepare.as_secs_f64(),
        total.score.as_secs_f64(),
        total.occlude.as_secs_f64(),
        total.encode.as_secs_f64(),
        wall.as_secs_f64(),
        read.as_secs_f64()
    );
}
