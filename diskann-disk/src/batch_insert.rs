/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Offline batch insertion into an unfiltered, full-vector L2 disk graph.

#[cfg(feature = "hyperclock")]
mod hyperclock;
#[cfg(test)]
mod patch_profile;

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::{Duration, Instant},
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use diskann::{
    error::IntoANNResult,
    graph::search::record::SearchRecord,
    graph::{config, prune_candidates, workingset::View, AdjacencyList},
    neighbor::Neighbor,
    utils::VectorRepr,
    ANNError, ANNResult,
};
use diskann_providers::storage::{
    get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file, FileStorageProvider, PQStorage,
};
use diskann_providers::utils::{ParallelIteratorInPool, RayonThreadPoolRef};
use diskann_quantization::CompressInto;
use diskann_utils::views::MatrixView;
use diskann_vector::{
    distance::{Metric, SquaredL2},
    DistanceFunction, PureDistanceFunction,
};
use rayon::prelude::*;

use crate::{
    data_model::{AdHoc, CachePolicyKind, CachingStrategy, GraphHeader, ShardedDynamicNodeCache},
    search::{
        pq::PQData,
        provider::cached_disk_vertex_provider::SharedNodeCache,
        provider::{
            disk_provider::DiskIndexSearcher,
            disk_vertex_provider_factory::DiskVertexProviderFactory,
        },
        traits::VertexProviderFactory,
    },
    storage::disk_index_reader::DiskIndexReader,
    utils::AlignedFileReaderFactory,
};

/// Search record cache configuration. Capacity counts records shared across workers.
#[derive(Clone, Copy, Debug)]
pub enum BatchCache {
    None,
    ShardedLru { capacity: usize, shards: usize },
    HyperClock { capacity: usize },
}

/// Fixed parameters for one offline batch.
pub struct BatchInsertConfig {
    pub threads: usize,
    pub search_list: u32,
    pub beam_width: usize,
    /// Occlusion ratio in Euclidean distance units.
    pub alpha: f32,
    pub cache: BatchCache,
}

/// Search read counts and elapsed time for the two batch phases.
#[derive(Debug)]
pub struct BatchInsertStats {
    pub pq_encode_time: Duration,
    /// Wall time of the worker loop including inline outgoing-edge pruning.
    pub search_time: Duration,
    /// Remaining insertion phase after the workers join (reverse-edge construction).
    pub insert_prune_time: Duration,
    /// Sum of high-water capacities of worker expansion buffers, in u32 IDs.
    pub candidate_capacity: usize,
    /// Window merge time overlaps sequential reads and writes.
    pub patch_prune_time: Duration,
    pub patch_read_time: Duration,
    pub graph_sync_time: Duration,
    pub publish_time: Duration,
    pub write_time: Duration,
    pub patch_time: Duration,
    pub record_requests: u64,
    pub read_requests: u64,
    pub patched_blocks: u64,
}

struct Layout {
    header: GraphHeader,
    block: usize,
    node: usize,
    per_block: usize,
    vector_bytes: usize,
    degree: usize,
    count: u32,
}

impl Layout {
    fn read<T>(input: &mut File) -> ANNResult<Self> {
        let mut bytes = vec![0; 8 + GraphHeader::get_size()];
        input.read_exact(&mut bytes)?;
        let header = GraphHeader::try_from(&bytes[8..])?;
        let meta = header.metadata();
        let block = usize::try_from(header.block_size())?;
        let node = usize::try_from(meta.node_len)?;
        let per_block = usize::try_from(meta.num_nodes_per_block)?;

        let count = u32::try_from(meta.num_pts)?;
        let vector_bytes = meta
            .dims
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("dimension overflow"))?;
        let degree = header.max_degree::<T>()?;
        if header.layout_version() != &GraphHeader::CURRENT_LAYOUT_VERSION
            || block < 512
            || !block.is_power_of_two()
            || node > block
            || per_block == 0
            || per_block != block / node
            || meta.associated_data_length != 0
            || meta.dims == 0
            || degree == 0
            || node != vector_bytes + (degree + 1) * 4
            || meta.medoid >= meta.num_pts
            || input.metadata()?.len() != Self::file_size(block, per_block, count)
        {
            return Err(invalid(
                "batch insertion requires a native packed graph with no associated data",
            ));
        }
        Ok(Self {
            header,
            block,
            node,
            per_block,
            vector_bytes,
            degree,
            count,
        })
    }

    fn file_size(block: usize, per_block: usize, count: u32) -> u64 {
        (1 + (count as u64).div_ceil(per_block as u64)) * block as u64
    }

    fn neighbors(&self, record: &[u8]) -> ANNResult<Vec<u32>> {
        let mut bytes = &record[self.vector_bytes..];
        let degree = bytes.read_u32::<LittleEndian>()? as usize;
        if degree > self.degree {
            return Err(invalid("invalid degree in input graph"));
        }
        let mut ids = vec![0; degree];
        bytes.read_u32_into::<LittleEndian>(&mut ids)?;
        if ids.iter().any(|&id| id >= self.count) {
            return Err(invalid("invalid neighbor ID in input graph"));
        }
        Ok(ids)
    }

    fn set_neighbors(&self, record: &mut [u8], ids: &[u32]) -> ANNResult<()> {
        let mut bytes = &mut record[self.vector_bytes..];
        bytes.fill(0);
        bytes.write_u32::<LittleEndian>(ids.len() as u32)?;
        for id in ids {
            bytes.write_u32::<LittleEndian>(*id)?;
        }
        Ok(())
    }
}

fn invalid(message: &'static str) -> ANNError {
    ANNError::log_index_error(message)
}

#[derive(Clone, Copy)]
struct Codes<'a> {
    base: &'a PQData,
    appended: &'a [u8],
    base_count: u32,
    chunks: usize,
}

impl View<u32> for Codes<'_> {
    type ElementRef<'a> = &'a [u8];
    type Element<'a>
        = &'a [u8]
    where
        Self: 'a;

    fn get(&self, id: u32) -> Option<Self::Element<'_>> {
        if id < self.base_count {
            self.base.pq_compressed_data().get_row(id as usize)
        } else {
            let offset = (id - self.base_count) as usize * self.chunks;
            self.appended.get(offset..offset + self.chunks)
        }
    }
}

struct PqDistance {
    centers: usize,
    // One symmetric squared-distance lookup table per PQ chunk.
    tables: Vec<f32>,
}

impl DistanceFunction<&[u8], &[u8], f32> for PqDistance {
    #[inline]
    fn evaluate_similarity(&self, left: &[u8], right: &[u8]) -> f32 {
        // Give the compiler fixed trip counts and statically bounded indices.
        // Preserve the generic path's sequential f32 sum and Euclidean units.
        if self.centers == 256 {
            if let (Ok(a), Ok(b), Ok(table)) = (
                <&[u8; 16]>::try_from(left),
                <&[u8; 16]>::try_from(right),
                <&[f32; 16 * 65536]>::try_from(self.tables.as_slice()),
            ) {
                let mut sum = 0.0f32;
                for i in 0..16 {
                    let pair = u16::from_be_bytes([a[i], b[i]]);
                    sum += table[i * 65536 + usize::from(pair)];
                }
                return sum.sqrt();
            }
        }
        self.generic_distance(left, right)
    }
}

impl PqDistance {
    fn generic_distance(&self, left: &[u8], right: &[u8]) -> f32 {
        let stride = self.centers * self.centers;
        left.iter()
            .zip(right)
            .zip(self.tables.chunks_exact(stride))
            .map(|((&l, &r), table)| table[l as usize * self.centers + r as usize])
            .sum::<f32>()
            .sqrt()
    }
}

struct PqPruner<'a> {
    config: config::Config,
    codes: Codes<'a>,
    distance: PqDistance,
}

impl PqPruner<'_> {
    fn prune(&self, center: u32, candidates: impl Iterator<Item = u32>) -> AdjacencyList<u32> {
        let code = self
            .codes
            .get(center)
            .expect("center is in the merged PQ data");
        let candidates = candidates
            .map(|id| {
                let other = self
                    .codes
                    .get(id)
                    .expect("candidate is in the merged PQ data");
                Neighbor::new(id, self.distance.evaluate_similarity(code, other))
            })
            .collect();
        prune_candidates(&self.config, center, candidates, self.codes, &self.distance)
    }
}

fn encode_for_pruning<T: VectorRepr>(
    pq: &PQData,
    pivots: &str,
    codes: &str,
    vectors: MatrixView<'_, T>,
    pool: RayonThreadPoolRef<'_>,
) -> ANNResult<(Vec<u8>, PqDistance)> {
    let chunks = pq.get_num_chunks();
    let centers = pq.get_num_centers();
    let dim = pq.get_dim();
    if dim != vectors.ncols() || centers > 256 || chunks == 0 {
        return Err(invalid("unsupported PQ schema for batch insertion"));
    }
    if pq
        .pq_compressed_data()
        .as_slice()
        .iter()
        .any(|&id| id as usize >= centers)
    {
        return Err(invalid("old PQ code exceeds the number of centers"));
    }
    let storage = PQStorage::new(pivots, codes, None);
    let (raw_pivots, _, offsets) =
        storage.load_existing_pivot_data(&chunks, &centers, &dim, &FileStorageProvider)?;
    let mut appended = vec![0u8; vectors.nrows() * chunks];
    appended
        .par_chunks_mut(chunks)
        .enumerate()
        .try_for_each_in_pool(pool, |(row, code)| {
            let vector = T::as_f32(vectors.row(row)).into_ann_result()?;
            if vector.len() != dim || vector.iter().any(|x| !x.is_finite()) {
                return Err(invalid(
                    "insertion vectors must be finite and have one element per dimension",
                ));
            }
            pq.pq_table()
                .compress_into(&*vector, code)
                .map_err(ANNError::log_index_error)
        })?;
    let mut tables = vec![0.0; chunks * centers * centers];
    tables
        .par_chunks_mut(centers * centers)
        .zip(offsets.par_windows(2))
        .for_each_in_pool(pool, |(table, bounds)| {
            for i in 0..centers {
                for j in 0..i {
                    let left = &raw_pivots[i * dim + bounds[0]..i * dim + bounds[1]];
                    let right = &raw_pivots[j * dim + bounds[0]..j * dim + bounds[1]];
                    let distance = SquaredL2::evaluate(left, right);
                    table[i * centers + j] = distance;
                    table[j * centers + i] = distance;
                }
            }
        });
    Ok((appended, PqDistance { centers, tables }))
}

/// Contents of each dynamic cache entry. Capacity always counts nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePayload {
    Record,
    Adjacency,
}

struct ExpandedIds(Vec<u32>);
impl SearchRecord<u32> for ExpandedIds {
    fn record(&mut self, neighbor: Neighbor<u32>, _: u32, _: u32) {
        self.0.push(neighbor.id);
    }
}

struct Insertion {
    outgoing: Vec<AdjacencyList<u32>>,
    read_requests: u64,
    record_requests: u64,
    candidate_capacity: usize,
}

/// Dispatch in permutation order but publish only pruned edges in original ID order.
/// The base graph is immutable until all workers have joined.
fn search_and_prune(
    order: &[usize],
    workers: usize,
    search_list: usize,
    pool: RayonThreadPoolRef<'_>,
    search: impl Fn(usize, ExpandedIds) -> ANNResult<(ExpandedIds, u64, u64)> + Sync,
    prune: impl Fn(usize, &[u32]) -> AdjacencyList<u32> + Sync,
) -> ANNResult<Insertion> {
    let next = AtomicUsize::new(0);
    let slots: Vec<_> = (0..order.len()).map(|_| OnceLock::new()).collect();
    let counts = (0..workers.min(order.len()))
        .into_par_iter()
        .map(|_| {
            let mut scratch = ExpandedIds(Vec::with_capacity(search_list));
            let mut reads = 0;
            let mut requests = 0;
            while let Some(&row) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                let (mut expanded, io, loaded) = search(row, scratch)?;
                let edges = prune(row, &expanded.0);
                slots[row]
                    .set(edges)
                    .map_err(|_| invalid("duplicate dispatch row"))?;
                reads += io;
                requests += loaded;
                expanded.0.clear();
                scratch = expanded;
            }
            Ok((reads, requests, scratch.0.capacity()))
        })
        .collect_in_pool::<ANNResult<Vec<_>>>(pool)?;
    let outgoing = slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .expect("validated dispatch covers all rows")
        })
        .collect();
    Ok(Insertion {
        outgoing,
        read_requests: counts.iter().map(|c| c.0).sum(),
        record_requests: counts.iter().map(|c| c.1).sum(),
        candidate_capacity: counts.iter().map(|c| c.2).sum(),
    })
}

// Confine providers without vectors to expansion-only searches in this batch.
struct BatchFactory<T: VectorRepr> {
    inner: DiskVertexProviderFactory<AdHoc<T>, AlignedFileReaderFactory>,
    omit_vectors: bool,
}
impl<T: VectorRepr> VertexProviderFactory<AdHoc<T>> for BatchFactory<T> {
    type VertexProviderType =
        <DiskVertexProviderFactory<AdHoc<T>, AlignedFileReaderFactory> as VertexProviderFactory<
            AdHoc<T>,
        >>::VertexProviderType;
    fn get_header(&self) -> ANNResult<GraphHeader> {
        self.inner.get_header()
    }
    fn create_vertex_provider(
        &self,
        size: usize,
        header: &GraphHeader,
    ) -> ANNResult<Self::VertexProviderType> {
        let mut provider = self.inner.create_vertex_provider(size, header)?;
        if self.omit_vectors {
            provider.omit_vectors();
        }
        Ok(provider)
    }
}

/// Backwards-compatible entry point for full-record f32 insertion.
pub fn batch_insert_f32_l2(
    base_prefix: &str,
    output: &Path,
    vectors: MatrixView<'_, f32>,
    order: &[usize],
    config: &BatchInsertConfig,
) -> ANNResult<BatchInsertStats> {
    batch_insert_l2(
        base_prefix,
        output,
        vectors,
        order,
        config,
        CachePayload::Record,
        None,
    )
}

/// Insert all rows, dispatching searches in the supplied permutation of row IDs.
/// The source index must remain immutable. New IDs follow matrix row order.
/// On success the new index prefix is `output/index`.
/// T must match the native scalar used to build the base graph. Its header
/// stores neither signedness nor element width. Pass the known maximum degree
/// to check the inferred record layout before searching.
pub fn batch_insert_l2<T: VectorRepr>(
    base_prefix: &str,
    output: &Path,
    vectors: MatrixView<'_, T>,
    order: &[usize],
    config: &BatchInsertConfig,
    payload: CachePayload,
    expected_degree: Option<usize>,
) -> ANNResult<BatchInsertStats> {
    let graph_path = get_disk_index_file(base_prefix);
    let layout = Layout::read::<T>(&mut File::open(&graph_path)?)?;
    if expected_degree.is_some_and(|degree| degree != layout.degree) {
        return Err(invalid(
            "graph degree does not match the selected vector type and expected degree",
        ));
    }
    let count = layout
        .count
        .checked_add(u32::try_from(vectors.nrows())?)
        .ok_or_else(|| invalid("total node count exceeds u32"))?;
    if vectors.nrows() == 0
        || vectors.ncols() != layout.header.metadata().dims
        || order.len() != vectors.nrows()
        || config.threads == 0
        || config.beam_width == 0
        || config.search_list == 0
        || !config.alpha.is_finite()
        || config.alpha < 1.0
    {
        return Err(invalid("invalid batch dimensions or search parameters"));
    }
    let mut seen = vec![false; vectors.nrows()];
    for &row in order {
        if row >= seen.len() || std::mem::replace(&mut seen[row], true) {
            return Err(invalid(
                "dispatch order must be a permutation of batch rows",
            ));
        }
    }

    let mut inner = DiskVertexProviderFactory::<AdHoc<T>, _>::new(
        AlignedFileReaderFactory::new(graph_path.clone()),
        CachingStrategy::None,
    )?;
    let adjacency = payload == CachePayload::Adjacency;
    inner.cache = match config.cache {
        BatchCache::None
        | BatchCache::ShardedLru { capacity: 0, .. }
        | BatchCache::HyperClock { capacity: 0 } => None,
        BatchCache::ShardedLru { capacity, shards } => Some(
            SharedNodeCache::sharded_dynamic_cache(ShardedDynamicNodeCache::new(
                if adjacency { 0 } else { vectors.ncols() },
                capacity.min(layout.count as usize),
                CachePolicyKind::Lru,
                shards,
            )?),
        ),
        #[cfg(feature = "hyperclock")]
        BatchCache::HyperClock { capacity } => Some(SharedNodeCache::Custom(std::sync::Arc::new(
            hyperclock::HyperClock::<T>::new(capacity.min(layout.count as usize))?,
        ))),
        #[cfg(not(feature = "hyperclock"))]
        BatchCache::HyperClock { .. } => {
            return Err(invalid(
                "rebuild with the hyperclock feature to use HyperClockCache",
            ))
        }
    };
    let factory = BatchFactory {
        omit_vectors: adjacency || inner.cache.is_none(),
        inner,
    };
    let storage = FileStorageProvider;
    let pivot_path = get_pq_pivot_file(base_prefix);
    let code_path = get_compressed_pq_file(base_prefix);
    let reader = DiskIndexReader::new(pivot_path.clone(), code_path.clone(), &storage)?;
    if reader.get_num_points() != layout.count as usize {
        return Err(invalid("graph and navigation PQ point counts differ"));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(config.threads)
        .build()
        .map_err(ANNError::log_index_error)?;
    let pool = RayonThreadPoolRef::new(&pool);
    let pq_config = config::Builder::new_with(
        layout.degree,
        config::MaxDegree::Same,
        config.search_list as usize,
        config::PruneKind::TriangleInequality,
        |builder| {
            builder.alpha(config.alpha);
            builder.saturate_after_prune(true);
        },
    )
    .build()
    .map_err(ANNError::log_index_error)?;
    let pq = reader.get_pq_data();
    let start = Instant::now();
    let (appended, distance) = encode_for_pruning(&pq, &pivot_path, &code_path, vectors, pool)?;
    let pq_encode_time = start.elapsed();
    let pruner = PqPruner {
        config: pq_config,
        distance,
        codes: Codes {
            base: &pq,
            appended: &appended,
            base_count: layout.count,
            chunks: pq.get_num_chunks(),
        },
    };
    let searcher = DiskIndexSearcher::new(
        config.threads,
        usize::MAX,
        &reader,
        factory,
        Metric::L2,
        None,
    )?;

    fs::create_dir(output)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let staging = tempfile::tempdir_in(parent)?;
    let start = Instant::now();
    let Insertion {
        outgoing,
        read_requests,
        record_requests,
        candidate_capacity,
    } = search_and_prune(
        order,
        config.threads,
        config.search_list as usize,
        pool,
        |row, scratch| {
            searcher.record_expansions(
                vectors.row(row),
                config.search_list as usize,
                config.beam_width,
                scratch,
            )
        },
        |row, ids| pruner.prune(layout.count + row as u32, ids.iter().copied()),
    )?;
    let search_time = start.elapsed();
    drop(searcher);

    let start = Instant::now();
    let reverse = ReverseEdges::build(layout.count, &outgoing)?;
    let insert_prune_time = start.elapsed();

    let start = Instant::now();
    let prefix = staging.path().join("index");
    let prefix = prefix
        .to_str()
        .ok_or_else(|| invalid("output path must be UTF-8"))?;
    let patch = patch(
        &layout,
        File::open(graph_path)?,
        &get_disk_index_file(prefix),
        count,
        vectors,
        &reverse,
        &outgoing,
        &pruner,
        pool,
    )?;
    let publish = Instant::now();
    write_pq(
        &pivot_path,
        &code_path,
        prefix,
        pq.get_num_chunks(),
        layout.count,
        count,
        &appended,
    )?;
    File::open(staging.path())?.sync_all()?;
    fs::rename(staging.path(), output)?;
    File::open(parent)?.sync_all()?;
    let publish_time = publish.elapsed();
    Ok(BatchInsertStats {
        pq_encode_time,
        search_time,
        insert_prune_time,
        candidate_capacity,
        patch_prune_time: patch.merge_time,
        patch_read_time: patch.read_time,
        graph_sync_time: patch.sync_time,
        publish_time,
        write_time: patch.write_time + publish_time,
        patch_time: start.elapsed(),
        record_requests,
        read_requests,
        patched_blocks: patch.blocks,
    })
}

// Use contiguous proposal lists when the batch can amortize a per-node offset.
// Tiny batches on large graphs keep the sparse representation.
enum ReverseEdges {
    Sparse(BTreeMap<u32, Vec<u32>>),
    Dense {
        offsets: Vec<usize>,
        sources: Vec<u32>,
    },
}

impl ReverseEdges {
    fn build(base: u32, outgoing: &[AdjacencyList<u32>]) -> ANNResult<Self> {
        let mut edges = 0usize;
        for neighbors in outgoing {
            if neighbors.is_empty() {
                return Err(invalid(
                    "insertion search did not yield a nonempty outgoing adjacency",
                ));
            }
            edges = edges
                .checked_add(neighbors.len())
                .ok_or_else(|| invalid("too many reverse edges"))?;
        }
        if edges < base as usize / 4 {
            let mut lists = BTreeMap::<u32, Vec<u32>>::new();
            for (row, neighbors) in outgoing.iter().enumerate() {
                for &target in neighbors.iter() {
                    lists.entry(target).or_default().push(base + row as u32);
                }
            }
            return Ok(Self::Sparse(lists));
        }

        let mut offsets = vec![0usize; base as usize + 1];
        for neighbors in outgoing {
            for &target in neighbors.iter() {
                offsets[1..]
                    .get_mut(target as usize)
                    .map(|n| *n += 1)
                    .ok_or_else(|| invalid("invalid reverse edge target"))?;
            }
        }
        // Each cursor starts at its list's beginning and finishes at its
        // exclusive end. This leaves the final CSR offsets in place.
        let mut start = 0;
        for cursor in &mut offsets[1..] {
            let count = *cursor;
            *cursor = start;
            start += count;
        }
        let mut sources = vec![0; edges];
        for (row, neighbors) in outgoing.iter().enumerate() {
            for &target in neighbors.iter() {
                let cursor = &mut offsets[target as usize + 1];
                sources[*cursor] = base + row as u32;
                *cursor += 1;
            }
        }
        Ok(Self::Dense { offsets, sources })
    }

    fn get(&self, id: usize) -> Option<&[u32]> {
        match self {
            Self::Sparse(lists) => lists.get(&(id as u32)).map(Vec::as_slice),
            Self::Dense { offsets, sources } => {
                let list = &sources[offsets[id]..offsets[id + 1]];
                (!list.is_empty()).then_some(list)
            }
        }
    }
}

#[derive(Default)]
struct PatchStats {
    read_time: Duration,
    sync_time: Duration,
    blocks: u64,
    merge_time: Duration,
    write_time: Duration,
}

#[allow(clippy::too_many_arguments)]
fn patch<T: VectorRepr>(
    layout: &Layout,
    sequential: File,
    destination: &str,
    count: u32,
    vectors: MatrixView<'_, T>,
    reverse: &ReverseEdges,
    outgoing: &[AdjacencyList<u32>],
    pruner: &PqPruner<'_>,
    pool: RayonThreadPoolRef<'_>,
) -> ANNResult<PatchStats> {
    let mut out = BufWriter::new(File::create_new(destination)?);
    let mut block = vec![0; layout.block];
    let mut input = BufReader::new(sequential);
    input.read_exact(&mut block)?;
    let mut meta = layout.header.metadata().clone();
    meta.num_pts = u64::from(count);
    meta.disk_index_file_size = Layout::file_size(layout.block, layout.per_block, count);
    let header = GraphHeader::new(
        meta,
        layout.block as u64,
        GraphHeader::CURRENT_LAYOUT_VERSION,
    )
    .to_bytes()?;
    block[8..8 + header.len()].copy_from_slice(&header);
    let write = Instant::now();
    out.write_all(&block)?;
    let header_time = write.elapsed();
    const BLOCKS_PER_WINDOW: usize = 4096;
    let old_blocks = (layout.count as usize).div_ceil(layout.per_block);
    let total_blocks = (count as usize).div_ceil(layout.per_block);
    let byte_count = |blocks: usize| {
        blocks
            .checked_mul(layout.block)
            .ok_or_else(|| invalid("patch byte count overflow"))
    };
    let mut stats = pipeline_windows(
        &mut input,
        &mut out,
        byte_count(old_blocks)?,
        byte_count(total_blocks)?,
        byte_count(BLOCKS_PER_WINDOW)?,
        pool,
        |offset, bytes| {
            let first_block = offset / layout.block;
            let changed = bytes
                .par_chunks_mut(layout.block)
                .enumerate()
                .map(|(index, block)| {
                    let block_index = first_block + index;
                    let first = block_index * layout.per_block;
                    let mut changed = false;
                    for id in first..(count as usize).min(first + layout.per_block) {
                        let offset = (id - first) * layout.node;
                        let record = &mut block[offset..offset + layout.node];
                        if id >= layout.count as usize {
                            let row = id - layout.count as usize;
                            record[..layout.vector_bytes]
                                .copy_from_slice(bytemuck::cast_slice(vectors.row(row)));
                            layout.set_neighbors(record, &outgoing[row])?;
                            changed = true;
                        } else if let Some(proposals) = reverse.get(id) {
                            let mut ids = layout.neighbors(record)?;
                            ids.extend(proposals.iter().copied());
                            ids.sort_unstable();
                            ids.dedup();
                            ids.retain(|&neighbor| neighbor != id as u32);
                            let pruned;
                            let neighbors: &[u32] = if ids.len() > layout.degree {
                                pruned = pruner.prune(id as u32, ids.into_iter());
                                &pruned
                            } else {
                                &ids
                            };
                            layout.set_neighbors(record, neighbors)?;
                            changed = true;
                        }
                    }
                    Ok(changed)
                })
                .collect_in_pool::<ANNResult<Vec<_>>>(pool)?;
            Ok(changed.into_iter().filter(|changed| *changed).count() as u64)
        },
    )?;
    let sync = Instant::now();
    out.flush()?;
    out.get_ref().sync_all()?;
    stats.sync_time = sync.elapsed();
    stats.write_time += header_time + stats.sync_time;
    Ok(stats)
}

// While one buffer is being patched, drain the previous window from the
// other buffer and refill it for the next iteration. No extra worker pool,
// out-of-order writes, or outstanding writes when returning an error.
fn pipeline_windows(
    input: &mut (impl Read + Send),
    output: &mut (impl Write + Send),
    old_bytes: usize,
    total_bytes: usize,
    window_bytes: usize,
    pool: RayonThreadPoolRef<'_>,
    merge: impl Fn(usize, &mut [u8]) -> ANNResult<u64> + Sync,
) -> ANNResult<PatchStats> {
    let size = total_bytes.min(window_bytes);
    let mut current = vec![0; size];
    let mut spare = vec![0; size];
    let mut stats = PatchStats::default();
    let mut previous = 0;
    let start = Instant::now();
    input.read_exact(&mut current[..old_bytes.min(size)])?;
    stats.read_time = start.elapsed();
    for offset in (0..total_bytes).step_by(size) {
        let len = size.min(total_bytes - offset);
        let next = offset + len;
        let next_len = size.min(total_bytes - next);
        let read_len = next_len.min(old_bytes.saturating_sub(next));
        let (changed, io) = pool.install(|| {
            rayon::join(
                || {
                    let start = Instant::now();
                    let result = merge(offset, &mut current[..len]);
                    stats.merge_time += start.elapsed();
                    result
                },
                || -> io::Result<()> {
                    let start = Instant::now();
                    output.write_all(&spare[..previous])?;
                    stats.write_time += start.elapsed();
                    let start = Instant::now();
                    input.read_exact(&mut spare[..read_len])?;
                    spare[read_len..next_len].fill(0);
                    stats.read_time += start.elapsed();
                    Ok(())
                },
            )
        });
        io?;
        stats.blocks += changed?;
        std::mem::swap(&mut current, &mut spare);
        previous = len;
    }
    let write = Instant::now();
    output.write_all(&spare[..previous])?;
    stats.write_time += write.elapsed();
    Ok(stats)
}

fn write_pq(
    pivots: &str,
    codes: &str,
    prefix: &str,
    chunks: usize,
    old: u32,
    count: u32,
    appended: &[u8],
) -> ANNResult<()> {
    let pivot_output = get_pq_pivot_file(prefix);
    fs::copy(pivots, &pivot_output)?;
    File::open(&pivot_output)?.sync_all()?;

    let mut input = BufReader::new(File::open(codes)?);
    if input.read_u32::<LittleEndian>()? != old
        || input.read_u32::<LittleEndian>()? as usize != chunks
    {
        return Err(invalid("invalid navigation PQ code header"));
    }
    let mut out = BufWriter::new(File::create(get_compressed_pq_file(prefix))?);
    out.write_u32::<LittleEndian>(count)?;
    out.write_u32::<LittleEndian>(chunks as u32)?;
    if io::copy(&mut input, &mut out)? != u64::from(old) * chunks as u64 {
        return Err(invalid("invalid navigation PQ code length"));
    }
    out.write_all(appended)?;
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prune_before_next_search_and_restore_original_ids() {
        for workers in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let order = [3, 0, 2, 1];
            let pruned = AtomicUsize::new(0);
            let result = search_and_prune(
                &order,
                workers,
                8,
                RayonThreadPoolRef::new(&pool),
                |row, mut scratch| {
                    if workers == 1 {
                        assert_eq!(order[pruned.load(Ordering::Relaxed)], row);
                    }
                    assert!(scratch.0.is_empty());
                    scratch.0.extend([row as u32, 99]);
                    Ok((scratch, 1, 2))
                },
                |row, ids| {
                    assert_eq!(ids, &[row as u32, 99]);
                    pruned.fetch_add(1, Ordering::Relaxed);
                    let mut edges = AdjacencyList::new();
                    edges.overwrite_trusted(&ids[..1]);
                    edges
                },
            )
            .unwrap();
            assert_eq!(result.candidate_capacity, 8 * workers.min(order.len()));
            assert_eq!((result.read_requests, result.record_requests), (4, 8));
            for (row, edges) in result.outgoing.iter().enumerate() {
                assert_eq!(&edges[..], &[row as u32]);
            }
        }
    }

    #[test]
    fn expansion_records_only_ids_in_visit_order() {
        let mut ids = ExpandedIds(Vec::new());
        for id in [17, 8, 17] {
            ids.record(Neighbor::new(id, f32::NAN), 1, 1);
        }
        assert_eq!(ids.0, [17, 8, 17]);
    }

    #[test]
    fn packed_layout_uses_native_width() {
        use crate::data_model::GraphMetadata;
        use std::io::Seek;
        fn check<T>(width: usize) {
            let mut file = tempfile::tempfile().unwrap();
            let node = 128 * width + 260;
            let meta =
                GraphMetadata::new(1, 128, 0, node as u64, 4096 / node as u64, 0, 0, 8192, 0);
            let header = GraphHeader::new(meta, 4096, GraphHeader::CURRENT_LAYOUT_VERSION);
            file.write_all(&[0; 8]).unwrap();
            file.write_all(&header.to_bytes().unwrap()).unwrap();
            file.set_len(8192).unwrap();
            file.rewind().unwrap();
            let layout = Layout::read::<T>(&mut file).unwrap();
            assert_eq!(layout.degree, 64);
            let mut record = vec![0xaa; node];
            layout.set_neighbors(&mut record, &[0]).unwrap();
            assert!(record[..128 * width].iter().all(|v| *v == 0xaa));
            assert_eq!(layout.neighbors(&record).unwrap(), [0]);
        }
        check::<i8>(1);
        check::<u8>(1);
        check::<f32>(4);
    }

    #[test]
    fn pipeline_preserves_order_and_zeroes_appended_bytes() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let pool = RayonThreadPoolRef::new(&pool);
            for (old, total) in [(3, 4), (8, 8), (8, 16), (11, 13), (13, 37), (32, 33)] {
                let mut input = vec![99; old];
                let mut output = Vec::new();
                let stats = pipeline_windows(
                    &mut input.as_slice(),
                    &mut output,
                    old,
                    total,
                    8,
                    pool,
                    |offset, bytes| {
                        for (i, byte) in bytes.iter_mut().enumerate() {
                            *byte += (offset + i) as u8;
                        }
                        Ok(bytes.len() as u64)
                    },
                )
                .unwrap();
                input.resize(total, 0);
                for (i, byte) in input.iter_mut().enumerate() {
                    *byte += i as u8;
                }
                assert_eq!(output, input);
                assert_eq!(stats.blocks, total as u64);
            }
            assert!(pipeline_windows(
                &mut &[0u8; 8][..],
                &mut Vec::new(),
                9,
                16,
                8,
                pool,
                |_, _| Ok(1)
            )
            .is_err());
            assert!(pipeline_windows(
                &mut &[0u8; 8][..],
                &mut &mut [0u8; 7][..],
                8,
                16,
                8,
                pool,
                |_, _| Ok(1)
            )
            .is_err());
            assert!(pipeline_windows(
                &mut &[0u8; 8][..],
                &mut Vec::new(),
                8,
                16,
                8,
                pool,
                |_, _| Err(invalid("merge"))
            )
            .is_err());
        }
    }

    #[test]
    fn pq_distances_preserve_float_bits() {
        for (chunks, centers) in [(16, 256), (8, 256), (16, 128)] {
            let distance = PqDistance {
                centers,
                tables: (0..chunks * centers * centers)
                    .map(|i| ((i * 37) % 65521) as f32 / 71.0)
                    .collect(),
            };
            for row in 0..centers {
                let a: Vec<_> = (0..chunks)
                    .map(|i| ((row + i * 17) % centers) as u8)
                    .collect();
                let b: Vec<_> = a.iter().map(|&x| (centers - 1) as u8 - x).collect();
                assert_eq!(
                    distance.evaluate_similarity(&a, &b).to_bits(),
                    distance.generic_distance(&a, &b).to_bits()
                );
            }
        }
    }

    #[test]
    fn reverse_edges_preserve_source_order_and_gaps() {
        for base in [8, 1000] {
            let mut rows = vec![AdjacencyList::new(); 3];
            for (row, targets) in rows.iter_mut().zip([[7, 0], [1, 7], [7, 1]]) {
                for target in targets {
                    row.push(target);
                }
            }
            let reverse = ReverseEdges::build(base, &rows).unwrap();
            assert_eq!(matches!(reverse, ReverseEdges::Dense { .. }), base == 8);
            for id in 0..base {
                let expected: Vec<_> = rows
                    .iter()
                    .enumerate()
                    .filter(|(_, row)| row.contains(id))
                    .map(|(i, _)| base + i as u32)
                    .collect();
                assert_eq!(reverse.get(id as usize).unwrap_or_default(), expected);
            }
        }
        assert!(ReverseEdges::build(8, &[AdjacencyList::new()]).is_err());
    }
}
