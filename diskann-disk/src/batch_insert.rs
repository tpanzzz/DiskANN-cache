/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Offline batch insertion into an unfiltered, full-vector f32 L2 disk graph.

#[cfg(feature = "hyperclock")]
mod hyperclock;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
    time::{Duration, Instant},
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use diskann::{ANNError, ANNResult};
use diskann_providers::storage::{
    get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file, FileStorageProvider, PQStorage,
};
use diskann_providers::utils::{ParallelIteratorInPool, RayonThreadPoolRef};
use diskann_utils::views::MatrixView;
use diskann_vector::{
    distance::{Metric, SquaredL2},
    PureDistanceFunction,
};
use rayon::prelude::*;

use crate::{
    data_model::{AdHoc, CachePolicyKind, CachingStrategy, GraphHeader},
    search::provider::{
        disk_provider::DiskIndexSearcher, disk_vertex_provider_factory::DiskVertexProviderFactory,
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
    pub alpha: f32,
    pub cache: BatchCache,
}

/// Search read counts and elapsed time for the two batch phases.
#[derive(Debug)]
pub struct BatchInsertStats {
    pub search_time: Duration,
    pub patch_time: Duration,
    pub record_requests: u64,
    pub read_requests: u64,
    pub patched_blocks: u64,
    pub new_nodes_with_backlinks: usize,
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
    fn read(input: &mut File) -> ANNResult<Self> {
        let mut bytes = vec![0; 8 + GraphHeader::get_size()];
        input.read_exact(&mut bytes)?;
        let header = GraphHeader::try_from(&bytes[8..])?;
        let meta = header.metadata();
        let block = usize::try_from(header.block_size())?;
        let node = usize::try_from(meta.node_len)?;
        let per_block = usize::try_from(meta.num_nodes_per_block)?;
        let degree = header.max_degree::<f32>()?;
        let count = u32::try_from(meta.num_pts)?;
        let vector_bytes = meta
            .dims
            .checked_mul(4)
            .ok_or_else(|| invalid("dimension overflow"))?;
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
                "batch insertion requires a native packed f32 graph with no associated data",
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

    fn position(&self, id: u32) -> (u64, usize) {
        let id = id as usize;
        (
            1 + (id / self.per_block) as u64,
            (id % self.per_block) * self.node,
        )
    }

    fn vector(&self, file: &mut File, id: u32) -> ANNResult<Vec<f32>> {
        let (block, offset) = self.position(id);
        file.seek(SeekFrom::Start(block * self.block as u64 + offset as u64))?;
        let mut vector = vec![0.0; self.vector_bytes / 4];
        file.read_f32_into::<LittleEndian>(&mut vector)?;
        Ok(vector)
    }

    fn neighbors(&self, record: &[u8], count: u32) -> ANNResult<Vec<u32>> {
        let mut bytes = &record[self.vector_bytes..];
        let degree = bytes.read_u32::<LittleEndian>()? as usize;
        if degree > self.degree {
            return Err(invalid("invalid degree in input graph"));
        }
        let mut ids = vec![0; degree];
        bytes.read_u32_into::<LittleEndian>(&mut ids)?;
        if ids.iter().any(|&id| id >= count) {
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

fn l2(left: &[f32], right: &[f32]) -> f32 {
    SquaredL2::evaluate(left, right)
}

// Use exact squared L2 and deterministic ID tie breaking for both edge directions.
fn prune(
    center: &[f32],
    mut candidates: Vec<(u32, Vec<f32>)>,
    degree: usize,
    alpha: f32,
) -> Vec<u32> {
    let mut distances: Vec<_> = candidates
        .iter()
        .map(|(id, v)| (l2(center, v), *id))
        .collect();
    let mut indices: Vec<_> = (0..candidates.len()).collect();
    indices.sort_unstable_by(|&a, &b| {
        distances[a]
            .0
            .total_cmp(&distances[b].0)
            .then(distances[a].1.cmp(&distances[b].1))
    });
    let mut kept = Vec::with_capacity(degree);
    for i in indices {
        let distance = distances[i].0;
        if distance < 0.0 {
            continue;
        }
        kept.push(candidates[i].0);
        if kept.len() == degree {
            break;
        }
        let vector = std::mem::take(&mut candidates[i].1);
        for (j, (_, candidate)) in candidates.iter().enumerate() {
            if !candidate.is_empty()
                && distances[j].0 >= 0.0
                && alpha * l2(&vector, candidate) <= distances[j].0
            {
                distances[j].0 = -1.0;
            }
        }
    }
    kept
}

/// Insert all rows, dispatching searches in the supplied permutation of row IDs.
/// The source index must remain immutable. New IDs follow matrix row order.
/// On success the new index prefix is `output/index`.
pub fn batch_insert_f32_l2(
    base_prefix: &str,
    output: &Path,
    vectors: MatrixView<'_, f32>,
    order: &[usize],
    config: &BatchInsertConfig,
) -> ANNResult<BatchInsertStats> {
    let graph_path = get_disk_index_file(base_prefix);
    let mut source = File::open(&graph_path)?;
    let layout = Layout::read(&mut source)?;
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
        if vectors.row(row).iter().any(|x| !x.is_finite()) {
            return Err(invalid("insertion vectors must be finite"));
        }
    }

    let strategy = match config.cache {
        BatchCache::None
        | BatchCache::ShardedLru { capacity: 0, .. }
        | BatchCache::HyperClock { .. } => CachingStrategy::None,
        BatchCache::ShardedLru { capacity, shards } => CachingStrategy::ShardedDynamicNodeCache {
            policy: CachePolicyKind::Lru,
            capacity,
            cache_shards: shards,
            admission: Default::default(),
        },
    };
    let factory = DiskVertexProviderFactory::<AdHoc<f32>, _>::new(
        AlignedFileReaderFactory::new(get_disk_index_file(base_prefix)),
        strategy,
    )?;
    #[cfg(feature = "hyperclock")]
    let mut factory = factory;
    if let BatchCache::HyperClock { capacity } = config.cache {
        if capacity > 0 {
            #[cfg(feature = "hyperclock")]
            {
                use crate::search::provider::cached_disk_vertex_provider::SharedNodeCache;
                factory.cache = Some(SharedNodeCache::Custom(std::sync::Arc::new(
                    hyperclock::HyperClock::new(capacity.min(layout.count as usize))?,
                )));
            }
            #[cfg(not(feature = "hyperclock"))]
            return Err(invalid(
                "rebuild with the hyperclock feature to use HyperClockCache",
            ));
        }
    }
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
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = (0..config.threads)
        .into_par_iter()
        .map(|_| {
            let mut local = Vec::new();
            loop {
                let slot = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&row) = order.get(slot) else { break };
                let mut result = searcher.search(
                    vectors.row(row),
                    config.search_list.min(layout.count),
                    config.search_list,
                    Some(config.beam_width),
                    None,
                    false,
                )?;
                result.results.truncate(result.stats.result_count as usize);
                let stats = result.stats.query_statistics;
                let ids = result
                    .results
                    .into_iter()
                    .map(|item| item.vertex_id)
                    .collect::<Vec<_>>();
                local.push((row, ids, stats));
            }
            Ok(local)
        })
        .collect_in_pool::<ANNResult<Vec<_>>>(RayonThreadPoolRef::new(&pool))?;
    let search_time = start.elapsed();
    drop(searcher);

    let start = Instant::now();
    let mut candidates = vec![Vec::new(); vectors.nrows()];
    let mut read_requests = 0;
    let mut record_requests = 0;
    for (row, ids, stats) in results.into_iter().flatten() {
        candidates[row] = ids;
        read_requests += u64::from(stats.total_io_operations);
        record_requests += u64::from(stats.total_vertices_loaded);
    }
    let mut reverse = BTreeMap::<u32, Vec<u32>>::new();
    let mut outgoing = Vec::with_capacity(vectors.nrows());
    for (row, ids) in candidates.iter_mut().enumerate() {
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() || ids.iter().any(|&id| id >= layout.count) {
            return Err(invalid(
                "search failed to supply valid insertion candidates",
            ));
        }
        let ranked = ids
            .iter()
            .copied()
            .map(|id| Ok((id, layout.vector(&mut source, id)?)))
            .collect::<ANNResult<Vec<_>>>()?;
        let neighbors = prune(vectors.row(row), ranked, layout.degree, config.alpha);
        for &id in &neighbors {
            reverse
                .entry(id)
                .or_default()
                .push(layout.count + row as u32);
        }
        outgoing.push(neighbors);
    }

    let prefix = staging.path().join("index");
    let prefix = prefix
        .to_str()
        .ok_or_else(|| invalid("output path must be UTF-8"))?;
    let (patched_blocks, new_nodes_with_backlinks) = patch(
        &layout,
        &mut source,
        File::open(graph_path)?,
        &get_disk_index_file(prefix),
        count,
        vectors,
        &reverse,
        &outgoing,
        &candidates,
        config.alpha,
    )?;
    extend_pq(
        &pivot_path,
        &code_path,
        prefix,
        reader.get_pq_data().get_num_chunks(),
        layout.count,
        count,
        vectors,
    )?;
    File::open(staging.path())?.sync_all()?;
    fs::rename(staging.path(), output)?;
    File::open(parent)?.sync_all()?;
    Ok(BatchInsertStats {
        search_time,
        patch_time: start.elapsed(),
        record_requests,
        read_requests,
        patched_blocks,
        new_nodes_with_backlinks,
    })
}

#[allow(clippy::too_many_arguments)]
fn patch(
    layout: &Layout,
    source: &mut File,
    sequential: File,
    destination: &str,
    count: u32,
    vectors: MatrixView<'_, f32>,
    reverse: &BTreeMap<u32, Vec<u32>>,
    outgoing: &[Vec<u32>],
    search_candidates: &[Vec<u32>],
    alpha: f32,
) -> ANNResult<(u64, usize)> {
    let output = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(destination)?;
    let mut out = BufWriter::new(output);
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
    out.write_all(&block)?;

    let mut patched = BTreeSet::new();
    let mut attached = vec![false; vectors.nrows()];
    for first in (0..count).step_by(layout.per_block) {
        block.fill(0);
        if first < layout.count {
            input.read_exact(&mut block)?;
        }
        let mut changed = false;
        for id in first..count.min(first.saturating_add(layout.per_block as u32)) {
            let (_, offset) = layout.position(id);
            let record = &mut block[offset..offset + layout.node];
            if id >= layout.count {
                let row = (id - layout.count) as usize;
                let mut bytes = &mut record[..layout.vector_bytes];
                for &value in vectors.row(row) {
                    bytes.write_f32::<LittleEndian>(value)?;
                }
                layout.set_neighbors(record, &outgoing[row])?;
                changed = true;
            } else if let Some(proposals) = reverse.get(&id) {
                let mut ids = layout.neighbors(record, layout.count)?;
                ids.extend(proposals.iter().copied());
                ids.sort_unstable();
                ids.dedup();
                ids.retain(|&neighbor| neighbor != id);
                if ids.len() > layout.degree {
                    let center = layout.vector(source, id)?;
                    let candidates = ids
                        .into_iter()
                        .map(|neighbor| {
                            let vector = if neighbor < layout.count {
                                layout.vector(source, neighbor)?
                            } else {
                                vectors.row((neighbor - layout.count) as usize).to_vec()
                            };
                            Ok((neighbor, vector))
                        })
                        .collect::<ANNResult<Vec<_>>>()?;
                    ids = prune(&center, candidates, layout.degree, alpha);
                }
                for &neighbor in &ids {
                    if neighbor >= layout.count {
                        attached[(neighbor - layout.count) as usize] = true;
                    }
                }
                layout.set_neighbors(record, &ids)?;
                changed = true;
            }
        }
        if changed {
            patched.insert(layout.position(first).0);
        }
        out.write_all(&block)?;
    }
    out.flush()?;
    for (row, has_backlink) in attached.iter().enumerate() {
        if !has_backlink {
            attach_isolated_node(
                layout,
                out.get_mut(),
                count,
                layout.count + row as u32,
                &outgoing[row],
                &search_candidates[row],
                &mut patched,
            )?;
        }
    }
    out.get_ref().sync_all()?;
    Ok((patched.len() as u64, outgoing.len()))
}

fn attach_isolated_node(
    layout: &Layout,
    file: &mut File,
    count: u32,
    id: u32,
    outgoing: &[u32],
    candidates: &[u32],
    patched: &mut BTreeSet<u64>,
) -> ANNResult<()> {
    let mut block = vec![0; layout.block];
    // Prefer a spare slot at a node the insertion search actually visited.
    for &parent in outgoing.iter().chain(candidates) {
        let (sector, offset) = layout.position(parent);
        file.seek(SeekFrom::Start(sector * layout.block as u64))?;
        file.read_exact(&mut block)?;
        let record = &mut block[offset..offset + layout.node];
        let mut neighbors = layout.neighbors(record, count)?;
        if neighbors.len() < layout.degree {
            neighbors.push(id);
            layout.set_neighbors(record, &neighbors)?;
            file.seek(SeekFrom::Start(sector * layout.block as u64))?;
            file.write_all(&block)?;
            patched.insert(sector);
            return Ok(());
        }
    }

    // Subdivide an entry-point edge when all visited nodes are full. The displaced
    // target remains reachable along entry -> new -> target, with bounded degree.
    let entry = layout.header.metadata().medoid as u32;
    let (sector, offset) = layout.position(entry);
    file.seek(SeekFrom::Start(sector * layout.block as u64))?;
    file.read_exact(&mut block)?;
    let record = &mut block[offset..offset + layout.node];
    let mut neighbors = layout.neighbors(record, count)?;
    let displaced = *neighbors
        .first()
        .ok_or_else(|| invalid("empty entry-point adjacency"))?;
    neighbors[0] = id;
    layout.set_neighbors(record, &neighbors)?;
    file.seek(SeekFrom::Start(sector * layout.block as u64))?;
    file.write_all(&block)?;
    patched.insert(sector);

    let (sector, offset) = layout.position(id);
    file.seek(SeekFrom::Start(sector * layout.block as u64))?;
    file.read_exact(&mut block)?;
    let record = &mut block[offset..offset + layout.node];
    let mut neighbors = layout.neighbors(record, count)?;
    if !neighbors.contains(&displaced) {
        if neighbors.len() == layout.degree {
            neighbors.pop();
        }
        neighbors.push(displaced);
        layout.set_neighbors(record, &neighbors)?;
        file.seek(SeekFrom::Start(sector * layout.block as u64))?;
        file.write_all(&block)?;
    }
    Ok(())
}

fn extend_pq(
    pivots: &str,
    codes: &str,
    prefix: &str,
    chunks: usize,
    old: u32,
    count: u32,
    vectors: MatrixView<'_, f32>,
) -> ANNResult<()> {
    let storage = PQStorage::new(pivots, codes, None);
    let dim = vectors.ncols();
    let (centers, centroid, offsets) =
        storage.load_existing_pivot_data(&chunks, &256, &dim, &FileStorageProvider)?;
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
    let mut code = vec![0; chunks];
    let mut centered = vec![0.0; dim];
    for row in 0..vectors.nrows() {
        for ((target, &x), &mean) in centered.iter_mut().zip(vectors.row(row)).zip(&centroid) {
            *target = x - mean;
        }
        for (byte, bounds) in code.iter_mut().zip(offsets.windows(2)) {
            let range = bounds[0]..bounds[1];
            *byte = centers
                .chunks_exact(dim)
                .enumerate()
                .map(|(i, center)| (i, l2(&centered[range.clone()], &center[range.clone()])))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .ok_or_else(|| invalid("missing PQ centers"))?
                .0 as u8;
        }
        out.write_all(&code)?;
    }
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}
