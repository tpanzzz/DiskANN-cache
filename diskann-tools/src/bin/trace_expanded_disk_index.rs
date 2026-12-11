/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
};

use anyhow::{ensure, Result};
use byteorder::{LittleEndian, WriteBytesExt};
use clap::Parser;
use diskann_disk::{
    data_model::CachingStrategy,
    search::provider::{
        disk_provider::DiskIndexSearcher, disk_vertex_provider_factory::DiskVertexProviderFactory,
    },
    storage::disk_index_reader::DiskIndexReader,
    utils::AlignedFileReaderFactory,
};
use diskann_providers::{
    storage::{
        get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file, FileStorageProvider,
    },
    utils::{ParallelIteratorInPool, RayonThreadPoolRef},
};
use diskann_tools::utils::GraphDataF32Vector;
use diskann_utils::io::read_bin;
use diskann_vector::distance::Metric;
use rayon::prelude::*;

#[derive(Parser)]
#[command(about = "Record each f32 insertion search's expanded nodes in input row order")]
struct Args {
    #[arg(long)]
    base_prefix: String,
    #[arg(long)]
    vectors: PathBuf,
    /// New output directory. The trace stores one u32 length and that many u32 IDs per row.
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    threads: usize,
    #[arg(long, default_value_t = 100)]
    search_list: usize,
    #[arg(long, default_value_t = 4)]
    beam_width: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.threads > 0, "threads must be positive");
    let factory = DiskVertexProviderFactory::<GraphDataF32Vector, _>::new(
        AlignedFileReaderFactory::new(get_disk_index_file(&args.base_prefix)),
        CachingStrategy::None,
    )?;
    let reader = DiskIndexReader::new(
        get_pq_pivot_file(&args.base_prefix),
        get_compressed_pq_file(&args.base_prefix),
        &FileStorageProvider,
    )?;
    let vectors = read_bin::<f32>(&mut File::open(args.vectors)?)?;
    ensure!(
        vectors.ncols() == reader.get_pq_data().get_dim(),
        "query dimension differs from the index"
    );
    let search =
        DiskIndexSearcher::new(args.threads, usize::MAX, &reader, factory, Metric::L2, None)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()?;
    fs::create_dir(&args.output)?;
    let stage = args.output.join("expanded.partial");
    let mut output = BufWriter::with_capacity(1024 * 1024, File::create_new(&stage)?);
    output.write_u32::<LittleEndian>(u32::try_from(vectors.nrows())?)?;
    let mut events = 0_u64;
    const WINDOW: usize = 8192;
    for first in (0..vectors.nrows()).step_by(WINDOW) {
        // The indexed iterator preserves row order after workers finish each window.
        let records: Vec<_> = (first..(first + WINDOW).min(vectors.nrows()))
            .into_par_iter()
            .map(|row| search.search_expanded(vectors.row(row), args.search_list, args.beam_width))
            .collect_in_pool(RayonThreadPoolRef::new(&pool));
        for record in records {
            let (expanded, reads, requests) = record?;
            let len = u32::try_from(expanded.visited.len())?;
            ensure!(
                u64::from(len) == requests && requests == reads,
                "trace must cover every uncached expansion"
            );
            output.write_u32::<LittleEndian>(len)?;
            for id in expanded.ids() {
                output.write_u32::<LittleEndian>(id)?;
            }
            events += u64::from(len);
        }
        eprintln!(
            "completed rows={} events={events}",
            (first + WINDOW).min(vectors.nrows())
        );
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);
    fs::rename(stage, args.output.join("expanded.u32"))?;
    println!(
        "{}",
        serde_json::json!({"rows": vectors.nrows(), "events": events})
    );
    Ok(())
}
