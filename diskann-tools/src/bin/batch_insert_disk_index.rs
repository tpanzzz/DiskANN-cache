/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{fs, fs::File, path::PathBuf};

use anyhow::Result;
use clap::{Parser, ValueEnum};
use diskann_disk::batch_insert::{batch_insert_f32_l2, BatchCache, BatchInsertConfig};
use diskann_utils::io::read_bin;

#[derive(Clone, Copy, ValueEnum)]
enum Policy {
    None,
    Lru,
    HyperClock,
}

#[derive(Parser)]
#[command(about = "Batch insert f32 vectors into a native L2 DiskANN index")]
struct Args {
    #[arg(long)]
    base_prefix: String,
    #[arg(long)]
    insert_vectors: PathBuf,
    /// Whitespace-separated zero-based insertion row IDs, in dispatch order.
    #[arg(long)]
    order: Option<PathBuf>,
    /// New output directory for the patched index.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value_t = 100)]
    search_list: u32,
    #[arg(long, default_value_t = 4)]
    beam_width: usize,
    /// Occlusion ratio in Euclidean distance units.
    #[arg(long, default_value_t = 1.2)]
    alpha: f32,
    #[arg(long, value_enum, default_value = "none")]
    policy: Policy,
    #[arg(long, default_value_t = 0)]
    cache_records: usize,
    #[arg(long, default_value_t = 64)]
    cache_shards: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let vectors = read_bin::<f32>(&mut File::open(args.insert_vectors)?)?;
    let order = match args.order {
        Some(path) => fs::read_to_string(path)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?,
        None => (0..vectors.nrows()).collect(),
    };
    let cache = match args.policy {
        Policy::None => BatchCache::None,
        Policy::HyperClock => BatchCache::HyperClock {
            capacity: args.cache_records,
        },
        Policy::Lru => BatchCache::ShardedLru {
            capacity: args.cache_records,
            shards: args.cache_shards,
        },
    };
    let config = BatchInsertConfig {
        threads: args.threads,
        search_list: args.search_list,
        beam_width: args.beam_width,
        alpha: args.alpha,
        cache,
    };
    let stats = batch_insert_f32_l2(
        &args.base_prefix,
        &args.output,
        vectors.as_view(),
        &order,
        &config,
    )?;
    println!(
        "{}",
        serde_json::json!({
            "pq_encode_seconds": stats.pq_encode_time.as_secs_f64(),
            "insert_prune_seconds": stats.insert_prune_time.as_secs_f64(),
            "patch_prune_seconds": stats.patch_prune_time.as_secs_f64(),
            "write_seconds": stats.write_time.as_secs_f64(),
            "search_seconds": stats.search_time.as_secs_f64(),
            "patch_read_seconds": stats.patch_read_time.as_secs_f64(),
            "graph_sync_seconds": stats.graph_sync_time.as_secs_f64(),
            "publish_seconds": stats.publish_time.as_secs_f64(),
            "patch_seconds": stats.patch_time.as_secs_f64(),
            "record_requests": stats.record_requests,
            "read_requests": stats.read_requests,
            "patched_blocks": stats.patched_blocks,
        })
    );
    Ok(())
}
