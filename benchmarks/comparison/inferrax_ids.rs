// Local fixed-ID runner for inferrax 73e8659. Build as an example in a disposable checkout.
use inferrax::{
    scheduler::{Scheduler, SchedulerOptions},
    Checkpoint,
};
use serde_json::{json, Value};
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 4 {
        return Err("Expected MODEL_DIR CASES_JSON CASE [CASE ...]".into());
    }
    let cache = env::var("BENCH_EXPERT_MIB")
        .unwrap_or_else(|_| "8192".into())
        .parse::<usize>()
        .map_err(|_| "Invalid cache size")?;
    if !(256..=16384).contains(&cache) {
        return Err("Expected 256 to 16384 MiB".into());
    }
    let cases: Value = serde_json::from_slice(&fs::read(&args[2]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    // SAFETY: caller provides immutable local files with verified checksums.
    let mut model = unsafe { Checkpoint::open(Path::new(&args[1])) }?;
    model.set_shared_cache_bytes(2048 << 20);
    model.set_expert_cache_bytes(cache << 20)?;
    model.set_kv_fp16(true);
    let mut runner = Scheduler::with_options(
        &model,
        None,
        SchedulerOptions {
            max_sequences: 1,
            token_budget: 24576,
            lookahead: 0,
            max_model_len: Some(65536),
            prefix_cache_entries: 0,
        },
    )?;
    for name in &args[3..] {
        let item = &cases[name];
        let ids: Vec<u32> =
            serde_json::from_value(item["ids"].clone()).map_err(|e| e.to_string())?;
        let limit = item["limit"].as_u64().ok_or("missing limit")? as usize;
        let mut tokens = Vec::with_capacity(limit);
        let mut first = None;
        let before = model.expert_stats().unwrap_or_default();
        let t = Instant::now();
        let cached = runner.submit_with_cache(name, ids, limit)?;
        if cached != 0 {
            return Err("prefix hit".into());
        }
        while !runner.is_empty() {
            for step in runner.tick()? {
                if let Some(e) = step.error {
                    return Err(e);
                }
                if let Some(id) = step.token {
                    first.get_or_insert_with(|| t.elapsed().as_secs_f64());
                    tokens.push(id);
                }
            }
        }
        let seconds = t.elapsed().as_secs_f64();
        let after = model.expert_stats().unwrap_or_default();
        println!(
            "{}",
            json!({"name":name,"tokens":tokens,"ttft":first.ok_or("no tokens")?,
            "seconds":seconds,"cached":cached,"expert_reads":after.bytes_read-before.bytes_read,
            "cache_mib":cache,"expert_resident":after.resident_bytes,"shared":model.shared_cache_bytes()})
        );
    }
    Ok(())
}
