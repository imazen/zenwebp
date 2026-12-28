//! Meta-Huffman encoding for spatially-varying codes.
//!
//! Builds per-tile histograms from backward references, clusters them
//! using entropy-based greedy merging (matching libwebp), and produces
//! a histogram index map for spatially-varying Huffman codes.

use alloc::vec;
use alloc::vec::Vec;

use super::encode::{MAX_HUFFMAN_BITS, MIN_HUFFMAN_BITS};
use super::entropy::{
    HistoEntropyCache, HistogramCosts, LOG_2_PRECISION_BITS, compute_histogram_cost_with_parity,
    compute_literal_cost_with_parity, costs_from_merge, get_combined_histogram_cost_cached,
    get_combined_histogram_cost_with_detail, get_combined_histogram_cost_with_detail_cached,
    get_combined_histogram_cost_with_parity,
};
use super::histogram::Histogram;
use super::types::{BackwardRefs, PixOrCopy, subsample_size};
use enough::Stop;

/// Pixels/tokens between `stop` polls in the histogram-building and
/// clustering passes below (well under the ~50 ms responsiveness target).
const REFS_TOKEN_STOP_STRIDE: usize = 1 << 15;

// === Instrumentation counters for tracing clustering behavior ===
#[cfg(feature = "__mode_debug")]
mod cluster_trace {
    use core::sync::atomic::{AtomicU64, Ordering};

    static CLUSTER_CALLS: AtomicU64 = AtomicU64::new(0);
    static INITIAL_HISTOGRAMS: AtomicU64 = AtomicU64::new(0);
    static ENTROPY_BIN_MERGES: AtomicU64 = AtomicU64::new(0);
    static STOCHASTIC_OUTER_ITERS: AtomicU64 = AtomicU64::new(0);
    static STOCHASTIC_PAIR_EVALS: AtomicU64 = AtomicU64::new(0);
    static STOCHASTIC_MERGES: AtomicU64 = AtomicU64::new(0);
    static STOCHASTIC_QUEUE_UPDATES: AtomicU64 = AtomicU64::new(0);
    static GREEDY_INITIAL_PAIRS: AtomicU64 = AtomicU64::new(0);
    static GREEDY_MERGES: AtomicU64 = AtomicU64::new(0);
    static GREEDY_NEW_PAIRS: AtomicU64 = AtomicU64::new(0);
    static REMAP_EVALS: AtomicU64 = AtomicU64::new(0);
    static POST_ENTROPY_BIN_COUNT: AtomicU64 = AtomicU64::new(0);
    static POST_STOCHASTIC_COUNT: AtomicU64 = AtomicU64::new(0);
    static POST_GREEDY_COUNT: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn inc_cluster_calls() {
        CLUSTER_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn add_initial_histograms(n: u64) {
        INITIAL_HISTOGRAMS.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_entropy_bin_merges() {
        ENTROPY_BIN_MERGES.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_stochastic_outer_iters() {
        STOCHASTIC_OUTER_ITERS.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn add_stochastic_pair_evals(n: u64) {
        STOCHASTIC_PAIR_EVALS.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_stochastic_merges() {
        STOCHASTIC_MERGES.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_stochastic_queue_updates() {
        STOCHASTIC_QUEUE_UPDATES.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn add_greedy_initial_pairs(n: u64) {
        GREEDY_INITIAL_PAIRS.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_greedy_merges() {
        GREEDY_MERGES.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn add_greedy_new_pairs(n: u64) {
        GREEDY_NEW_PAIRS.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn add_remap_evals(n: u64) {
        REMAP_EVALS.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn set_post_entropy_bin_count(n: u64) {
        POST_ENTROPY_BIN_COUNT.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn set_post_stochastic_count(n: u64) {
        POST_STOCHASTIC_COUNT.fetch_add(n, Ordering::Relaxed);
    }
    #[inline]
    pub fn set_post_greedy_count(n: u64) {
        POST_GREEDY_COUNT.fetch_add(n, Ordering::Relaxed);
    }

    pub fn print_and_reset() {
        eprintln!("=== Clustering Stats ===");
        eprintln!(
            "cluster_histograms calls: {}",
            CLUSTER_CALLS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "initial histograms (total): {}",
            INITIAL_HISTOGRAMS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "entropy bin merges: {}",
            ENTROPY_BIN_MERGES.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "post-entropy-bin active: {}",
            POST_ENTROPY_BIN_COUNT.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "stochastic outer iters: {}",
            STOCHASTIC_OUTER_ITERS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "stochastic pair evals (HistoQueuePush): {}",
            STOCHASTIC_PAIR_EVALS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "stochastic merges: {}",
            STOCHASTIC_MERGES.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "stochastic queue update re-evals: {}",
            STOCHASTIC_QUEUE_UPDATES.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "post-stochastic active: {}",
            POST_STOCHASTIC_COUNT.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "greedy initial pairs eval: {}",
            GREEDY_INITIAL_PAIRS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "greedy merges: {}",
            GREEDY_MERGES.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "greedy new pair evals: {}",
            GREEDY_NEW_PAIRS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "post-greedy active: {}",
            POST_GREEDY_COUNT.swap(0, Ordering::Relaxed)
        );
        eprintln!("remap evals: {}", REMAP_EVALS.swap(0, Ordering::Relaxed));
    }
}

#[cfg(not(feature = "__mode_debug"))]
mod cluster_trace {
    #[inline]
    pub fn inc_cluster_calls() {}
    #[inline]
    pub fn add_initial_histograms(_n: u64) {}
    #[inline]
    pub fn inc_entropy_bin_merges() {}
    #[inline]
    pub fn inc_stochastic_outer_iters() {}
    #[inline]
    pub fn add_stochastic_pair_evals(_n: u64) {}
    #[inline]
    pub fn inc_stochastic_merges() {}
    #[inline]
    pub fn inc_stochastic_queue_updates() {}
    #[inline]
    pub fn add_greedy_initial_pairs(_n: u64) {}
    #[inline]
    pub fn inc_greedy_merges() {}
    #[inline]
    pub fn add_greedy_new_pairs(_n: u64) {}
    #[inline]
    pub fn add_remap_evals(_n: u64) {}
    #[inline]
    pub fn set_post_entropy_bin_count(_n: u64) {}
    #[inline]
    pub fn set_post_stochastic_count(_n: u64) {}
    #[inline]
    pub fn set_post_greedy_count(_n: u64) {}
    pub fn print_and_reset() {}
}

/// Print and reset clustering statistics.
pub fn print_clustering_stats() {
    cluster_trace::print_and_reset();
}

/// `HISTDBG` phase trace (#71): one line per clustering phase boundary,
/// shaped like the instrumented libwebp's `LHIST phase=...` lines
/// (`dev/libwebp-histo-trace/`). No-op without `mode_debug`.
#[inline]
fn zhist_phase(_phase: &str, _size: usize, _extra: core::fmt::Arguments<'_>) {
    #[cfg(feature = "__mode_debug")]
    if std::env::var("HISTDBG").is_ok() {
        std::eprintln!("ZHIST phase={_phase} size={_size} {_extra}");
    }
}

/// Maximum Huffman group count for greedy combining.
const MAX_HISTO_GREEDY: usize = 100;

/// Number of entropy bins for initial binning (4×4×4 = 64 for 3D binning).
const NUM_PARTITIONS: usize = 4;
const BIN_SIZE: usize = NUM_PARTITIONS * NUM_PARTITIONS * NUM_PARTITIONS; // 64

/// Meta-Huffman configuration.
pub struct MetaHuffmanInfo {
    /// Histogram bits (block size = 2^bits pixels).
    pub histo_bits: u8,
    /// Number of final histogram groups.
    pub num_histograms: usize,
    /// Mapping from tile index to histogram group index.
    pub histogram_symbols: Vec<u16>,
    /// Final clustered histograms (one per group).
    pub histograms: Vec<Histogram>,
    /// Image width (for sub-image dimension computation).
    pub image_width: usize,
    /// Image height (for sub-image dimension computation).
    pub image_height: usize,
}

/// Build per-tile histograms from backward references.
///
/// Each tile covers a (2^histo_bits × 2^histo_bits) block of pixels.
/// Tokens are assigned to tiles based on the pixel position they encode.
/// Build per-tile histograms from backward references.
///
/// Each tile covers a (2^histo_bits × 2^histo_bits) block of pixels.
/// Tokens are assigned to tiles based on the pixel position they encode.
/// Assumes distances in refs are already plane codes (from apply_2d_locality).
fn build_tile_histograms(
    refs: &BackwardRefs,
    width: usize,
    _height: usize,
    histo_bits: u8,
    cache_bits: u8,
    stop: &dyn enough::Stop,
) -> Result<Vec<Histogram>, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let histo_xsize = subsample_size(width as u32, histo_bits) as usize;
    let histo_ysize = subsample_size(_height as u32, histo_bits) as usize;
    let num_tiles = histo_xsize * histo_ysize;

    let mut histos: Vec<Histogram> = (0..num_tiles).map(|_| Histogram::new(cache_bits)).collect();

    let mut x = 0usize;
    let mut y = 0usize;
    // Poll on covered-pixel boundaries, not token boundaries: Copy tokens
    // advance coverage by `len` in the inner loop below.
    let mut next_check = REFS_TOKEN_STOP_STRIDE;

    for token in refs.iter() {
        let tile_idx = (y >> histo_bits) * histo_xsize + (x >> histo_bits);
        debug_assert!(tile_idx < num_tiles);

        match *token {
            PixOrCopy::Literal(argb) => {
                histos[tile_idx].add_literal(argb);
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                }
            }
            PixOrCopy::CacheIdx(idx) => {
                histos[tile_idx].add_cache_idx(idx);
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                }
            }
            PixOrCopy::Copy { len, dist } => {
                // Distances are already plane codes
                histos[tile_idx].add_copy(len, dist);
                x += len as usize;
                while x >= width {
                    x -= width;
                    y += 1;
                }
            }
        }

        let covered = y * width + x;
        if covered >= next_check {
            stop.check()?;
            next_check = covered + REFS_TOKEN_STOP_STRIDE;
        }
    }

    Ok(histos)
}

/// Get bin ID for entropy-based binning (matching libwebp's GetBinIdForEntropy).
fn get_bin_id_for_entropy(min: u64, max: u64, val: u64) -> usize {
    if min == max {
        return 0;
    }
    // libwebp's GetBinIdForEntropy: `(int)((NUM_PARTITIONS - 1e-6) * delta /
    // range)` in double — i.e. the range cut into NUM_PARTITIONS equal
    // quartiles, the maximum landing in the last one. zenwebp used
    // `(NUM_PARTITIONS - 1) * delta / range` (thirds, bin 3 only at the
    // maximum), which put far more tiles into bin 0 and over-merged them
    // (#71: 14 distinct bins vs libwebp's 23 on `weather` m5, and an
    // entropy-bin phase ending at 118 groups vs 193).
    let range = max - min;
    let delta = val.saturating_sub(min);
    let bin = ((NUM_PARTITIONS as f64 - 1e-6) * delta as f64 / range as f64) as usize;
    bin.min(NUM_PARTITIONS - 1)
}

/// Priority queue entry for histogram pair merging.
/// Matches libwebp's HistogramPair struct.
struct HistogramPair {
    idx1: usize,
    idx2: usize,
    cost_diff: i64,
    cost_combo: u64,
    per_type_costs: [u64; 5],
}

/// Min-priority-queue for histogram pairs, sorted by cost_diff (most negative first).
/// Uses a simple array with head tracking (matching libwebp's HistoQueue).
struct HistoQueue {
    queue: Vec<HistogramPair>,
    max_size: usize,
}

impl HistoQueue {
    fn new(max_size: usize) -> Self {
        Self {
            queue: Vec::with_capacity(max_size + 1),
            max_size,
        }
    }

    /// Push a pair if it improves on the threshold. Returns cost_diff if pushed, 0 otherwise.
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        histos: &[Histogram],
        costs: &[HistogramCosts],
        caches: &[Option<HistoEntropyCache>],
        idx1: usize,
        idx2: usize,
        threshold: i64,
        parity: bool,
    ) -> i64 {
        if self.queue.len() >= self.max_size {
            return 0;
        }
        debug_assert!(threshold <= 0);

        let sum_cost = costs[idx1].total as i64 + costs[idx2].total as i64;
        let cost_threshold = sum_cost.saturating_add(threshold);
        if cost_threshold <= 0 {
            return 0;
        }

        let eval = if !parity
            && let (Some(c1), Some(c2)) = (
                caches.get(idx1).and_then(Option::as_ref),
                caches.get(idx2).and_then(Option::as_ref),
            ) {
            get_combined_histogram_cost_with_detail_cached(
                &histos[idx1],
                &costs[idx1],
                c1,
                &histos[idx2],
                &costs[idx2],
                c2,
                cost_threshold as u64,
            )
        } else {
            get_combined_histogram_cost_with_detail(
                &histos[idx1],
                &costs[idx1],
                &histos[idx2],
                &costs[idx2],
                cost_threshold as u64,
                parity,
            )
        };
        if let Some((cost_combo, per_type)) = eval {
            let cost_diff = cost_combo as i64 - sum_cost;
            #[cfg(feature = "__mode_debug")]
            if std::env::var("HISTDBG").is_ok() {
                std::eprintln!(
                    "ZHIST pair idx({idx1},{idx2}) cost1={} cost2={} combo={cost_combo} diff={cost_diff} thresh={cost_threshold}",
                    costs[idx1].total,
                    costs[idx2].total,
                );
            }
            let pair = HistogramPair {
                idx1,
                idx2,
                cost_diff,
                cost_combo,
                per_type_costs: per_type,
            };
            self.queue.push(pair);
            self.update_head(self.queue.len() - 1);
            return cost_diff;
        }
        0
    }

    /// Push a pair for greedy combining, storing per-type costs.
    #[allow(clippy::too_many_arguments)]
    fn push_greedy(
        &mut self,
        histos: &[Histogram],
        costs: &[HistogramCosts],
        caches: &[Option<HistoEntropyCache>],
        idx1: usize,
        idx2: usize,
        parity: bool,
    ) {
        let sum_cost = costs[idx1].total as i64 + costs[idx2].total as i64;
        // Threshold = sum_cost (only accept if combined < sum)
        if sum_cost <= 0 {
            return;
        }

        let eval = if !parity
            && let (Some(c1), Some(c2)) = (
                caches.get(idx1).and_then(Option::as_ref),
                caches.get(idx2).and_then(Option::as_ref),
            ) {
            get_combined_histogram_cost_with_detail_cached(
                &histos[idx1],
                &costs[idx1],
                c1,
                &histos[idx2],
                &costs[idx2],
                c2,
                sum_cost as u64,
            )
        } else {
            get_combined_histogram_cost_with_detail(
                &histos[idx1],
                &costs[idx1],
                &histos[idx2],
                &costs[idx2],
                sum_cost as u64,
                parity,
            )
        };
        if let Some((cost_combo, per_type)) = eval {
            let cost_diff = cost_combo as i64 - sum_cost;
            if cost_diff >= 0 {
                return;
            }
            let pair = HistogramPair {
                idx1,
                idx2,
                cost_diff,
                cost_combo,
                per_type_costs: per_type,
            };
            self.queue.push(pair);
            self.update_head(self.queue.len() - 1);
        }
    }

    /// Ensure queue[0] has the smallest cost_diff (most negative = best savings).
    fn update_head(&mut self, new_idx: usize) {
        if self.queue.is_empty() {
            return;
        }
        if new_idx < self.queue.len() && self.queue[new_idx].cost_diff < self.queue[0].cost_diff {
            self.queue.swap(0, new_idx);
        }
    }

    /// Remove a pair by index, replacing with last element.
    fn pop_at(&mut self, idx: usize) {
        let last = self.queue.len() - 1;
        if idx != last {
            self.queue.swap(idx, last);
        }
        self.queue.pop();
    }

    /// Replace bad_id with good_id in a pair's indices, keeping idx1 < idx2.
    fn fix_pair_idx(pair: &mut HistogramPair, bad_id: usize, good_id: usize, compact: &Compact) {
        if pair.idx1 == bad_id {
            pair.idx1 = good_id;
        }
        if pair.idx2 == bad_id {
            pair.idx2 = good_id;
        }
        let (a, b) = compact.ordered(pair.idx1, pair.idx2);
        pair.idx1 = a;
        pair.idx2 = b;
    }

    /// Re-evaluate pair cost. Returns false if pair should be removed.
    fn update_pair(
        histos: &[Histogram],
        costs: &[HistogramCosts],
        caches: &[Option<HistoEntropyCache>],
        pair: &mut HistogramPair,
        parity: bool,
    ) -> bool {
        let sum_cost = costs[pair.idx1].total as i64 + costs[pair.idx2].total as i64;
        if sum_cost <= 0 {
            return false;
        }
        let eval = if !parity
            && let (Some(c1), Some(c2)) = (
                caches.get(pair.idx1).and_then(Option::as_ref),
                caches.get(pair.idx2).and_then(Option::as_ref),
            ) {
            get_combined_histogram_cost_with_detail_cached(
                &histos[pair.idx1],
                &costs[pair.idx1],
                c1,
                &histos[pair.idx2],
                &costs[pair.idx2],
                c2,
                sum_cost as u64,
            )
        } else {
            get_combined_histogram_cost_with_detail(
                &histos[pair.idx1],
                &costs[pair.idx1],
                &histos[pair.idx2],
                &costs[pair.idx2],
                sum_cost as u64,
                parity,
            )
        };
        if let Some((cost_combo, per_type)) = eval {
            pair.cost_diff = cost_combo as i64 - sum_cost;
            pair.cost_combo = cost_combo;
            pair.per_type_costs = per_type;
            pair.cost_diff < 0
        } else {
            false
        }
    }
}

/// Mutable state shared across clustering phases.
struct ClusterState {
    histos: Vec<Histogram>,
    costs: Vec<HistogramCosts>,
    caches: Vec<Option<HistoEntropyCache>>,
    active: Vec<bool>,
}

impl ClusterState {
    fn from_tiles(tile_histos: Vec<Histogram>, low_effort_bin_only: bool, parity: bool) -> Self {
        if low_effort_bin_only {
            // Low-effort entropy binning only reads `per_type[0]` (literal cost)
            // and unconditionally merges same-bin tiles, recomputing full 5-channel
            // costs only for the <= NUM_PARTITIONS surviving clusters afterward.
            // Every token increments `h.literal`, so `lit_used` matches
            // `is_used.iter().any(|&u| u)` identically.
            let mut costs = Vec::with_capacity(tile_histos.len());
            let mut active = Vec::with_capacity(tile_histos.len());
            for (i, h) in tile_histos.iter().enumerate() {
                let (lit_cost, lit_triv, lit_used) = compute_literal_cost_with_parity(h, parity);
                costs.push(HistogramCosts {
                    total: lit_cost,
                    per_type: [lit_cost, 0, 0, 0, 0],
                    trivial_sym: [lit_triv, None, None, None, None],
                    is_used: [lit_used, false, false, false, false],
                });
                active.push(i == 0 || lit_used);
            }
            return Self {
                histos: tile_histos,
                costs,
                caches: Vec::new(),
                active,
            };
        }

        let costs: Vec<HistogramCosts> = tile_histos
            .iter()
            .map(|h| compute_histogram_cost_with_parity(h, parity))
            .collect();
        // libwebp's HistogramAnalyzeInPlace drops completely empty tile
        // histograms (tiles fully covered by LZ77 copies that started in an
        // earlier tile) BEFORE clustering. Tile 0 always carries pixel (0, 0).
        let active: Vec<bool> = costs
            .iter()
            .enumerate()
            .map(|(i, c)| i == 0 || c.is_used.iter().any(|&u| u))
            .collect();
        Self {
            histos: tile_histos,
            costs,
            caches: Vec::new(),
            active,
        }
    }

    /// Populate bitmask + `fast_slog2` caches for all active histograms when
    /// total cache size fits within a bounded 32 MiB budget.
    fn ensure_caches(&mut self, compact: &Compact, parity: bool) {
        if parity || !self.caches.is_empty() || compact.order.is_empty() {
            return;
        }
        const MAX_CACHE_BYTES: usize = 32 * 1024 * 1024;
        let per = HistoEntropyCache::approx_bytes(&self.histos[compact.order[0]]);
        if compact.order.len().saturating_mul(per) > MAX_CACHE_BYTES {
            return;
        }
        let mut caches: Vec<Option<HistoEntropyCache>> =
            (0..self.histos.len()).map(|_| None).collect();
        for &idx in &compact.order {
            caches[idx] = Some(HistoEntropyCache::from_histogram(&self.histos[idx]));
        }
        self.caches = caches;
    }

    fn count_active(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }

    /// Add `histos[src]` into `histos[dst]` in-place without cloning.
    #[inline]
    fn add_histo_in_place(&mut self, dst: usize, src: usize) {
        debug_assert!(dst != src);
        if dst < src {
            let (left, right) = self.histos.split_at_mut(src);
            left[dst].add(&right[0]);
        } else {
            let (left, right) = self.histos.split_at_mut(dst);
            right[0].add(&left[src]);
        }
    }

    /// Merge histogram `src` into `dst` unconditionally, without evaluating or
    /// updating costs (libwebp's low-effort HistogramCombineEntropyBin path).
    fn merge_pair_unconditional(&mut self, dst: usize, src: usize) {
        self.add_histo_in_place(dst, src);
        self.active[src] = false;
    }

    /// Merge histogram `src` into `dst`, using the precomputed combined cost.
    fn merge_pair(&mut self, dst: usize, src: usize, combined_cost: u64, per_type: [u64; 5]) {
        self.add_histo_in_place(dst, src);
        self.costs[dst] =
            costs_from_merge(combined_cost, per_type, &self.costs[dst], &self.costs[src]);
        if !self.caches.is_empty() {
            let src_cache = self.caches[src].take();
            if let (Some(dc), Some(sc)) = (self.caches[dst].as_mut(), src_cache.as_ref()) {
                dc.update_after_add(&self.histos[dst], sc);
            }
        }
        self.active[src] = false;
    }
}

/// Combine cost factor (matching libwebp's GetCombineCostFactor).
fn combine_cost_factor(num_active: usize, quality: u8) -> i64 {
    let mut factor = 16i64;
    if quality < 90 {
        if num_active > 256 {
            factor /= 2;
        }
        if num_active > 512 {
            factor /= 2;
        }
        if num_active > 1024 {
            factor /= 2;
        }
        if quality <= 50 {
            factor /= 2;
        }
    }
    factor
}

/// Target cluster count after stochastic combining.
/// Matches libwebp's q^3 scaling: t = 1 + round(q^3 * (MAX-1) / 100^3).
fn stochastic_target_size(quality: u8) -> usize {
    let q3 = (quality as u64) * (quality as u64) * (quality as u64);
    let t = 1 + div_round_u64(q3 * (MAX_HISTO_GREEDY as u64 - 1), 100u64 * 100 * 100);
    t.min(MAX_HISTO_GREEDY as u64) as usize
}

/// libwebp's compact histogram array (`image_histo`): `order[pos]` is the
/// original tile index at that position, `pos[orig]` its position (or
/// `NO_POS` once removed). Removal is swap-with-last, exactly like
/// `HistogramSetRemoveHistogram`, because the position sequence feeds the
/// entropy-bin walk (the swapped-in histogram is examined next), the
/// stochastic RNG picks, the greedy pair order, the remap tie-breaks and
/// the final group numbering (#71, verified event-for-event against the
/// instrumented libwebp in `dev/libwebp-histo-trace/`).
struct Compact {
    order: Vec<usize>,
    pos: Vec<usize>,
}

const NO_POS: usize = usize::MAX;

impl Compact {
    fn new(active: &[bool]) -> Self {
        let order: Vec<usize> = (0..active.len()).filter(|&i| active[i]).collect();
        let mut pos = vec![NO_POS; active.len()];
        for (p, &i) in order.iter().enumerate() {
            pos[i] = p;
        }
        Self { order, pos }
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    /// Remove `orig` by moving the last histogram into its slot.
    fn remove(&mut self, orig: usize) {
        let p = self.pos[orig];
        debug_assert!(
            p != NO_POS,
            "removing a histogram that is not in the compact array"
        );
        let last = self.order.pop().expect("compact array is not empty");
        if p < self.order.len() {
            self.order[p] = last;
            self.pos[last] = p;
        }
        self.pos[orig] = NO_POS;
    }

    /// `(a, b)` ordered by compact position (`HistoQueuePush`'s idx1 < idx2).
    fn ordered(&self, a: usize, b: usize) -> (usize, usize) {
        if self.pos[a] <= self.pos[b] {
            (a, b)
        } else {
            (b, a)
        }
    }
}

/// Phase 1: Compute per-tile entropy bin IDs from literal/red/blue costs.
fn compute_entropy_bins(state: &ClusterState, low_effort: bool) -> Vec<usize> {
    let mut lit_min = u64::MAX;
    let mut lit_max = 0u64;
    let mut red_min = u64::MAX;
    let mut red_max = 0u64;
    let mut blue_min = u64::MAX;
    let mut blue_max = 0u64;

    for (i, cost) in state.costs.iter().enumerate() {
        if !state.active[i] {
            continue;
        }
        lit_min = lit_min.min(cost.per_type[0]);
        lit_max = lit_max.max(cost.per_type[0]);
        red_min = red_min.min(cost.per_type[1]);
        red_max = red_max.max(cost.per_type[1]);
        blue_min = blue_min.min(cost.per_type[2]);
        blue_max = blue_max.max(cost.per_type[2]);
    }

    let mut bin_ids: Vec<usize> = Vec::with_capacity(state.costs.len());
    for cost in &state.costs {
        let lit_bin = get_bin_id_for_entropy(lit_min, lit_max, cost.per_type[0]);
        if low_effort {
            // libwebp GetHistoBinIndex: literal-entropy bin only (4 bins).
            bin_ids.push(lit_bin);
            continue;
        }
        let red_bin = get_bin_id_for_entropy(red_min, red_max, cost.per_type[1]);
        let blue_bin = get_bin_id_for_entropy(blue_min, blue_max, cost.per_type[2]);
        bin_ids
            .push(lit_bin * NUM_PARTITIONS * NUM_PARTITIONS + red_bin * NUM_PARTITIONS + blue_bin);
    }
    bin_ids
}

/// Phase 2: Merge histograms within each entropy bin (matching libwebp's
/// HistogramCombineEntropyBin). Uses the incoming histogram's cost for the
/// threshold, not the accumulator's.
fn entropy_bin_combine_phase(
    state: &mut ClusterState,
    quality: u8,
    bin_ids: &[usize],
    low_effort: bool,
    parity: bool,
    compact: &mut Compact,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let n = state.histos.len();
    // libwebp sizes the factor from the RAW tile count (image_histo_raw_size),
    // empties included.
    let factor = combine_cost_factor(n, quality);
    // libwebp stores `first` as a position; a bin-first that gets swapped
    // into a removed slot keeps being reached through its (now dangling)
    // pointer, i.e. by object identity — so key it by ORIGINAL index here.
    let mut bin_first: Vec<Option<usize>> = vec![None; BIN_SIZE];
    // libwebp's per-bin `num_combine_failures`: a same-bin merge that passes
    // the cost test is still SKIPPED (up to `MAX_COMBINE_FAILURES` times per
    // bin) unless the combined histogram keeps trivial red/blue/alpha symbols
    // or both candidates are already non-trivial in one of those channels.
    // Merging a trivial-symbol tile into a non-trivial one loses the
    // single-symbol codes for that group; zenwebp merged unconditionally and
    // ended with fewer Huffman groups than libwebp on every cell of the #71
    // m-sweep set (e.g. 17 vs 25 on `archives` m5).
    const MAX_COMBINE_FAILURES: u16 = 32;
    let mut bin_failures = [0u16; BIN_SIZE];

    // Walk libwebp's compact array: a removed slot is refilled by the LAST
    // histogram and that slot is examined again before moving on.
    let mut idx = 0usize;
    while idx < compact.len() {
        if idx & (REFS_TOKEN_STOP_STRIDE - 1) == 0 {
            stop.check()?;
        }
        let i = compact.order[idx];
        let bin_id = bin_ids[i];
        let Some(first) = bin_first[bin_id] else {
            bin_first[bin_id] = Some(i);
            idx += 1;
            continue;
        };

        if low_effort {
            // libwebp low-effort: merge same-bin histograms unconditionally,
            // no cost evaluation. Costs are recomputed after the loop.
            cluster_trace::inc_entropy_bin_merges();
            state.merge_pair_unconditional(first, i);
            compact.remove(i);
            continue;
        }

        // libwebp uses the incoming histogram's cost for the threshold
        // (not the accumulator's), matching HistogramCombineEntropyBin.
        let bit_cost_incoming = state.costs[i].total;
        let threshold = state.costs[first].total + bit_cost_incoming;
        let cost_thresh_val =
            threshold.saturating_sub(div_round_i64(bit_cost_incoming as i64 * factor, 100) as u64);

        let eval = get_combined_histogram_cost_with_detail(
            &state.histos[first],
            &state.costs[first],
            &state.histos[i],
            &state.costs[i],
            cost_thresh_val,
            parity,
        );
        #[cfg(feature = "__mode_debug")]
        if std::env::var("HISTDBG").is_ok() {
            std::eprintln!(
                "ZHIST bin idx={i} first={first} bin={bin_id} cost={bit_cost_incoming} thresh={} eval={}",
                -div_round_i64(bit_cost_incoming as i64 * factor, 100),
                u8::from(eval.is_some())
            );
        }
        if let Some((combined_cost, per_type)) = eval {
            // `try_combine` (HistogramCombineEntropyBin): RED=1, BLUE=2,
            // ALPHA=3 in `trivial_sym`. The combined histogram's trivial
            // symbol is the shared one or none (`costs_from_merge` rule).
            let (cf, ci) = (&state.costs[first], &state.costs[i]);
            let combo_trivial =
                |t: usize| cf.trivial_sym[t].is_some() && cf.trivial_sym[t] == ci.trivial_sym[t];
            let mut try_combine = combo_trivial(1) && combo_trivial(2) && combo_trivial(3);
            if !try_combine {
                let non_trivial = |c: &HistogramCosts| {
                    c.trivial_sym[1].is_none()
                        || c.trivial_sym[2].is_none()
                        || c.trivial_sym[3].is_none()
                };
                try_combine = non_trivial(ci) && non_trivial(cf);
            }
            #[cfg(feature = "__mode_debug")]
            if std::env::var("HISTDBG").is_ok() {
                std::eprintln!(
                    "ZHIST bin-merge idx={i} first={first} try_combine={} failures={}",
                    u8::from(try_combine),
                    bin_failures[bin_id]
                );
            }
            if try_combine || bin_failures[bin_id] >= MAX_COMBINE_FAILURES {
                cluster_trace::inc_entropy_bin_merges();
                state.merge_pair(first, i, combined_cost, per_type);
                compact.remove(i);
            } else {
                bin_failures[bin_id] += 1;
                idx += 1;
            }
        } else {
            idx += 1;
        }
    }

    if low_effort {
        // Unconditional merges above did not maintain costs; recompute for the
        // survivors before anything (remap) reads them. Matches libwebp's
        // "for low_effort case, update the final cost when everything is
        // merged" loop in HistogramCombineEntropyBin.
        for &i in &compact.order {
            state.costs[i] = compute_histogram_cost_with_parity(&state.histos[i], parity);
        }
    }
    Ok(())
}

/// Phase 2b: Stochastic combining via size-9 priority queue with Lehmer RNG
/// (matching libwebp's HistogramCombineStochastic). Returns true if the greedy
/// phase should run (i.e., active count reached target_size).
fn stochastic_combine_phase(
    state: &mut ClusterState,
    target_size: usize,
    parity: bool,
    compact: &mut Compact,
    stop: &dyn enough::Stop,
) -> Result<bool, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    const HISTO_QUEUE_SIZE: usize = 9;
    let mut histo_queue = HistoQueue::new(HISTO_QUEUE_SIZE);

    // `compact` is libwebp's image_histo array in the order the entropy-bin
    // phase left it; the RNG picks below are positions into it.
    let mut compact_size = compact.len();

    let outer_iters = compact_size;
    let num_tries_no_success = outer_iters / 2;
    let mut tries_with_no_success = 0usize;
    let mut seed: u32 = 1;

    for _iter in 0..outer_iters {
        // libwebp: `image_histo->size >= min_cluster_size` keeps merging AT
        // the target, so the phase ends one below it (42 for target 43 on
        // `weather` m5, where zenwebp stopped at 43).
        if compact_size < 2 || compact_size < target_size {
            break;
        }
        tries_with_no_success += 1;
        if tries_with_no_success >= num_tries_no_success {
            break;
        }
        cluster_trace::inc_stochastic_outer_iters();
        // Each outer iteration samples O(compact_size) pairs — poll per
        // iteration so the O(n²) total stays interruptible.
        stop.check()?;

        // libwebp tightens this threshold INSIDE the sampling loop: every
        // pair that beats the best so far becomes the new bar for the rest
        // of the iteration, so the 9-slot queue only ever fills with pairs
        // better than the running best (#71 — zenwebp kept the bar fixed
        // for the whole iteration and filled the queue with worse pairs).
        let mut best_cost = if histo_queue.queue.is_empty() {
            0i64
        } else {
            histo_queue.queue[0].cost_diff
        };
        let rand_range = (compact_size as u64) * (compact_size as u64 - 1);
        let num_tries = compact_size / 2;

        // Pick random samples (matching libwebp's inner loop)
        let mut pair_evals_this_iter = 0u64;
        for _ in 0..num_tries {
            if compact_size < 2 {
                break;
            }
            // Lehmer RNG
            seed = ((seed as u64 * 48271u64) % 2147483647u64) as u32;
            let tmp = (seed as u64) % rand_range;
            let ci1 = (tmp / (compact_size as u64 - 1)) as usize;
            let mut ci2 = (tmp % (compact_size as u64 - 1)) as usize;
            if ci2 >= ci1 {
                ci2 += 1;
            }

            // HistoQueuePush orders the pair by compact position (idx1 <
            // idx2) and the merge keeps idx1's slot, removing idx2 by
            // swapping the last histogram into it; mirror that ordering so
            // the compaction — and every later RNG-driven pick — matches.
            let (lo, hi) = if ci1 < ci2 { (ci1, ci2) } else { (ci2, ci1) };
            let idx1 = compact.order[lo];
            let idx2 = compact.order[hi];

            pair_evals_this_iter += 1;
            let curr_cost = histo_queue.push(
                &state.histos,
                &state.costs,
                &state.caches,
                idx1,
                idx2,
                best_cost.min(0),
                parity,
            );
            if curr_cost < 0 {
                best_cost = curr_cost;
                if histo_queue.queue.len() >= histo_queue.max_size {
                    break;
                }
            }
        }
        cluster_trace::add_stochastic_pair_evals(pair_evals_this_iter);

        if histo_queue.queue.is_empty() {
            continue;
        }

        // Get the best pair from the queue head and merge using its precomputed costs.
        let best_idx1 = histo_queue.queue[0].idx1;
        let merge_idx2 = histo_queue.queue[0].idx2;
        let combined_cost = histo_queue.queue[0].cost_combo;
        let per_type = histo_queue.queue[0].per_type_costs;
        cluster_trace::inc_stochastic_merges();
        state.merge_pair(best_idx1, merge_idx2, combined_cost, per_type);

        // Remove merge_idx2 from the compact array (swap with last, like
        // HistogramSetRemoveHistogram).
        compact.remove(merge_idx2);
        compact_size = compact.len();

        // Update queue: remove pairs involving the merged indices,
        // re-evaluate pairs that reference either idx, re-order by position.
        update_queue_after_stochastic_merge(
            &mut histo_queue,
            &state.histos,
            &state.costs,
            &state.caches,
            best_idx1,
            merge_idx2,
            parity,
            compact,
        );

        tries_with_no_success = 0;
    }

    Ok(compact_size <= target_size)
}

/// After a stochastic merge, prune/repair the priority queue: drop the pair
/// that was merged, fix dangling references to merge_idx2, and re-evaluate
/// pairs that now touch the accumulator.
#[allow(clippy::too_many_arguments)]
fn update_queue_after_stochastic_merge(
    histo_queue: &mut HistoQueue,
    histos: &[Histogram],
    costs: &[HistogramCosts],
    caches: &[Option<HistoEntropyCache>],
    best_idx1: usize,
    merge_idx2: usize,
    parity: bool,
    compact: &Compact,
) {
    let mut j = 0usize;
    while j < histo_queue.queue.len() {
        let p = &histo_queue.queue[j];
        let is_idx1_best = p.idx1 == best_idx1 || p.idx1 == merge_idx2;
        let is_idx2_best = p.idx2 == best_idx1 || p.idx2 == merge_idx2;

        if is_idx1_best && is_idx2_best {
            // This is the pair we just merged (or a duplicate)
            histo_queue.pop_at(j);
            continue;
        }

        if is_idx1_best || is_idx2_best {
            // Fix index references
            HistoQueue::fix_pair_idx(&mut histo_queue.queue[j], merge_idx2, best_idx1, compact);
            // Re-evaluate cost
            cluster_trace::inc_stochastic_queue_updates();
            if !HistoQueue::update_pair(histos, costs, caches, &mut histo_queue.queue[j], parity) {
                histo_queue.pop_at(j);
                continue;
            }
        }

        // HistoQueueFixPair(image_histo->size, best_idx2, p): the last
        // histogram moved into best_idx2's slot, so re-order by position.
        let q = &mut histo_queue.queue[j];
        let (a, b) = compact.ordered(q.idx1, q.idx2);
        q.idx1 = a;
        q.idx2 = b;
        histo_queue.update_head(j);
        j += 1;
    }
}

/// Phase 3: Greedy combining via O(n^2)-initialized priority queue
/// (matching libwebp's HistogramCombineGreedy). Only runs when the active count
/// is small enough (typically after stochastic has reached target_size).
fn greedy_combine_phase(
    state: &mut ClusterState,
    parity: bool,
    compact: &mut Compact,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let active_n = compact.len();

    let mut histo_queue = HistoQueue::new(active_n * active_n);
    let greedy_init_pairs = (active_n * (active_n - 1)) / 2;
    cluster_trace::add_greedy_initial_pairs(greedy_init_pairs as u64);

    for ai in 0..active_n {
        // The O(n²) pair init is the bulk of this phase's cost.
        if ai & (REFS_TOKEN_STOP_STRIDE - 1) == 0 {
            stop.check()?;
        }
        for aj in (ai + 1)..active_n {
            histo_queue.push_greedy(
                &state.histos,
                &state.costs,
                &state.caches,
                compact.order[ai],
                compact.order[aj],
                parity,
            );
        }
    }

    // Greedily merge the best pair until no beneficial pair remains.
    while !histo_queue.queue.is_empty() {
        stop.check()?;
        let best_idx1 = histo_queue.queue[0].idx1;
        let best_idx2 = histo_queue.queue[0].idx2;
        let combined_cost = histo_queue.queue[0].cost_combo;
        let per_type = histo_queue.queue[0].per_type_costs;
        cluster_trace::inc_greedy_merges();
        state.merge_pair(best_idx1, best_idx2, combined_cost, per_type);
        compact.remove(best_idx2);

        // Remove pairs intersecting the just-combined pair; re-order the
        // survivors by (possibly moved) position.
        let mut j = 0usize;
        while j < histo_queue.queue.len() {
            let p = &histo_queue.queue[j];
            if p.idx1 == best_idx1
                || p.idx2 == best_idx1
                || p.idx1 == best_idx2
                || p.idx2 == best_idx2
            {
                histo_queue.pop_at(j);
            } else {
                let q = &mut histo_queue.queue[j];
                let (a, b) = compact.ordered(q.idx1, q.idx2);
                q.idx1 = a;
                q.idx2 = b;
                histo_queue.update_head(j);
                j += 1;
            }
        }

        // Add new pairs involving the merged accumulator, in compact order.
        let mut new_pairs = 0u64;
        for pos in 0..compact.len() {
            let i = compact.order[pos];
            if i == best_idx1 {
                continue;
            }
            new_pairs += 1;
            let (a, b) = compact.ordered(best_idx1, i);
            histo_queue.push_greedy(&state.histos, &state.costs, &state.caches, a, b, parity);
        }
        cluster_trace::add_greedy_new_pairs(new_pairs);
    }
    Ok(())
}

/// Phase 4+5 (streaming, libwebp bf6d7ec63): Stream `refs` one tile row at a
/// time using a single `histo_xsize`-histogram row buffer, assign each tile to
/// its best cluster in `clusters`, accumulate the final cluster histograms,
/// and compact out any remap-stranded cluster (#72/#78 invariant).
#[allow(clippy::too_many_arguments)]
fn remap_tiles_streaming(
    refs: &BackwardRefs,
    width: usize,
    histo_bits: u8,
    histo_xsize: usize,
    histo_ysize: usize,
    cache_bits: u8,
    clusters: &[Histogram],
    cluster_costs: &[HistogramCosts],
    parity: bool,
    stop: &dyn enough::Stop,
) -> Result<(Vec<Histogram>, Vec<u16>), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let num_tiles = histo_xsize * histo_ysize;
    let out_size = clusters.len();
    debug_assert!(out_size > 1);

    let mut row_histos: Vec<Histogram> = (0..histo_xsize)
        .map(|_| Histogram::new(cache_bits))
        .collect();
    let mut out_histos: Vec<Histogram> =
        (0..out_size).map(|_| Histogram::new(cache_bits)).collect();
    let mut symbols: Vec<u16> = vec![0u16; num_tiles];
    let mut referenced: Vec<bool> = vec![false; out_size];
    let cluster_caches: Option<Vec<HistoEntropyCache>> = if !parity
        && out_size > 1
        && out_size.saturating_mul(HistoEntropyCache::approx_bytes(&clusters[0]))
            <= 32 * 1024 * 1024
    {
        Some(
            clusters
                .iter()
                .map(HistoEntropyCache::from_histogram)
                .collect(),
        )
    } else {
        None
    };

    let remap_total = num_tiles as u64 * out_size as u64;
    cluster_trace::add_remap_evals(remap_total);

    let tokens = &refs.tokens;
    let mut tok_idx = 0usize;
    let mut x = 0usize;
    let mut y = 0usize;

    for ty in 0..histo_ysize {
        stop.check()?;
        let y_end = (ty + 1) << histo_bits;
        if tok_idx >= tokens.len() || y >= y_end {
            for tx in 0..histo_xsize {
                let i = ty * histo_xsize + tx;
                debug_assert!(i > 0);
                symbols[i] = symbols[i - 1];
            }
            continue;
        }
        for h in row_histos.iter_mut() {
            h.clear();
        }
        while tok_idx < tokens.len() && y < y_end {
            while tok_idx < tokens.len() && x < width {
                let h = &mut row_histos[x >> histo_bits];
                match tokens[tok_idx] {
                    PixOrCopy::Literal(argb) => {
                        h.add_literal(argb);
                        x += 1;
                    }
                    PixOrCopy::CacheIdx(idx) => {
                        h.add_cache_idx(idx);
                        x += 1;
                    }
                    PixOrCopy::Copy { len, dist } => {
                        h.add_copy(len, dist);
                        x += len as usize;
                    }
                }
                tok_idx += 1;
            }
            while x >= width {
                x -= width;
                y += 1;
            }
        }
        for (tx, h) in row_histos.iter().enumerate() {
            let i = ty * histo_xsize + tx;
            let tile_cost = compute_histogram_cost_with_parity(h, parity);
            if !tile_cost.is_used.iter().any(|&u| u) {
                debug_assert!(i > 0);
                symbols[i] = symbols[i - 1];
                continue;
            }
            let tile_cache = cluster_caches
                .as_ref()
                .map(|_| HistoEntropyCache::from_histogram(h));
            let mut best_k = 0usize;
            let mut best_bits = i64::MAX;
            for k in 0..out_size {
                let cost_threshold = if best_bits == i64::MAX {
                    u64::MAX
                } else {
                    let thresh = cluster_costs[k].total as i64 + best_bits;
                    if thresh <= 0 {
                        continue;
                    }
                    thresh as u64
                };
                let combined =
                    if let (Some(cc), Some(tc)) = (cluster_caches.as_ref(), tile_cache.as_ref()) {
                        get_combined_histogram_cost_cached(
                            &clusters[k],
                            &cluster_costs[k],
                            &cc[k],
                            h,
                            &tile_cost,
                            tc,
                            cost_threshold,
                        )
                    } else {
                        get_combined_histogram_cost_with_parity(
                            &clusters[k],
                            &cluster_costs[k],
                            h,
                            &tile_cost,
                            cost_threshold,
                            parity,
                        )
                    };
                if let Some(combined_cost) = combined {
                    let cost = combined_cost as i64 - cluster_costs[k].total as i64;
                    if cost < best_bits {
                        best_bits = cost;
                        best_k = k;
                    }
                }
            }
            symbols[i] = best_k as u16;
            referenced[best_k] = true;
            out_histos[best_k].add(h);
        }
    }
    debug_assert_eq!(tok_idx, tokens.len());

    // Compact out any cluster that received zero tiles during remap (#72/#78).
    if referenced.iter().all(|&r| r) {
        return Ok((out_histos, symbols));
    }
    let mut old_to_new: Vec<u16> = vec![0; out_size];
    let mut final_histos = Vec::with_capacity(out_size);
    for (k, (is_ref, histo)) in referenced.into_iter().zip(out_histos).enumerate() {
        if is_ref {
            old_to_new[k] = final_histos.len() as u16;
            final_histos.push(histo);
        }
    }
    for s in symbols.iter_mut() {
        *s = old_to_new[*s as usize];
    }
    Ok((final_histos, symbols))
}

/// Phase 5 helper kept for unit tests verifying dense compaction of stranded clusters.
#[cfg(test)]
fn build_final_histograms(
    tile_histos: &[Histogram],
    mapping: &[usize],
    active_indices: &[usize],
    cache_bits: u8,
) -> (Vec<Histogram>, Vec<u16>) {
    let n = tile_histos.len();
    let mut referenced: Vec<bool> = vec![false; n];
    for tile_idx in 0..n {
        referenced[mapping[tile_idx]] = true;
    }
    let mut cluster_to_final: Vec<Option<u16>> = vec![None; n];
    let mut num_final: u16 = 0;
    for &cluster_idx in active_indices.iter() {
        if referenced[cluster_idx] {
            cluster_to_final[cluster_idx] = Some(num_final);
            num_final += 1;
        }
    }
    let mut final_histos: Vec<Histogram> =
        (0..num_final).map(|_| Histogram::new(cache_bits)).collect();
    let mut symbols: Vec<u16> = Vec::with_capacity(n);
    for tile_idx in 0..n {
        let cluster = mapping[tile_idx];
        let final_idx = cluster_to_final[cluster]
            .expect("VP8L: tile maps to a cluster with no final histogram (#72 invariant)");
        symbols.push(final_idx);
        final_histos[final_idx as usize].add(&tile_histos[tile_idx]);
    }
    (final_histos, symbols)
}

/// Run clustering phases (entropy bin + stochastic + greedy + k->1 collapse)
/// on `tile_histos`, taking ownership to avoid duplicating the full tile set.
/// Returns the surviving clusters and their costs (before streaming remap).
fn run_clustering_phases(
    tile_histos: Vec<Histogram>,
    quality: u8,
    low_effort: bool,
    parity: bool,
    stop: &dyn enough::Stop,
) -> Result<(Vec<Histogram>, Vec<HistogramCosts>), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let n = tile_histos.len();
    cluster_trace::inc_cluster_calls();
    cluster_trace::add_initial_histograms(n as u64);

    if n <= 1 {
        let costs = tile_histos
            .iter()
            .map(|h| compute_histogram_cost_with_parity(h, parity))
            .collect();
        return Ok((tile_histos, costs));
    }

    let low_effort_bin_only = low_effort && quality < 100 && n > NUM_PARTITIONS * 2;
    let mut state = ClusterState::from_tiles(tile_histos, low_effort_bin_only, parity);
    let mut compact = Compact::new(&state.active);

    // Phase 1+2: Entropy binning + bin-internal merging.
    let bin_ids = compute_entropy_bins(&state, low_effort);
    let num_active = state.count_active();
    zhist_phase(
        "copy",
        num_active,
        format_args!("raw={n} quality={quality}"),
    );
    let num_bins = if low_effort { NUM_PARTITIONS } else { BIN_SIZE }.min(num_active);
    let entropy_combine = num_active > num_bins * 2 && quality < 100;
    if low_effort_bin_only && !entropy_combine {
        // Rare case: raw tile count > 2*NUM_PARTITIONS, but enough empty tiles
        // dropped `num_active` below the binning threshold so stochastic/greedy
        // will run and need full 5-channel costs.
        for &i in &compact.order {
            state.costs[i] = compute_histogram_cost_with_parity(&state.histos[i], parity);
        }
    }
    if entropy_combine {
        entropy_bin_combine_phase(
            &mut state,
            quality,
            &bin_ids,
            low_effort,
            parity,
            &mut compact,
            &stop,
        )?;
        zhist_phase(
            "bin",
            state.count_active(),
            format_args!("factor={}", combine_cost_factor(n, quality)),
        );
    }

    if !low_effort || !entropy_combine {
        let target_size = stochastic_target_size(quality);
        let num_active_pre_stochastic = state.count_active();
        cluster_trace::set_post_entropy_bin_count(num_active_pre_stochastic as u64);

        state.ensure_caches(&compact, parity);

        let do_greedy = if num_active_pre_stochastic > target_size {
            stochastic_combine_phase(&mut state, target_size, parity, &mut compact, &stop)?
        } else {
            true
        };
        zhist_phase(
            "stochastic",
            state.count_active(),
            format_args!("target={target_size} do_greedy={}", u8::from(do_greedy)),
        );

        cluster_trace::set_post_stochastic_count(state.count_active() as u64);
        if do_greedy && state.count_active() > 1 {
            greedy_combine_phase(&mut state, parity, &mut compact, &stop)?;
            zhist_phase("greedy", state.count_active(), format_args!(""));
        }
    } else {
        cluster_trace::set_post_entropy_bin_count(state.count_active() as u64);
        cluster_trace::set_post_stochastic_count(state.count_active() as u64);
    }

    // Account for histogram_image sub-stream overhead on 2..=MAX_HISTO_GREEDY
    // clusters (libwebp c0eab7b9f + 8764adbde). Merging to 1 omits the
    // histogram_image header (~33 bits for k=2, ~48+3*k for k>=3, plus ~0.25
    // bits/tile) and skips HistogramRemapStreaming().
    let k = compact.len();
    if !parity && (2..=MAX_HISTO_GREEDY).contains(&k) {
        let himg_overhead =
            (((if k == 2 { 33 } else { 48 + 3 * k }) + n / 4) as u64) << LOG_2_PRECISION_BITS;
        if k == 2 {
            let i0 = compact.order[0];
            let i1 = compact.order[1];
            let thresh = state.costs[i0]
                .total
                .saturating_add(state.costs[i1].total)
                .saturating_add(himg_overhead);
            if let Some((combined_cost, per_type)) = get_combined_histogram_cost_with_detail(
                &state.histos[i0],
                &state.costs[i0],
                &state.histos[i1],
                &state.costs[i1],
                thresh,
                false,
            ) {
                state.merge_pair(i0, i1, combined_cost, per_type);
                compact.remove(i1);
            }
        } else {
            let mut merged = state.histos[compact.order[0]].clone();
            let mut sum_cost = state.costs[compact.order[0]].total;
            for &idx in &compact.order[1..] {
                sum_cost += state.costs[idx].total;
                merged.add(&state.histos[idx]);
            }
            let merged_costs = compute_histogram_cost_with_parity(&merged, false);
            if merged_costs.total < sum_cost.saturating_add(himg_overhead) {
                return Ok((vec![merged], vec![merged_costs]));
            }
        }
    }

    // Extract surviving clusters in compact order, moving histograms out so
    // the full tile set is freed before remapping.
    debug_assert_eq!(compact.len(), state.count_active());
    cluster_trace::set_post_greedy_count(compact.len() as u64);
    let mut clusters = Vec::with_capacity(compact.len());
    let mut cluster_costs = Vec::with_capacity(compact.len());
    let mut dummy = Histogram::new(0);
    for &idx in &compact.order {
        clusters.push(core::mem::replace(&mut state.histos[idx], dummy));
        dummy = Histogram::new(0);
        cluster_costs.push(core::mem::take(&mut state.costs[idx]));
    }
    Ok((clusters, cluster_costs))
}

#[inline]
fn div_round_i64(num: i64, den: i64) -> i64 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        (num - den / 2) / den
    }
}

#[inline]
fn div_round_u64(num: u64, den: u64) -> u64 {
    (num + den / 2) / den
}

/// Build meta-Huffman info from backward references.
/// Returns info for spatially-varying Huffman codes.
#[allow(clippy::too_many_arguments)]
pub fn build_meta_huffman(
    refs: &BackwardRefs,
    width: usize,
    height: usize,
    histo_bits: u8,
    cache_bits: u8,
    quality: u8,
    low_effort: bool,
    parity: bool,
    stop: &dyn enough::Stop,
) -> Result<MetaHuffmanInfo, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let histo_bits = histo_bits.clamp(MIN_HUFFMAN_BITS, MAX_HUFFMAN_BITS);
    let histo_xsize = subsample_size(width as u32, histo_bits) as usize;
    let histo_ysize = subsample_size(height as u32, histo_bits) as usize;
    let num_tiles = histo_xsize * histo_ysize;
    #[cfg(feature = "std")]
    if std::env::var("ZENWEBP_TRACE").is_ok() {
        eprintln!(
            "[build_meta_huffman] {}x{} histo_bits={} tiles={}x{}={} cache_bits={} quality={}",
            width, height, histo_bits, histo_xsize, histo_ysize, num_tiles, cache_bits, quality
        );
    }

    // Build per-tile histograms directly, moving ownership into clustering
    // (no duplicate orig_histo copy, libwebp bf6d7ec63).
    let tile_histos = build_tile_histograms(refs, width, height, histo_bits, cache_bits, &stop)?;
    let (clusters, cluster_costs) =
        run_clustering_phases(tile_histos, quality, low_effort, parity, &stop)?;

    let (histograms, symbols) = if clusters.len() <= 1 {
        (clusters, vec![0u16; num_tiles])
    } else {
        remap_tiles_streaming(
            refs,
            width,
            histo_bits,
            histo_xsize,
            histo_ysize,
            cache_bits,
            &clusters,
            &cluster_costs,
            parity,
            &stop,
        )?
    };
    zhist_phase("remap", histograms.len(), format_args!(""));

    Ok(MetaHuffmanInfo {
        histo_bits,
        num_histograms: histograms.len(),
        histogram_symbols: symbols,
        histograms,
        image_width: width,
        image_height: height,
    })
}

/// Build a single-histogram MetaHuffmanInfo (no spatial variation).
/// Assumes distances in refs are already plane codes (from apply_2d_locality).
pub fn build_single_histogram(
    refs: &BackwardRefs,
    cache_bits: u8,
    stop: &dyn enough::Stop,
) -> Result<MetaHuffmanInfo, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let histogram = Histogram::from_refs(refs, cache_bits, &stop)?;

    Ok(MetaHuffmanInfo {
        histo_bits: 0,
        num_histograms: 1,
        histogram_symbols: Vec::new(),
        histograms: vec![histogram],
        image_width: 0,
        image_height: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::super::types::make_argb;
    use super::*;

    #[test]
    fn test_single_histogram() {
        let mut refs = BackwardRefs::new();
        refs.push(PixOrCopy::literal(make_argb(255, 128, 64, 32)));
        refs.push(PixOrCopy::literal(make_argb(255, 128, 64, 32)));
        let info = build_single_histogram(&refs, 0, &enough::Unstoppable).unwrap();
        assert_eq!(info.num_histograms, 1);
        assert!(info.histogram_symbols.is_empty());
    }

    #[test]
    fn test_build_tile_histograms() {
        // 4x4 image with bits=2 → tile size 4x4, so 1 tile
        let mut refs = BackwardRefs::new();
        for _ in 0..16 {
            refs.push(PixOrCopy::literal(make_argb(255, 128, 64, 32)));
        }
        let histos = build_tile_histograms(&refs, 4, 4, 2, 0, &enough::Unstoppable).unwrap();
        assert_eq!(histos.len(), 1); // 4/4 = 1 tile for bits=2
    }

    #[test]
    fn test_cluster_identical() {
        // Two identical histograms should merge into one
        let mut h1 = Histogram::new(0);
        let mut h2 = Histogram::new(0);
        for _ in 0..100 {
            h1.add_literal(make_argb(255, 128, 64, 32));
            h2.add_literal(make_argb(255, 128, 64, 32));
        }
        let (groups, _) =
            run_clustering_phases(vec![h1, h2], 75, false, false, &enough::Unstoppable).unwrap();
        assert_eq!(groups.len(), 1);
    }

    /// Phase 5 must emit a final histogram only for clusters the remap actually
    /// references. An *active* cluster that the remap stranded with zero mapped
    /// tiles must NOT get a slot: the decoder sizes its Huffman group list from
    /// the entropy image's max symbol (max+1), so an extra trailing tree group
    /// is parsed as pixel data and shifts the rest of the bitstream — a
    /// valid-but-wrong stream that decoders accept while returning garbage.
    /// Shipped broken in 0.4.4 at default settings (issue #72).
    #[test]
    fn final_histograms_skip_stranded_cluster() {
        // 4 tiles, but the mapping only ever references clusters 0 and 2.
        // Cluster 1 is active-but-stranded (zero tiles mapped to it).
        let mut tile_histos = Vec::new();
        for i in 0..4u32 {
            let mut h = Histogram::new(0);
            h.add_literal(make_argb(255, 10 * i as u8, 64, 32));
            tile_histos.push(h);
        }
        let mapping = vec![0usize, 0, 2, 2];
        let active_indices = vec![0usize, 1, 2];

        let (final_histos, symbols) =
            build_final_histograms(&tile_histos, &mapping, &active_indices, 0);

        // Only the two referenced clusters get a tree group — not three.
        assert_eq!(
            final_histos.len(),
            2,
            "stranded active cluster must not get a final histogram (#72)"
        );
        // Symbols must be densely renumbered into [0, num_final).
        assert_eq!(symbols, vec![0u16, 0, 1, 1], "symbols must be dense (#72)");
        // The decoder derives group count from max symbol + 1; it must match
        // exactly the number of trees we write, or the bitstream shifts.
        let max_symbol = symbols.iter().copied().max().unwrap();
        assert_eq!(
            usize::from(max_symbol) + 1,
            final_histos.len(),
            "decoder-derived group count (max symbol + 1) must equal tree count (#72)"
        );
    }

    /// Every tile's histogram must land in its cluster's final slot — the
    /// compaction renumbers, it must not drop or misroute counts.
    #[test]
    fn final_histograms_preserve_tile_counts_across_compaction() {
        let mut tile_histos = Vec::new();
        for _ in 0..4u32 {
            let mut h = Histogram::new(0);
            for _ in 0..5 {
                h.add_literal(make_argb(255, 128, 64, 32));
            }
            tile_histos.push(h);
        }
        // Clusters 1 and 3 stranded; only 0 and 2 referenced.
        let mapping = vec![0usize, 2, 0, 2];
        let active_indices = vec![0usize, 1, 2, 3];

        let (final_histos, symbols) =
            build_final_histograms(&tile_histos, &mapping, &active_indices, 0);

        assert_eq!(final_histos.len(), 2, "two referenced clusters (#72)");
        assert_eq!(symbols, vec![0u16, 1, 0, 1], "dense renumbering (#72)");
        // Each final histogram absorbed exactly the tiles routed to it.
        for (i, h) in final_histos.iter().enumerate() {
            let mut expected = Histogram::new(0);
            for (t, tile) in tile_histos.iter().enumerate() {
                if usize::from(symbols[t]) == i {
                    expected.add(tile);
                }
            }
            assert_eq!(
                h.literal, expected.literal,
                "final histogram {i}: literal counts must equal the sum of its mapped tiles (#72)"
            );
            assert_eq!(h.red, expected.red, "final histogram {i}: red counts (#72)");
            assert_eq!(
                h.blue, expected.blue,
                "final histogram {i}: blue counts (#72)"
            );
            assert_eq!(
                h.alpha, expected.alpha,
                "final histogram {i}: alpha counts (#72)"
            );
        }
    }
}

#[cfg(test)]
mod histo_bits_range_tests {
    use super::super::types::make_argb;
    use super::*;

    /// `build_meta_huffman` used to re-clamp `histo_bits` to 8, silently
    /// undoing the caller's `MAX_HUFF_IMAGE_SIZE`-driven choice of 9 (the
    /// VP8L maximum, 3 bits + 2). The returned info must carry the
    /// requested 9 (#78-D).
    #[test]
    fn histo_bits_9_is_preserved() {
        let mut refs = BackwardRefs::new();
        for i in 0..64u32 {
            refs.push(PixOrCopy::literal(make_argb(255, i as u8, 0, 0)));
        }
        let info =
            build_meta_huffman(&refs, 8, 8, 9, 0, 75, false, false, &enough::Unstoppable).unwrap();
        assert_eq!(info.histo_bits, 9);
        // And the range is still clamped at both ends.
        let info =
            build_meta_huffman(&refs, 8, 8, 12, 0, 75, false, false, &enough::Unstoppable).unwrap();
        assert_eq!(info.histo_bits, MAX_HUFFMAN_BITS);
        let info =
            build_meta_huffman(&refs, 8, 8, 0, 0, 75, false, false, &enough::Unstoppable).unwrap();
        assert_eq!(info.histo_bits, MIN_HUFFMAN_BITS);
    }
}
