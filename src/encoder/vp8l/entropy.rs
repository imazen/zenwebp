//! Entropy calculation for VP8L encoding.
//!
//! Matches libwebp's PopulationCost/BitsEntropyRefine approach
//! for accurate histogram cost estimation used in clustering.

use super::histogram::Histogram;
use archmage::prelude::*;

#[cfg(target_arch = "aarch64")]
use archmage::intrinsics::aarch64 as simd_mem;
#[cfg(target_arch = "x86")]
use archmage::intrinsics::x86 as simd_mem;
#[cfg(target_arch = "x86_64")]
use archmage::intrinsics::x86_64 as simd_mem;

// === Instrumentation counters for tracing call counts ===
#[cfg(feature = "__mode_debug")]
mod trace {
    use core::sync::atomic::{AtomicU64, Ordering};

    static GET_COMBINED_HISTOGRAM_COST_CALLS: AtomicU64 = AtomicU64::new(0);
    static GET_COMBINED_COST_FOR_TYPE_CALLS: AtomicU64 = AtomicU64::new(0);
    static COMBINED_ENTROPY_CALLS: AtomicU64 = AtomicU64::new(0);
    static COMBINED_ENTROPY_ELEMENTS: AtomicU64 = AtomicU64::new(0);
    static POPULATION_COST_CALLS: AtomicU64 = AtomicU64::new(0);
    static COMPUTE_HISTOGRAM_COST_CALLS: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn inc_get_combined_histogram_cost() {
        GET_COMBINED_HISTOGRAM_COST_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_get_combined_cost_for_type() {
        GET_COMBINED_COST_FOR_TYPE_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_combined_entropy(elements: u64) {
        COMBINED_ENTROPY_CALLS.fetch_add(1, Ordering::Relaxed);
        COMBINED_ENTROPY_ELEMENTS.fetch_add(elements, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_population_cost() {
        POPULATION_COST_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    #[inline]
    pub fn inc_compute_histogram_cost() {
        COMPUTE_HISTOGRAM_COST_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    pub fn print_and_reset() {
        eprintln!("=== Entropy Call Stats ===");
        eprintln!(
            "get_combined_histogram_cost: {}",
            GET_COMBINED_HISTOGRAM_COST_CALLS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "get_combined_cost_for_type: {}",
            GET_COMBINED_COST_FOR_TYPE_CALLS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "combined_entropy (full calc): {}",
            COMBINED_ENTROPY_CALLS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "combined_entropy total elements: {}",
            COMBINED_ENTROPY_ELEMENTS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "population_cost: {}",
            POPULATION_COST_CALLS.swap(0, Ordering::Relaxed)
        );
        eprintln!(
            "compute_histogram_cost: {}",
            COMPUTE_HISTOGRAM_COST_CALLS.swap(0, Ordering::Relaxed)
        );
    }
}

#[cfg(not(feature = "__mode_debug"))]
mod trace {
    #[inline]
    pub fn inc_get_combined_histogram_cost() {}
    #[inline]
    pub fn inc_get_combined_cost_for_type() {}
    #[inline]
    pub fn inc_combined_entropy(_elements: u64) {}
    #[inline]
    pub fn inc_population_cost() {}
    #[inline]
    pub fn inc_compute_histogram_cost() {}
    pub fn print_and_reset() {}
}

/// Fixed-point precision for entropy calculations (matching libwebp).
pub(super) const LOG_2_PRECISION_BITS: u32 = 23;

/// Constants matching libwebp's lossless_common.h.
const LOG_2_RECIPROCAL_FIXED: u64 = 12102203;
const APPROX_LOG_WITH_CORRECTION_MAX: u32 = 65536;

/// Precomputed v * log2(v) * (1 << 23) for v in 0..256 (from libwebp kSLog2Table).
#[rustfmt::skip]
const K_SLOG2_TABLE: [u64; 256] = [
    0, 0, 16777216, 39886887, 67108864, 97388723, 130105423, 164848600,
    201326592, 239321324, 278663526, 319217973, 360874141, 403539997,
    447137711, 491600606, 536870912, 582898099, 629637592, 677049776,
    725099212, 773754010, 822985323, 872766924, 923074875, 973887230,
    1025183802, 1076945958, 1129156447, 1181799249, 1234859451, 1288323135,
    1342177280, 1396409681, 1451008871, 1505964059, 1561265072, 1616902301,
    1672866655, 1729149526, 1785742744, 1842638548, 1899829557, 1957308741,
    2015069397, 2073105127, 2131409817, 2189977618, 2248802933, 2307880396,
    2367204859, 2426771383, 2486575220, 2546611805, 2606876748, 2667365819,
    2728074942, 2789000187, 2850137762, 2911484006, 2973035382, 3034788471,
    3096739966, 3158886666, 3221225472, 3283753383, 3346467489, 3409364969,
    3472443085, 3535699182, 3599130679, 3662735070, 3726509920, 3790452862,
    3854561593, 3918833872, 3983267519, 4047860410, 4112610476, 4177515704,
    4242574127, 4307783833, 4373142952, 4438649662, 4504302186, 4570098787,
    4636037770, 4702117480, 4768336298, 4834692645, 4901184974, 4967811774,
    5034571569, 5101462912, 5168484389, 5235634615, 5302912235, 5370315922,
    5437844376, 5505496324, 5573270518, 5641165737, 5709180782, 5777314477,
    5845565671, 5913933235, 5982416059, 6051013057, 6119723161, 6188545324,
    6257478518, 6326521733, 6395673979, 6464934282, 6534301685, 6603775250,
    6673354052, 6743037185, 6812823756, 6882712890, 6952703725, 7022795412,
    7092987118, 7163278025, 7233667324, 7304154222, 7374737939, 7445417707,
    7516192768, 7587062379, 7658025806, 7729082328, 7800231234, 7871471825,
    7942803410, 8014225311, 8085736859, 8157337394, 8229026267, 8300802839,
    8372666477, 8444616560, 8516652476, 8588773618, 8660979393, 8733269211,
    8805642493, 8878098667, 8950637170, 9023257446, 9095958945, 9168741125,
    9241603454, 9314545403, 9387566451, 9460666086, 9533843800, 9607099093,
    9680431471, 9753840445, 9827325535, 9900886263, 9974522161, 10048232765,
    10122017615, 10195876260, 10269808253, 10343813150, 10417890516,
    10492039919, 10566260934, 10640553138, 10714916116, 10789349456,
    10863852751, 10938425600, 11013067604, 11087778372, 11162557513,
    11237404645, 11312319387, 11387301364, 11462350205, 11537465541,
    11612647010, 11687894253, 11763206912, 11838584638, 11914027082,
    11989533899, 12065104750, 12140739296, 12216437206, 12292198148,
    12368021795, 12443907826, 12519855920, 12595865759, 12671937032,
    12748069427, 12824262637, 12900516358, 12976830290, 13053204134,
    13129637595, 13206130381, 13282682202, 13359292772, 13435961806,
    13512689025, 13589474149, 13666316903, 13743217014, 13820174211,
    13897188225, 13974258793, 14051385649, 14128568535, 14205807192,
    14283101363, 14360450796, 14437855239, 14515314443, 14592828162,
    14670396151, 14748018167, 14825693972, 14903423326, 14981205995,
    15059041743, 15136930339, 15214871554, 15292865160, 15370910930,
    15449008641, 15527158071, 15605359001, 15683611210, 15761914485,
    15840268608, 15918673369, 15997128556, 16075633960, 16154189373,
    16232794589, 16311449405, 16390153617, 16468907026, 16547709431,
    16626560636, 16705460444, 16784408661, 16863405094, 16942449552,
    17021541845, 17100681785,
];

/// Precomputed log2(v) * (1 << 23) for v in 0..256 (from libwebp kLog2Table).
#[rustfmt::skip]
const K_LOG2_TABLE: [u32; 256] = [
    0, 0, 8388608, 13295629, 16777216, 19477745, 21684237, 23549800,
    25165824, 26591258, 27866353, 29019816, 30072845, 31041538, 31938408,
    32773374, 33554432, 34288123, 34979866, 35634199, 36254961, 36845429,
    37408424, 37946388, 38461453, 38955489, 39430146, 39886887, 40327016,
    40751698, 41161982, 41558811, 41943040, 42315445, 42676731, 43027545,
    43368474, 43700062, 44022807, 44337167, 44643569, 44942404, 45234037,
    45518808, 45797032, 46069003, 46334996, 46595268, 46850061, 47099600,
    47344097, 47583753, 47818754, 48049279, 48275495, 48497560, 48715624,
    48929828, 49140306, 49347187, 49550590, 49750631, 49947419, 50141058,
    50331648, 50519283, 50704053, 50886044, 51065339, 51242017, 51416153,
    51587818, 51757082, 51924012, 52088670, 52251118, 52411415, 52569616,
    52725775, 52879946, 53032177, 53182516, 53331012, 53477707, 53622645,
    53765868, 53907416, 54047327, 54185640, 54322389, 54457611, 54591338,
    54723604, 54854440, 54983876, 55111943, 55238669, 55364082, 55488208,
    55611074, 55732705, 55853126, 55972361, 56090432, 56207362, 56323174,
    56437887, 56551524, 56664103, 56775645, 56886168, 56995691, 57104232,
    57211808, 57318436, 57424133, 57528914, 57632796, 57735795, 57837923,
    57939198, 58039632, 58139239, 58238033, 58336027, 58433234, 58529666,
    58625336, 58720256, 58814437, 58907891, 59000628, 59092661, 59183999,
    59274652, 59364632, 59453947, 59542609, 59630625, 59718006, 59804761,
    59890898, 59976426, 60061354, 60145690, 60229443, 60312620, 60395229,
    60477278, 60558775, 60639726, 60720140, 60800023, 60879382, 60958224,
    61036555, 61114383, 61191714, 61268554, 61344908, 61420785, 61496188,
    61571124, 61645600, 61719620, 61793189, 61866315, 61939001, 62011253,
    62083076, 62154476, 62225457, 62296024, 62366182, 62435935, 62505289,
    62574248, 62642816, 62710997, 62778797, 62846219, 62913267, 62979946,
    63046260, 63112212, 63177807, 63243048, 63307939, 63372484, 63436687,
    63500551, 63564080, 63627277, 63690146, 63752690, 63814912, 63876816,
    63938405, 63999682, 64060650, 64121313, 64181673, 64241734, 64301498,
    64360969, 64420148, 64479040, 64537646, 64595970, 64654014, 64711782,
    64769274, 64826495, 64883447, 64940132, 64996553, 65052711, 65108611,
    65164253, 65219641, 65274776, 65329662, 65384299, 65438691, 65492840,
    65546747, 65600416, 65653847, 65707044, 65760008, 65812741, 65865245,
    65917522, 65969575, 66021404, 66073013, 66124403, 66175575, 66226531,
    66277275, 66327806, 66378127, 66428240, 66478146, 66527847, 66577345,
    66626641, 66675737, 66724635, 66773336, 66821842, 66870154, 66918274,
    66966204, 67013944, 67061497,
];

/// Compute v * log2(v) in fixed-point (matching libwebp's VP8LFastSLog2).
/// 256-entry LUT for v < 256, CLZ + kLog2Table for v >= 256. No log() calls.
#[inline]
fn fast_slog2(v: u32) -> u64 {
    if v < 256 {
        return K_SLOG2_TABLE[v as usize];
    }
    fast_slog2_slow(v)
}

/// Public wrapper for `fast_slog2` for use by other VP8L modules.
#[inline]
pub(super) fn fast_slog2_public(v: u32) -> u64 {
    fast_slog2(v)
}

/// Extended range SLog2 for v >= 256 (matches libwebp's FastSLog2Slow_C).
/// Uses bit-shifting + table lookup + linear correction — no log() calls
/// for v < 65536 (covers virtually all histogram entries).
#[inline]
fn fast_slog2_slow(v: u32) -> u64 {
    if v < APPROX_LOG_WITH_CORRECTION_MAX {
        let orig_v = v as u64;
        // Find how many bits to shift down to get v into 0..255 range
        let log_cnt = (31 - v.leading_zeros()) as u64 - 7;
        let y = 1u64 << log_cnt;
        let shifted = (v >> log_cnt as u32) as usize; // always in 128..=255
        // Linear correction: log2(1 + d) ≈ d / ln(2)
        let correction = LOG_2_RECIPROCAL_FIXED * (orig_v & (y - 1));
        orig_v * (K_LOG2_TABLE[shifted & 0xff] as u64 + (log_cnt << LOG_2_PRECISION_BITS))
            + correction
    } else {
        // Fallback for very large values (rare in practice)
        let vf = v as f64;
        (vf * libm::log2(vf) * (1u64 << LOG_2_PRECISION_BITS) as f64 + 0.5) as u64
    }
}

/// Lookup table for Huffman header bits emitted for a contiguous run of `gap`
/// zero code lengths (codes 0, 17, or 18 in VP8L compressed Huffman trees).
/// Matches libwebp `kVP8LZeroGapBits` (8764adbde):
/// gap == 0 -> 0, 1 -> 2, 2 -> 4, 3..=10 -> 6, 11..=138 -> 10.
const K_ZERO_GAP_BITS: [u8; 139] = {
    let mut t = [10u8; 139];
    t[0] = 0;
    t[1] = 2;
    t[2] = 4;
    let mut i = 3;
    while i <= 10 {
        t[i] = 6;
        i += 1;
    }
    t
};

#[inline(always)]
fn zero_gap_header_bits(gap: u32) -> u32 {
    if gap <= 138 {
        K_ZERO_GAP_BITS[gap as usize] as u32
    } else {
        10 * ((gap + 137) / 138)
    }
}

/// Legacy RLE streak statistics (libwebp <= 1.6.0 `VP8LStreaks`), retained
/// solely for `StrictLibwebpParity` ALPH byte-exactness against libwebp 1.6.
#[derive(Debug, Default, Clone)]
struct Streaks {
    counts: [u32; 2],
    streaks: [[u32; 2]; 2],
}

/// Bit entropy result matching libwebp's VP8LBitEntropy.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct BitEntropy {
    entropy: u64,
    sum: u32,
    nonzeros: u32,
    max_val: u32,
    nonzero_code: u16,
}

/// Accumulator for zero-gap Huffman header bits and bit entropy
/// (matching libwebp `VP8L_VISIT_NONZERO`, 8764adbde).
struct EntropyAcc {
    prev_nz: isize,
    zbits: u32,
    sum: u32,
    nonzeros: u32,
    max_val: u32,
    nonzero_code: u16,
    entropy: u64,
}

impl EntropyAcc {
    #[inline(always)]
    fn new() -> Self {
        Self {
            prev_nz: -1,
            zbits: 0,
            sum: 0,
            nonzeros: 0,
            max_val: 0,
            nonzero_code: 0,
            entropy: 0,
        }
    }

    #[inline(always)]
    fn visit(&mut self, idx: usize, val: u32) {
        let gap = (idx as isize - self.prev_nz - 1) as u32;
        if gap != 0 {
            self.zbits += zero_gap_header_bits(gap);
        }
        self.prev_nz = idx as isize;
        self.sum += val;
        self.nonzeros += 1;
        self.nonzero_code = idx as u16;
        self.entropy += fast_slog2(val);
        if self.max_val < val {
            self.max_val = val;
        }
    }

    #[inline(always)]
    fn visit_dense_8(&mut self, base: usize, vals: [u32; 8]) {
        let gap = (base as isize - self.prev_nz - 1) as u32;
        if gap != 0 {
            self.zbits += zero_gap_header_bits(gap);
        }
        self.prev_nz = (base + 7) as isize;
        self.nonzeros += 8;
        self.nonzero_code = (base + 7) as u16;
        let mut s = self.sum;
        let mut mv = self.max_val;
        let mut ent = self.entropy;
        for v in vals {
            s += v;
            if mv < v {
                mv = v;
            }
            ent += fast_slog2(v);
        }
        self.sum = s;
        self.max_val = mv;
        self.entropy = ent;
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[inline(always)]
    fn visit_dense_16(&mut self, base: usize, vals: [u32; 16]) {
        let gap = (base as isize - self.prev_nz - 1) as u32;
        if gap != 0 {
            self.zbits += zero_gap_header_bits(gap);
        }
        self.prev_nz = (base + 15) as isize;
        self.nonzeros += 16;
        self.nonzero_code = (base + 15) as u16;
        let mut s = self.sum;
        let mut mv = self.max_val;
        let mut ent = self.entropy;
        for v in vals {
            s += v;
            if mv < v {
                mv = v;
            }
            ent += fast_slog2(v);
        }
        self.sum = s;
        self.max_val = mv;
        self.entropy = ent;
    }

    #[inline(always)]
    fn finish(self) -> (BitEntropy, u32) {
        (
            BitEntropy {
                entropy: fast_slog2(self.sum).saturating_sub(self.entropy),
                sum: self.sum,
                nonzeros: self.nonzeros,
                max_val: self.max_val,
                nonzero_code: self.nonzero_code,
            },
            self.zbits,
        )
    }
}

/// Calculate bit entropy and zero-gap Huffman header bits for a single
/// distribution, using SIMD zero-skipping (matching libwebp 8764adbde).
fn get_entropy_unrefined(x: &[u32]) -> (BitEntropy, u32) {
    incant!(
        get_entropy_unrefined_impl(x),
        [v4, v3, v1, neon, wasm128, scalar]
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn get_entropy_unrefined_impl_v4(_token: X64V4Token, x: &[u32]) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = _mm512_setzero_si512();
    let (chunks, rem) = x.as_chunks::<16>();
    let mut i = 0usize;
    for chunk in chunks {
        let vx = simd_mem::_mm512_loadu_si512(chunk);
        let mut mask = _mm512_cmpneq_epi32_mask(vx, zero) as u32;
        if mask == 0xffff {
            acc.visit_dense_16(i, *chunk);
        } else {
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                acc.visit(i + k, chunk[k]);
                mask &= mask - 1;
            }
        }
        i += 16;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v != 0 {
            acc.visit(i + k, v);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn get_entropy_unrefined_impl_v3(_token: X64V3Token, x: &[u32]) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = _mm256_setzero_si256();
    let (chunks, rem) = x.as_chunks::<8>();
    let mut i = 0usize;
    for chunk in chunks {
        let vx = simd_mem::_mm256_loadu_si256(chunk);
        let mut mask =
            (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vx, zero))) as u32) ^ 0xff;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            acc.visit(i + k, chunk[k]);
            mask &= mask - 1;
        }
        i += 8;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v != 0 {
            acc.visit(i + k, v);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn get_entropy_unrefined_impl_v1(_token: X64V1Token, x: &[u32]) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = _mm_setzero_si128();
    let (chunks, rem) = x.as_chunks::<4>();
    let mut i = 0usize;
    for chunk in chunks {
        let vx = simd_mem::_mm_loadu_si128(chunk);
        let mut mask = (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vx, zero))) as u32) ^ 0xf;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            acc.visit(i + k, chunk[k]);
            mask &= mask - 1;
        }
        i += 4;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v != 0 {
            acc.visit(i + k, v);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn get_entropy_unrefined_impl_neon(_token: NeonToken, x: &[u32]) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let (chunks, rem) = x.as_chunks::<4>();
    let mut i = 0usize;
    for chunk in chunks {
        let vx = simd_mem::vld1q_u32(chunk);
        let or2 = vorr_u32(vget_low_u32(vx), vget_high_u32(vx));
        if (vget_lane_u32::<0>(or2) | vget_lane_u32::<1>(or2)) != 0 {
            for (k, &v) in chunk.iter().enumerate() {
                if v != 0 {
                    acc.visit(i + k, v);
                }
            }
        }
        i += 4;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v != 0 {
            acc.visit(i + k, v);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn get_entropy_unrefined_impl_wasm128(_token: Wasm128Token, x: &[u32]) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = u32x4_splat(0);
    let (chunks, rem) = x.as_chunks::<4>();
    let mut i = 0usize;
    for chunk in chunks {
        let vx = u32x4(chunk[0], chunk[1], chunk[2], chunk[3]);
        let mut mask = (i32x4_bitmask(u32x4_eq(vx, zero)) as u32) ^ 0xf;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            acc.visit(i + k, chunk[k]);
            mask &= mask - 1;
        }
        i += 4;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v != 0 {
            acc.visit(i + k, v);
        }
    }
    acc.finish()
}

fn get_entropy_unrefined_impl_scalar(_token: ScalarToken, x: &[u32]) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let (chunks, rem) = x.as_chunks::<4>();
    let mut i = 0usize;
    for chunk in chunks {
        if (chunk[0] | chunk[1] | chunk[2] | chunk[3]) != 0 {
            for (k, &v) in chunk.iter().enumerate() {
                if v != 0 {
                    acc.visit(i + k, v);
                }
            }
        }
        i += 4;
    }
    for (k, &v) in rem.iter().enumerate() {
        if v != 0 {
            acc.visit(i + k, v);
        }
    }
    acc.finish()
}

/// Calculate combined bit entropy and zero-gap Huffman header bits for TWO
/// distributions without merging them (matches libwebp 8764adbde).
fn get_combined_entropy_unrefined(x: &[u32], y: &[u32]) -> (BitEntropy, u32) {
    debug_assert_eq!(x.len(), y.len());
    let len = x.len().min(y.len());
    incant!(
        get_combined_entropy_unrefined_impl(&x[..len], &y[..len]),
        [v4, v3, v1, neon, wasm128, scalar]
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn get_combined_entropy_unrefined_impl_v4(
    _token: X64V4Token,
    x: &[u32],
    y: &[u32],
) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = _mm512_setzero_si512();
    let (x_chunks, x_rem) = x.as_chunks::<16>();
    let (y_chunks, y_rem) = y.as_chunks::<16>();
    let mut i = 0usize;
    for (xc, yc) in x_chunks.iter().zip(y_chunks.iter()) {
        let vx = simd_mem::_mm512_loadu_si512(xc);
        let vy = simd_mem::_mm512_loadu_si512(yc);
        let mut mask = _mm512_cmpneq_epi32_mask(_mm512_or_si512(vx, vy), zero) as u32;
        if mask == 0xffff {
            let mut sums = [0u32; 16];
            simd_mem::_mm512_storeu_si512(&mut sums, _mm512_add_epi32(vx, vy));
            acc.visit_dense_16(i, sums);
        } else if mask != 0 {
            let mut sums = [0u32; 16];
            simd_mem::_mm512_storeu_si512(&mut sums, _mm512_add_epi32(vx, vy));
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                acc.visit(i + k, sums[k]);
                mask &= mask - 1;
            }
        }
        i += 16;
    }
    for (k, (&xv, &yv)) in x_rem.iter().zip(y_rem.iter()).enumerate() {
        let xy = xv + yv;
        if xy != 0 {
            acc.visit(i + k, xy);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn get_combined_entropy_unrefined_impl_v3(
    _token: X64V3Token,
    x: &[u32],
    y: &[u32],
) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = _mm256_setzero_si256();
    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (y_chunks, y_rem) = y.as_chunks::<8>();
    let mut i = 0usize;
    for (xc, yc) in x_chunks.iter().zip(y_chunks.iter()) {
        let vx = simd_mem::_mm256_loadu_si256(xc);
        let vy = simd_mem::_mm256_loadu_si256(yc);
        let vsum = _mm256_add_epi32(vx, vy);
        let mut mask = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
            _mm256_or_si256(vx, vy),
            zero,
        ))) as u32)
            ^ 0xff;
        if mask == 0xff {
            let mut sums = [0u32; 8];
            simd_mem::_mm256_storeu_si256(&mut sums, vsum);
            acc.visit_dense_8(i, sums);
        } else if mask != 0 {
            let mut sums = [0u32; 8];
            simd_mem::_mm256_storeu_si256(&mut sums, vsum);
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                acc.visit(i + k, sums[k]);
                mask &= mask - 1;
            }
        }
        i += 8;
    }
    for (k, (&xv, &yv)) in x_rem.iter().zip(y_rem.iter()).enumerate() {
        let xy = xv + yv;
        if xy != 0 {
            acc.visit(i + k, xy);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn get_combined_entropy_unrefined_impl_v1(
    _token: X64V1Token,
    x: &[u32],
    y: &[u32],
) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = _mm_setzero_si128();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let mut i = 0usize;
    for (xc, yc) in x_chunks.iter().zip(y_chunks.iter()) {
        let vx = simd_mem::_mm_loadu_si128(xc);
        let vy = simd_mem::_mm_loadu_si128(yc);
        let mut mask = (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
            _mm_or_si128(vx, vy),
            zero,
        ))) as u32)
            ^ 0xf;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            acc.visit(i + k, xc[k] + yc[k]);
            mask &= mask - 1;
        }
        i += 4;
    }
    for (k, (&xv, &yv)) in x_rem.iter().zip(y_rem.iter()).enumerate() {
        let xy = xv + yv;
        if xy != 0 {
            acc.visit(i + k, xy);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn get_combined_entropy_unrefined_impl_neon(
    _token: NeonToken,
    x: &[u32],
    y: &[u32],
) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let mut i = 0usize;
    for (xc, yc) in x_chunks.iter().zip(y_chunks.iter()) {
        let vx = simd_mem::vld1q_u32(xc);
        let vy = simd_mem::vld1q_u32(yc);
        let or_xy = vorrq_u32(vx, vy);
        let or2 = vorr_u32(vget_low_u32(or_xy), vget_high_u32(or_xy));
        if (vget_lane_u32::<0>(or2) | vget_lane_u32::<1>(or2)) != 0 {
            for k in 0..4 {
                let xy = xc[k] + yc[k];
                if xy != 0 {
                    acc.visit(i + k, xy);
                }
            }
        }
        i += 4;
    }
    for (k, (&xv, &yv)) in x_rem.iter().zip(y_rem.iter()).enumerate() {
        let xy = xv + yv;
        if xy != 0 {
            acc.visit(i + k, xy);
        }
    }
    acc.finish()
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn get_combined_entropy_unrefined_impl_wasm128(
    _token: Wasm128Token,
    x: &[u32],
    y: &[u32],
) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let zero = u32x4_splat(0);
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let mut i = 0usize;
    for (xc, yc) in x_chunks.iter().zip(y_chunks.iter()) {
        let vx = u32x4(xc[0], xc[1], xc[2], xc[3]);
        let vy = u32x4(yc[0], yc[1], yc[2], yc[3]);
        let mut mask = (i32x4_bitmask(u32x4_eq(v128_or(vx, vy), zero)) as u32) ^ 0xf;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            acc.visit(i + k, xc[k] + yc[k]);
            mask &= mask - 1;
        }
        i += 4;
    }
    for (k, (&xv, &yv)) in x_rem.iter().zip(y_rem.iter()).enumerate() {
        let xy = xv + yv;
        if xy != 0 {
            acc.visit(i + k, xy);
        }
    }
    acc.finish()
}

fn get_combined_entropy_unrefined_impl_scalar(
    _token: ScalarToken,
    x: &[u32],
    y: &[u32],
) -> (BitEntropy, u32) {
    let mut acc = EntropyAcc::new();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let mut i = 0usize;
    for (xc, yc) in x_chunks.iter().zip(y_chunks.iter()) {
        if (xc[0] | yc[0] | xc[1] | yc[1] | xc[2] | yc[2] | xc[3] | yc[3]) != 0 {
            for k in 0..4 {
                let xy = xc[k] + yc[k];
                if xy != 0 {
                    acc.visit(i + k, xy);
                }
            }
        }
        i += 4;
    }
    for (k, (&xv, &yv)) in x_rem.iter().zip(y_rem.iter()).enumerate() {
        let xy = xv + yv;
        if xy != 0 {
            acc.visit(i + k, xy);
        }
    }
    acc.finish()
}

/// Legacy RLE streak helper for `StrictLibwebpParity` (libwebp 1.6.0).
#[inline(always)]
fn entropy_unrefined_helper_legacy(
    val_prev: u32,
    i: usize,
    i_prev: usize,
    bit_entropy: &mut BitEntropy,
    stats: &mut Streaks,
) {
    let streak = (i - i_prev) as u32;
    let is_long = (streak > 3) as usize;
    if val_prev != 0 {
        bit_entropy.sum += val_prev * streak;
        bit_entropy.nonzeros += streak;
        bit_entropy.nonzero_code = i_prev as u16;
        bit_entropy.entropy += fast_slog2(val_prev) * streak as u64;
        if bit_entropy.max_val < val_prev {
            bit_entropy.max_val = val_prev;
        }
        stats.counts[1] += is_long as u32;
        stats.streaks[1][is_long] += streak;
    } else {
        stats.counts[0] += is_long as u32;
        stats.streaks[0][is_long] += streak;
    }
}

fn get_entropy_unrefined_legacy(x: &[u32]) -> (BitEntropy, Streaks) {
    let mut bit_entropy = BitEntropy::default();
    let mut stats = Streaks::default();
    if x.is_empty() {
        return (bit_entropy, stats);
    }
    let mut i_prev = 0usize;
    let mut x_prev = x[0];
    for (i, &xv) in x.iter().enumerate().skip(1) {
        if xv != x_prev {
            entropy_unrefined_helper_legacy(x_prev, i, i_prev, &mut bit_entropy, &mut stats);
            x_prev = xv;
            i_prev = i;
        }
    }
    entropy_unrefined_helper_legacy(x_prev, x.len(), i_prev, &mut bit_entropy, &mut stats);
    bit_entropy.entropy = fast_slog2(bit_entropy.sum).saturating_sub(bit_entropy.entropy);
    (bit_entropy, stats)
}

fn get_combined_entropy_unrefined_legacy(x: &[u32], y: &[u32]) -> (BitEntropy, Streaks) {
    let mut bit_entropy = BitEntropy::default();
    let mut stats = Streaks::default();
    let len = x.len().min(y.len());
    if len == 0 {
        return (bit_entropy, stats);
    }
    let mut i_prev = 0usize;
    let mut xy_prev = x[0] + y[0];
    for i in 1..len {
        let xy = x[i] + y[i];
        if xy != xy_prev {
            entropy_unrefined_helper_legacy(xy_prev, i, i_prev, &mut bit_entropy, &mut stats);
            xy_prev = xy;
            i_prev = i;
        }
    }
    entropy_unrefined_helper_legacy(xy_prev, len, i_prev, &mut bit_entropy, &mut stats);
    bit_entropy.entropy = fast_slog2(bit_entropy.sum).saturating_sub(bit_entropy.entropy);
    (bit_entropy, stats)
}

/// Fast combined Shannon entropy for histogram clustering comparison.
/// Matches libwebp's CombinedShannonEntropy_C — a tight loop that computes
/// sum(slog2(x) + slog2(x+y)) for nonzero entries, then subtracts from
/// slog2(sum_x) + slog2(sum_xy). Much faster than get_combined_entropy_unrefined
/// because it skips streak tracking and Huffman cost estimation.
///
/// Returns the combined entropy in fixed-point (scaled by 1 << LOG_2_PRECISION_BITS).
#[inline]
fn combined_shannon_entropy(x: &[u32], y: &[u32]) -> u64 {
    debug_assert_eq!(x.len(), y.len());
    let mut retval = 0u64;
    let mut sum_x = 0u32;
    let mut sum_xy = 0u32;

    for i in 0..x.len() {
        let xi = x[i];
        if xi != 0 {
            let xy = xi + y[i];
            sum_x += xi;
            retval += fast_slog2(xi);
            sum_xy += xy;
            retval += fast_slog2(xy);
        } else if y[i] != 0 {
            sum_xy += y[i];
            retval += fast_slog2(y[i]);
        }
    }

    fast_slog2(sum_x) + fast_slog2(sum_xy) - retval
}

/// Refine entropy using perceptual adjustments (matches BitsEntropyRefine).
#[inline]
fn bits_entropy_refine(entropy: &BitEntropy) -> u64 {
    if entropy.nonzeros < 5 {
        if entropy.nonzeros <= 1 {
            return 0; // Trivial: 0 or 1 symbol
        }
        if entropy.nonzeros == 2 {
            // Two symbols: mix 99% entropy + 1% bias
            return div_round(
                99 * ((entropy.sum as u64) << LOG_2_PRECISION_BITS) + entropy.entropy,
                100,
            );
        }
        let mix = if entropy.nonzeros == 3 {
            950u64
        } else {
            700u64
        };
        let min_limit = (2 * entropy.sum as u64 - entropy.max_val as u64) << LOG_2_PRECISION_BITS;
        let min_limit = div_round(mix * min_limit + (1000 - mix) * entropy.entropy, 1000);
        return if entropy.entropy < min_limit {
            min_limit
        } else {
            entropy.entropy
        };
    }

    // >= 5 symbols: use mix of 627/1000
    let mix = 627u64;
    let min_limit = (2 * entropy.sum as u64 - entropy.max_val as u64) << LOG_2_PRECISION_BITS;
    let min_limit = div_round(mix * min_limit + (1000 - mix) * entropy.entropy, 1000);
    if entropy.entropy < min_limit {
        min_limit
    } else {
        entropy.entropy
    }
}

/// Estimates the Huffman table header size emitted by StoreHuffmanCode()
/// (matches libwebp 8764adbde `FinalHuffmanCost`).
#[inline]
fn final_huffman_cost(bit_entropy: &BitEntropy, zero_bits: u32) -> u64 {
    if bit_entropy.nonzeros == 0 || (bit_entropy.nonzeros <= 2 && bit_entropy.nonzero_code < 256) {
        return 48u64 << LOG_2_PRECISION_BITS;
    }
    (48u64 + zero_bits as u64 + 3u64 * bit_entropy.nonzeros as u64) << LOG_2_PRECISION_BITS
}

/// Legacy InitialHuffmanCost (libwebp 1.6.0, parity-only).
fn initial_huffman_cost_legacy() -> u64 {
    const CODE_LENGTH_CODES: u64 = 19;
    let base = CODE_LENGTH_CODES * 3;
    (base << LOG_2_PRECISION_BITS) - div_round(91u64 << LOG_2_PRECISION_BITS, 10)
}

/// Legacy FinalHuffmanCost from RLE streaks (libwebp 1.6.0, parity-only).
#[inline]
fn final_huffman_cost_legacy(stats: &Streaks) -> u64 {
    let mut retval = initial_huffman_cost_legacy();
    let retval_extra: u32 = stats.counts[0] * 1600
        + 240 * stats.streaks[0][1]
        + stats.counts[1] * 2640
        + 720 * stats.streaks[1][1]
        + 1840 * stats.streaks[0][0]
        + 3360 * stats.streaks[1][0];
    retval += (retval_extra as u64) << (LOG_2_PRECISION_BITS - 10);
    retval
}

/// Rounding division matching libwebp's DivRound.
#[inline]
fn div_round(num: u64, den: u64) -> u64 {
    (num + den / 2) / den
}

/// Bits entropy for a distribution (entropy only, no Huffman tree cost).
/// Matches libwebp's VP8LBitsEntropy.
pub fn vp8l_bits_entropy(population: &[u32]) -> u64 {
    let (bit_entropy, _zero_bits) = get_entropy_unrefined(population);
    bits_entropy_refine(&bit_entropy)
}

/// Cost to encode a single population (entropy + Huffman tree cost).
/// Returns (cost, trivial_sym, is_used).
pub fn population_cost(population: &[u32]) -> (u64, Option<u16>, bool) {
    population_cost_with_parity(population, false)
}

/// Like [`population_cost`], selecting the legacy 1.6.0 streak model when
/// `parity` is true (`StrictLibwebpParity` ALPH streams).
pub fn population_cost_with_parity(population: &[u32], parity: bool) -> (u64, Option<u16>, bool) {
    trace::inc_population_cost();
    if parity {
        let (bit_entropy, stats) = get_entropy_unrefined_legacy(population);
        let trivial_sym = if bit_entropy.nonzeros == 1 {
            Some(bit_entropy.nonzero_code)
        } else {
            None
        };
        let is_used = bit_entropy.nonzeros != 0;
        let cost = bits_entropy_refine(&bit_entropy) + final_huffman_cost_legacy(&stats);
        return (cost, trivial_sym, is_used);
    }

    let (bit_entropy, zero_bits) = get_entropy_unrefined(population);
    let trivial_sym = if bit_entropy.nonzeros == 1 {
        Some(bit_entropy.nonzero_code)
    } else {
        None
    };
    let is_used = bit_entropy.nonzeros != 0;
    let cost = bits_entropy_refine(&bit_entropy) + final_huffman_cost(&bit_entropy, zero_bits);
    (cost, trivial_sym, is_used)
}

/// Cost to encode two populations combined (without modifying them).
#[inline]
fn combined_entropy(x: &[u32], y: &[u32], parity: bool) -> u64 {
    trace::inc_combined_entropy(x.len() as u64);
    if parity {
        let (bit_entropy, stats) = get_combined_entropy_unrefined_legacy(x, y);
        return bits_entropy_refine(&bit_entropy) + final_huffman_cost_legacy(&stats);
    }
    let (bit_entropy, zero_bits) = get_combined_entropy_unrefined(x, y);
    bits_entropy_refine(&bit_entropy) + final_huffman_cost(&bit_entropy, zero_bits)
}

/// Per-plane bitmask + cached `fast_slog2` table for bit-exact O(X∩Y)
/// combined entropy evaluation during `meta_huffman` clustering.
#[derive(Clone, Debug)]
struct PlaneCache {
    nz_mask: alloc::vec::Vec<u64>,
    slog2: alloc::vec::Vec<u64>,
    slog2_sum: u64,
    sum: u32,
    max_val: u32,
}

impl PlaneCache {
    fn from_counts(counts: &[u32]) -> Self {
        let n_words = counts.len().div_ceil(64);
        let mut nz_mask = alloc::vec![0u64; n_words];
        let mut slog2 = alloc::vec![0u64; counts.len()];
        let mut slog2_sum = 0u64;
        let mut sum = 0u32;
        let mut max_val = 0u32;
        for (i, &c) in counts.iter().enumerate() {
            if c != 0 {
                nz_mask[i >> 6] |= 1u64 << (i & 63);
                let s = fast_slog2(c);
                slog2[i] = s;
                slog2_sum = slog2_sum.wrapping_add(s);
                sum += c;
                if max_val < c {
                    max_val = c;
                }
            }
        }
        Self {
            nz_mask,
            slog2,
            slog2_sum,
            sum,
            max_val,
        }
    }

    /// Update `self` after `dst_counts[i] += src_counts[i]` has already run.
    fn update_after_add(&mut self, dst_counts: &[u32], src_cache: &Self) {
        for (w, &sm) in src_cache.nz_mask.iter().enumerate() {
            if sm == 0 {
                continue;
            }
            let dm = self.nz_mask[w];
            self.nz_mask[w] = dm | sm;
            let base = w * 64;
            let mut bits = sm;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                let k = base + b;
                let new_c = dst_counts[k];
                let new_s = if (dm & (1u64 << b)) == 0 {
                    src_cache.slog2[k]
                } else {
                    fast_slog2(new_c)
                };
                self.slog2_sum = self
                    .slog2_sum
                    .wrapping_add(new_s)
                    .wrapping_sub(self.slog2[k]);
                self.slog2[k] = new_s;
                if self.max_val < new_c {
                    self.max_val = new_c;
                }
                bits &= bits - 1;
            }
        }
        self.sum += src_cache.sum;
    }
}

/// Cached per-histogram entropy sidecar for `meta_huffman` clustering.
/// Produces bit-identical `BitEntropy` and zero-gap header bits to
/// `get_combined_entropy_unrefined` while only calling `fast_slog2` on bins
/// nonzero in *both* histograms.
#[derive(Clone, Debug)]
pub(super) struct HistoEntropyCache {
    planes: [PlaneCache; 5],
}

impl HistoEntropyCache {
    pub(super) fn from_histogram(h: &Histogram) -> Self {
        Self {
            planes: [
                PlaneCache::from_counts(h.literal.as_slice()),
                PlaneCache::from_counts(&h.red),
                PlaneCache::from_counts(&h.blue),
                PlaneCache::from_counts(&h.alpha),
                PlaneCache::from_counts(&h.distance),
            ],
        }
    }

    pub(super) fn approx_bytes(h: &Histogram) -> usize {
        let total_bins =
            h.literal.len() + h.red.len() + h.blue.len() + h.alpha.len() + h.distance.len();
        total_bins * (core::mem::size_of::<u64>() + 1) + 512
    }

    pub(super) fn update_after_add(&mut self, dst: &Histogram, src: &Self) {
        self.planes[0].update_after_add(dst.literal.as_slice(), &src.planes[0]);
        self.planes[1].update_after_add(&dst.red, &src.planes[1]);
        self.planes[2].update_after_add(&dst.blue, &src.planes[2]);
        self.planes[3].update_after_add(&dst.alpha, &src.planes[3]);
        self.planes[4].update_after_add(&dst.distance, &src.planes[4]);
    }
}

/// Bit-exact combined entropy using `PlaneCache` bitmasks and cached `slog2`.
fn get_combined_entropy_cached(
    x: &[u32],
    xc: &PlaneCache,
    y: &[u32],
    yc: &PlaneCache,
) -> (BitEntropy, u32) {
    let n_words = xc.nz_mask.len().min(yc.nz_mask.len());
    let mut prev_nz: isize = -1;
    let mut zbits: u32 = 0;
    let mut nonzeros: u32 = 0;
    let mut max_val = xc.max_val.max(yc.max_val);
    let mut slog2_sum = xc.slog2_sum.wrapping_add(yc.slog2_sum);
    let x_slog2 = xc.slog2.as_slice();
    let y_slog2 = yc.slog2.as_slice();

    for w in 0..n_words {
        let xm = xc.nz_mask[w];
        let ym = yc.nz_mask[w];
        let or_mask = xm | ym;
        if or_mask == 0 {
            continue;
        }
        let base = w * 64;
        nonzeros += or_mask.count_ones();
        if or_mask == u64::MAX {
            let lead_gap = (base as isize - prev_nz - 1) as u32;
            if lead_gap != 0 {
                zbits += zero_gap_header_bits(lead_gap);
            }
            prev_nz = (base + 63) as isize;
        } else {
            let tz = or_mask.trailing_zeros();
            let first_one = base + tz as usize;
            let lead_gap = (first_one as isize - prev_nz - 1) as u32;
            if lead_gap != 0 {
                zbits += zero_gap_header_bits(lead_gap);
            }
            let lz = or_mask.leading_zeros();
            let last_one_in_word = 63 - lz;
            let span_mask = u64::MAX >> lz;
            let mut zeros = (!or_mask) & span_mask & (u64::MAX << tz);
            while zeros != 0 {
                let z_start = zeros.trailing_zeros();
                let shifted = zeros >> z_start;
                let z_len = (!shifted).trailing_zeros();
                zbits += zero_gap_header_bits(z_len);
                let run_mask = if z_len == 64 {
                    u64::MAX
                } else {
                    ((1u64 << z_len) - 1) << z_start
                };
                zeros &= !run_mask;
            }
            prev_nz = (base + last_one_in_word as usize) as isize;
        }

        let mut and_mask = xm & ym;
        while and_mask != 0 {
            let b = and_mask.trailing_zeros() as usize;
            let k = base + b;
            let xy = x[k] + y[k];
            if max_val < xy {
                max_val = xy;
            }
            slog2_sum = slog2_sum
                .wrapping_add(fast_slog2(xy))
                .wrapping_sub(x_slog2[k])
                .wrapping_sub(y_slog2[k]);
            and_mask &= and_mask - 1;
        }
    }

    let sum = xc.sum + yc.sum;
    let nonzero_code = if prev_nz >= 0 { prev_nz as u16 } else { 0 };
    (
        BitEntropy {
            entropy: fast_slog2(sum).saturating_sub(slog2_sum),
            sum,
            nonzeros,
            max_val,
            nonzero_code,
        },
        zbits,
    )
}

#[inline]
pub(super) fn get_combined_histogram_cost_with_detail_cached(
    h1: &Histogram,
    h1_costs: &HistogramCosts,
    h1_cache: &HistoEntropyCache,
    h2: &Histogram,
    h2_costs: &HistogramCosts,
    h2_cache: &HistoEntropyCache,
    cost_threshold: u64,
) -> Option<(u64, [u64; 5])> {
    if cost_threshold == 0 {
        return None;
    }
    let mut cost = 0u64;
    let mut per_type = [0u64; 5];
    for i in 0..5 {
        let h1_used = h1_costs.is_used[i];
        let h2_used = h2_costs.is_used[i];
        let is_trivial =
            h1_costs.trivial_sym[i].is_some() && h1_costs.trivial_sym[i] == h2_costs.trivial_sym[i];
        let c = if is_trivial || !h1_used || !h2_used {
            if h1_used {
                h1_costs.per_type[i]
            } else {
                h2_costs.per_type[i]
            }
        } else {
            let (x, y) = get_populations_for_type(h1, h2, i);
            let (be, zb) =
                get_combined_entropy_cached(x, &h1_cache.planes[i], y, &h2_cache.planes[i]);
            bits_entropy_refine(&be) + final_huffman_cost(&be, zb)
        };
        per_type[i] = c;
        cost += c;
        if cost >= cost_threshold {
            return None;
        }
    }
    Some((cost, per_type))
}

#[inline]
pub(super) fn get_combined_histogram_cost_cached(
    h1: &Histogram,
    h1_costs: &HistogramCosts,
    h1_cache: &HistoEntropyCache,
    h2: &Histogram,
    h2_costs: &HistogramCosts,
    h2_cache: &HistoEntropyCache,
    cost_threshold: u64,
) -> Option<u64> {
    if cost_threshold == 0 {
        return None;
    }
    let mut cost = 0u64;
    for i in 0..5 {
        let h1_used = h1_costs.is_used[i];
        let h2_used = h2_costs.is_used[i];
        let is_trivial =
            h1_costs.trivial_sym[i].is_some() && h1_costs.trivial_sym[i] == h2_costs.trivial_sym[i];
        let c = if is_trivial || !h1_used || !h2_used {
            if h1_used {
                h1_costs.per_type[i]
            } else {
                h2_costs.per_type[i]
            }
        } else {
            let (x, y) = get_populations_for_type(h1, h2, i);
            let (be, zb) =
                get_combined_entropy_cached(x, &h1_cache.planes[i], y, &h2_cache.planes[i]);
            bits_entropy_refine(&be) + final_huffman_cost(&be, zb)
        };
        cost += c;
        if cost >= cost_threshold {
            return None;
        }
    }
    Some(cost)
}

/// Per-type cost info cached in histogram.
#[derive(Debug, Clone, Default)]
pub struct HistogramCosts {
    /// Total bit cost across all 5 types.
    pub total: u64,
    /// Per-type costs [literal, red, blue, alpha, distance].
    pub per_type: [u64; 5],
    /// Trivial symbol per type (Some(sym) if only one symbol).
    pub trivial_sym: [Option<u16>; 5],
    /// Whether each type has any nonzero entries.
    pub is_used: [bool; 5],
}

/// Extra bits cost for prefix-coded values (matching libwebp's VP8LExtraCost).
///
/// For prefix codes, codes 4..5 need 1 extra bit, 6..7 need 2, etc.
/// This returns the total extra bits weighted by population counts.
fn extra_cost(population: &[u32]) -> u64 {
    let length = population.len();
    if length < 6 {
        return 0;
    }
    // Codes 4,5 have 1 extra bit; 6,7 have 2; 8,9 have 3; etc.
    let mut cost = population[4] as u64 + population[5] as u64;
    let half_len = length / 2;
    for i in 2..half_len.saturating_sub(1) {
        cost += i as u64 * (population[2 * i + 2] as u64 + population[2 * i + 3] as u64);
    }
    cost
}

/// Compute full histogram cost (all 5 types) for clustering.
///
/// This is the per-type PopulationCost sum used by histogram clustering.
/// Does NOT include ExtraCost (that's only in estimate_histogram_bits).
pub fn compute_histogram_cost(h: &Histogram) -> HistogramCosts {
    compute_histogram_cost_with_parity(h, false)
}

/// Compute only the literal-channel cost, trivial symbol, and usage flag.
/// Used by low-effort entropy binning, which only reads `per_type[0]` before
/// unconditionally merging same-bin tiles and recomputing full cluster costs.
pub fn compute_literal_cost_with_parity(h: &Histogram, parity: bool) -> (u64, Option<u16>, bool) {
    population_cost_with_parity(&h.literal, parity)
}

pub fn compute_histogram_cost_with_parity(h: &Histogram, parity: bool) -> HistogramCosts {
    trace::inc_compute_histogram_cost();
    let (lit_cost, lit_triv, lit_used) = population_cost_with_parity(&h.literal, parity);
    let (red_cost, red_triv, red_used) = population_cost_with_parity(&h.red, parity);
    let (blue_cost, blue_triv, blue_used) = population_cost_with_parity(&h.blue, parity);
    let (alpha_cost, alpha_triv, alpha_used) = population_cost_with_parity(&h.alpha, parity);
    let (dist_cost, dist_triv, dist_used) = population_cost_with_parity(&h.distance, parity);

    HistogramCosts {
        total: lit_cost + red_cost + blue_cost + alpha_cost + dist_cost,
        per_type: [lit_cost, red_cost, blue_cost, alpha_cost, dist_cost],
        trivial_sym: [lit_triv, red_triv, blue_triv, alpha_triv, dist_triv],
        is_used: [lit_used, red_used, blue_used, alpha_used, dist_used],
    }
}

/// Get combined entropy cost of two histograms for a single type index.
/// Fast path: handles trivial/unused cases without computation.
#[inline]
fn get_combined_cost_for_type(
    h1: &Histogram,
    h1_costs: &HistogramCosts,
    h2: &Histogram,
    h2_costs: &HistogramCosts,
    type_idx: usize,
    parity: bool,
) -> u64 {
    trace::inc_get_combined_cost_for_type();
    let h1_used = h1_costs.is_used[type_idx];
    let h2_used = h2_costs.is_used[type_idx];

    // Fast path: trivial symbol match
    let is_trivial = h1_costs.trivial_sym[type_idx].is_some()
        && h1_costs.trivial_sym[type_idx] == h2_costs.trivial_sym[type_idx];

    if is_trivial || !h1_used || !h2_used {
        return if h1_used {
            h1_costs.per_type[type_idx]
        } else {
            h2_costs.per_type[type_idx]
        };
    }

    // Full calculation: combine populations
    let (x, y) = get_populations_for_type(h1, h2, type_idx);
    combined_entropy(x, y, parity)
}

/// Get population arrays for a given type index.
fn get_populations_for_type<'a>(
    h1: &'a Histogram,
    h2: &'a Histogram,
    type_idx: usize,
) -> (&'a [u32], &'a [u32]) {
    match type_idx {
        0 => (h1.literal.as_slice(), h2.literal.as_slice()),
        1 => (&h1.red, &h2.red),
        2 => (&h1.blue, &h2.blue),
        3 => (&h1.alpha, &h2.alpha),
        4 => (&h1.distance, &h2.distance),
        _ => unreachable!(),
    }
}

/// Evaluate merging two histograms with cost threshold (early bail-out).
/// Returns Some(combined_cost) if under threshold, None if exceeds.
pub fn get_combined_histogram_cost(
    h1: &Histogram,
    h1_costs: &HistogramCosts,
    h2: &Histogram,
    h2_costs: &HistogramCosts,
    cost_threshold: u64,
) -> Option<u64> {
    get_combined_histogram_cost_with_parity(h1, h1_costs, h2, h2_costs, cost_threshold, false)
}

pub fn get_combined_histogram_cost_with_parity(
    h1: &Histogram,
    h1_costs: &HistogramCosts,
    h2: &Histogram,
    h2_costs: &HistogramCosts,
    cost_threshold: u64,
    parity: bool,
) -> Option<u64> {
    trace::inc_get_combined_histogram_cost();
    if cost_threshold == 0 {
        return None;
    }

    let mut cost = 0u64;
    for i in 0..5 {
        cost += get_combined_cost_for_type(h1, h1_costs, h2, h2_costs, i, parity);
        if cost >= cost_threshold {
            return None; // Early bail-out
        }
    }

    Some(cost)
}

/// Like `get_combined_histogram_cost` but also returns per-type costs.
/// Used by histogram clustering to update costs after merge without recomputing
/// from scratch (matching libwebp's `UpdateHistogramCost` pattern).
pub fn get_combined_histogram_cost_with_detail(
    h1: &Histogram,
    h1_costs: &HistogramCosts,
    h2: &Histogram,
    h2_costs: &HistogramCosts,
    cost_threshold: u64,
    parity: bool,
) -> Option<(u64, [u64; 5])> {
    if cost_threshold == 0 {
        return None;
    }

    let mut cost = 0u64;
    let mut per_type = [0u64; 5];
    for i in 0..5 {
        let c = get_combined_cost_for_type(h1, h1_costs, h2, h2_costs, i, parity);
        per_type[i] = c;
        cost += c;
        if cost >= cost_threshold {
            return None;
        }
    }

    Some((cost, per_type))
}

/// Build `HistogramCosts` from precomputed per-type costs (after a merge).
/// Derives trivial_sym and is_used from the two source costs.
pub fn costs_from_merge(
    total: u64,
    per_type: [u64; 5],
    c1: &HistogramCosts,
    c2: &HistogramCosts,
) -> HistogramCosts {
    let mut trivial_sym = [None; 5];
    let mut is_used = [false; 5];
    for i in 0..5 {
        trivial_sym[i] = if c1.trivial_sym[i].is_some() && c1.trivial_sym[i] == c2.trivial_sym[i] {
            c1.trivial_sym[i]
        } else {
            None
        };
        is_used[i] = c1.is_used[i] || c2.is_used[i];
    }
    HistogramCosts {
        total,
        per_type,
        trivial_sym,
        is_used,
    }
}

/// Estimate bit cost for a histogram (matching libwebp's VP8LHistogramEstimateBits).
///
/// Includes PopulationCost for all 5 types plus ExtraCost for prefix-coded
/// length and distance values. Used for strategy/cache comparison.
pub fn estimate_histogram_bits(h: &Histogram) -> u64 {
    estimate_histogram_bits_with_parity(h, false)
}

pub fn estimate_histogram_bits_with_parity(h: &Histogram, parity: bool) -> u64 {
    use super::types::{NUM_DISTANCE_CODES, NUM_LENGTH_CODES, NUM_LITERAL_CODES};

    let costs = compute_histogram_cost_with_parity(h, parity);

    // Add extra bits for prefix-coded length and distance values
    let length_extra = extra_cost(&h.literal[NUM_LITERAL_CODES..][..NUM_LENGTH_CODES]);
    let distance_extra = extra_cost(&h.distance[..NUM_DISTANCE_CODES]);
    let extra_bits_cost = (length_extra + distance_extra) << LOG_2_PRECISION_BITS;

    (costs.total + extra_bits_cost) >> LOG_2_PRECISION_BITS
}

/// Estimate combined bit cost for merging two histograms.
pub fn estimate_combined_bits(h1: &Histogram, h2: &Histogram) -> u64 {
    let mut combined = h1.clone();
    combined.add(h2);
    estimate_histogram_bits(&combined)
}

/// Print and reset entropy call statistics.
pub fn print_entropy_stats() {
    trace::print_and_reset();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::vp8l::types::make_argb;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn test_fast_slog2() {
        // slog2(1) = 1 * log2(1) = 0
        assert_eq!(fast_slog2(0), 0);
        assert_eq!(fast_slog2(1), 0);
        // slog2(2) = 2 * log2(2) = 2 * 1 = 2 (scaled)
        let s2 = fast_slog2(2);
        let expected = 2.0 * (1u64 << LOG_2_PRECISION_BITS) as f64;
        assert!((s2 as f64 - expected).abs() < expected * 0.01);
    }

    #[test]
    fn test_population_cost_trivial() {
        let mut counts = [0u32; 256];
        counts[42] = 100;
        let (cost, trivial, _) = population_cost(&counts);
        assert_eq!(trivial, Some(42));
        // Single symbol → entropy is 0, cost is only Huffman tree overhead
        assert!(cost > 0, "Tree overhead should be nonzero");
    }

    #[test]
    fn test_population_cost_two_symbols() {
        let mut counts = [0u32; 256];
        counts[0] = 50;
        counts[128] = 50;
        let (cost, trivial, is_used) = population_cost(&counts);
        assert!(trivial.is_none());
        assert!(is_used);
        assert!(cost > 0);
    }

    #[test]
    fn test_compute_histogram_cost() {
        let mut h = Histogram::new(0);
        h.add_literal(make_argb(255, 128, 64, 32));
        h.add_literal(make_argb(255, 128, 64, 32));
        let costs = compute_histogram_cost(&h);
        assert!(costs.total > 0);
        // All same pixel → each type should be trivial
        assert!(costs.trivial_sym[0].is_some()); // literal (green)
        assert!(costs.trivial_sym[1].is_some()); // red
        assert!(costs.trivial_sym[2].is_some()); // blue
        assert!(costs.trivial_sym[3].is_some()); // alpha
    }

    #[test]
    fn test_combined_cost_threshold() {
        let mut h1 = Histogram::new(0);
        let mut h2 = Histogram::new(0);
        for i in 0..100u32 {
            h1.add_literal(make_argb(255, (i % 16) as u8, (i % 8) as u8, (i % 4) as u8));
            h2.add_literal(make_argb(
                255,
                ((i + 50) % 16) as u8,
                ((i + 50) % 8) as u8,
                ((i + 50) % 4) as u8,
            ));
        }
        let c1 = compute_histogram_cost(&h1);
        let c2 = compute_histogram_cost(&h2);

        // With very high threshold, should succeed
        let result = get_combined_histogram_cost(&h1, &c1, &h2, &c2, u64::MAX);
        assert!(result.is_some());

        // With 0 threshold, should fail
        let result = get_combined_histogram_cost(&h1, &c1, &h2, &c2, 0);
        assert!(result.is_none());
    }

    #[test]
    fn test_zero_gap_entropy_simd_matches_scalar() {
        let mut rng = 0x1234_5678u32;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };

        for &len in &[0usize, 1, 3, 7, 8, 9, 15, 17, 40, 280, 300] {
            for mode in 0..4 {
                let mut x = alloc::vec![0u32; len];
                let mut y = alloc::vec![0u32; len];
                for i in 0..len {
                    match mode {
                        0 => {} // all zeros
                        1 => {
                            // Leading/trailing zeros + gap > 138 when len == 300.
                            if i == 2 || (len > 2 && i == len - 2) {
                                x[i] = 1 + (next_u32() % 1000);
                            }
                            if len > 2 && i == len - 2 {
                                y[i] = 1 + (next_u32() % 1000);
                            }
                        }
                        2 => {
                            // Sparse random
                            if next_u32() % 5 == 0 {
                                x[i] = 1 + (next_u32() % 1000);
                            }
                            if next_u32() % 5 == 0 {
                                y[i] = 1 + (next_u32() % 1000);
                            }
                        }
                        _ => {
                            // Dense random
                            x[i] = next_u32() % 1000;
                            y[i] = next_u32() % 1000;
                        }
                    }
                }

                let (e_ref, z_ref) = get_entropy_unrefined_impl_scalar(ScalarToken, &x);
                let (e_simd, z_simd) = get_entropy_unrefined(&x);
                assert_eq!(
                    e_simd, e_ref,
                    "single entropy mismatch len={len} mode={mode}"
                );
                assert_eq!(z_simd, z_ref, "single zbits mismatch len={len} mode={mode}");

                let (ce_ref, cz_ref) =
                    get_combined_entropy_unrefined_impl_scalar(ScalarToken, &x, &y);
                let (ce_simd, cz_simd) = get_combined_entropy_unrefined(&x, &y);
                assert_eq!(
                    ce_simd, ce_ref,
                    "combined entropy mismatch len={len} mode={mode}"
                );
                assert_eq!(
                    cz_simd, cz_ref,
                    "combined zbits mismatch len={len} mode={mode}"
                );

                let xc = PlaneCache::from_counts(&x);
                let yc = PlaneCache::from_counts(&y);
                let (ce_c, cz_c) = get_combined_entropy_cached(&x, &xc, &y, &yc);
                assert_eq!(
                    ce_c, ce_ref,
                    "cached entropy mismatch len={len} mode={mode}"
                );
                assert_eq!(cz_c, cz_ref, "cached zbits mismatch len={len} mode={mode}");
            }
        }
    }

    #[test]
    fn plane_cache_matches_scalar_edge_gaps_and_incremental_merge() {
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for &len in &[
            0usize, 1, 40, 63, 64, 65, 128, 138, 139, 140, 256, 300, 2328,
        ] {
            let cases: Vec<(Vec<u32>, Vec<u32>)> = vec![
                (vec![0; len], vec![0; len]),
                (vec![1; len], vec![0; len]),
                (vec![5; len], vec![7; len]),
                (
                    (0..len)
                        .map(|i| u32::from(i == 0 || i + 1 == len))
                        .collect(),
                    (0..len).map(|i| u32::from(i == 63 || i == 64)).collect(),
                ),
                (
                    (0..len)
                        .map(|i| if i % 64 == 0 { 1000 } else { 0 })
                        .collect(),
                    (0..len)
                        .map(|i| if i % 64 == 63 { 70_000 } else { 0 })
                        .collect(),
                ),
                (
                    (0..len)
                        .map(|_| {
                            if next() % 3 == 0 {
                                1 + next() % 100_000
                            } else {
                                0
                            }
                        })
                        .collect(),
                    (0..len)
                        .map(|_| {
                            if next() % 3 == 0 {
                                1 + next() % 100_000
                            } else {
                                0
                            }
                        })
                        .collect(),
                ),
            ];
            for (mut x, y) in cases {
                let (e_ref, z_ref) =
                    get_combined_entropy_unrefined_impl_scalar(ScalarToken, &x, &y);
                let mut xc = PlaneCache::from_counts(&x);
                let yc = PlaneCache::from_counts(&y);
                let (e_c, z_c) = get_combined_entropy_cached(&x, &xc, &y, &yc);
                assert_eq!(e_c, e_ref, "entropy mismatch len={len}");
                assert_eq!(z_c, z_ref, "zbits mismatch len={len}");

                for (a, &b) in x.iter_mut().zip(y.iter()) {
                    *a += b;
                }
                xc.update_after_add(&x, &yc);
                let rebuilt = PlaneCache::from_counts(&x);
                assert_eq!(xc.nz_mask, rebuilt.nz_mask, "nz_mask len={len}");
                assert_eq!(xc.slog2, rebuilt.slog2, "slog2 len={len}");
                assert_eq!(xc.slog2_sum, rebuilt.slog2_sum, "slog2_sum len={len}");
                assert_eq!(xc.sum, rebuilt.sum, "sum len={len}");
                assert_eq!(xc.max_val, rebuilt.max_val, "max_val len={len}");
            }
        }
    }
}
