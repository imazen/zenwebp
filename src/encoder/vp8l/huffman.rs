//! Huffman tree construction and encoding for VP8L.
//!
//! Implements canonical Huffman codes as required by the VP8L bitstream.

use alloc::vec;
use alloc::vec::Vec;

use super::bitwriter::BitWriter;

/// Maximum Huffman code length (15 bits).
const MAX_CODE_LENGTH: u8 = 15;

/// Code length alphabet for encoding Huffman trees.
const CODE_LENGTH_CODES: usize = 19;

/// Order in which code length codes are written.
const CODE_LENGTH_CODE_ORDER: [usize; CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Huffman code (code word and length).
#[derive(Debug, Clone, Copy, Default)]
pub struct HuffmanCode {
    pub code: u16,
    pub length: u8,
}

/// Optimize histogram counts for better RLE encoding of Huffman code lengths.
/// Matches libwebp's OptimizeHuffmanForRle exactly.
///
/// This modifies the population counts so that the consequent Huffman tree
/// compression, especially its RLE-part, gives smaller output.
fn optimize_huffman_for_rle(counts: &mut [u32]) {
    let n = counts.len();
    if n == 0 {
        return;
    }

    // Phase 1: Trim trailing zeros.
    let mut length = n;
    while length > 0 && counts[length - 1] == 0 {
        length -= 1;
    }
    if length == 0 {
        return; // All zeros.
    }

    // Phase 2: Mark sequences that are already good for RLE encoding.
    // Mark any seq of 0's that is >= 5 as good_for_rle.
    // Mark any seq of non-0's that is >= 7 as good_for_rle.
    let mut good_for_rle = vec![false; n];
    {
        let mut symbol = counts[0];
        let mut stride = 0usize;
        for i in 0..=length {
            if i == length || counts[i] != symbol {
                if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                    for k in 0..stride {
                        good_for_rle[i - k - 1] = true;
                    }
                }
                stride = 1;
                if i != length {
                    symbol = counts[i];
                }
            } else {
                stride += 1;
            }
        }
    }

    // Phase 3: Replace population counts that lead to more RLE codes.
    // Collapse strides of similar values to their average.
    {
        let mut stride = 0u32;
        let mut limit = counts[0];
        let mut sum = 0u64;
        for i in 0..=length {
            if i == length
                || good_for_rle[i]
                || (i != 0 && good_for_rle[i - 1])
                || ((counts[i] as i64 - limit as i64).unsigned_abs() >= 4)
            {
                if stride >= 4 || (stride >= 3 && sum == 0) {
                    // Collapse the stride to its average.
                    let count = if sum == 0 {
                        0u32
                    } else {
                        let avg = (sum + stride as u64 / 2) / stride as u64;
                        (avg as u32).max(1)
                    };
                    for k in 0..stride {
                        counts[i - k as usize - 1] = count;
                    }
                }
                stride = 0;
                sum = 0;
                if i < length.saturating_sub(3) {
                    // Look ahead to set limit from next 4 elements.
                    limit = ((counts[i] as u64
                        + counts[i + 1] as u64
                        + counts[i + 2] as u64
                        + counts[i + 3] as u64
                        + 2)
                        / 4) as u32;
                } else if i < length {
                    limit = counts[i];
                } else {
                    limit = 0;
                }
            }
            stride += 1;
            if i != length {
                sum += counts[i] as u64;
                if stride >= 4 {
                    limit = ((sum + stride as u64 / 2) / stride as u64) as u32;
                }
            }
        }
    }
}

/// Build Huffman code lengths from symbol frequencies.
///
/// Matches libwebp's GenerateOptimalTree:
/// - Uses OptimizeHuffmanForRle preprocessing
/// - Builds tree using sorted array with (count, value) ordering
/// - Length-limits by doubling count_min and rebuilding
pub fn build_huffman_lengths(freq: &[u32], max_len: u8) -> Vec<u8> {
    let n = freq.len();
    let mut lengths = vec![0u8; n];

    // Optimize histogram for RLE encoding (matching libwebp's VP8LCreateHuffmanTree).
    let mut optimized_freq = freq.to_vec();
    optimize_huffman_for_rle(&mut optimized_freq);

    // Count non-zero symbols (from optimized histogram)
    let non_zero: Vec<(usize, u32)> = optimized_freq
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(i, &f)| (i, f))
        .collect();

    if non_zero.is_empty() {
        return lengths;
    }

    if non_zero.len() == 1 {
        lengths[non_zero[0].0] = 1;
        return lengths;
    }

    if non_zero.len() == 2 {
        lengths[non_zero[0].0] = 1;
        lengths[non_zero[1].0] = 1;
        return lengths;
    }

    // Build length-limited Huffman tree matching libwebp's GenerateOptimalTree.
    // Uses count_min doubling: if tree exceeds depth limit, double the minimum
    // count and rebuild. This produces optimal length-limited codes.
    let mut count_min = 1u32;
    loop {
        let ok = generate_tree_with_min_count(
            &optimized_freq,
            &non_zero,
            count_min,
            max_len,
            &mut lengths,
        );
        if ok {
            break;
        }
        // Tree exceeded depth limit; double count_min and retry
        count_min *= 2;
    }

    lengths
}

/// One pass of libwebp's `GenerateOptimalTree` at a given `count_min` —
/// an EXACT port of the sorted-array merge, including its tie-breaking:
///
/// - initial leaves sorted by count DESC, ties by value ASC
///   (`CompareHuffmanTrees`; values are unique so the sort is total),
/// - each step merges the two array-tail entries (smallest counts; among
///   equal counts the highest-value leaf sits later and merges first),
/// - the merged node is inserted before the FIRST entry with
///   `total_count <= merged` — i.e. a fresh internal node outranks every
///   equal-count entry, including OLDER internal nodes.
///
/// The previous BinaryHeap implementation got the leaf/internal tie right
/// (internal `value = -1` pops last) but left the order among EQUAL-COUNT
/// INTERNAL nodes to heap sift order, which diverged from libwebp on the
/// alpha checker probe (green tree symbols 269-272 got the same {3,3,4,4}
/// length multiset assigned to different symbols). (#38)
///
/// Returns false if any code exceeds `tree_depth_limit` (caller doubles
/// `count_min` and retries).
fn generate_tree_with_min_count(
    _freq: &[u32],
    non_zero: &[(usize, u32)],
    count_min: u32,
    tree_depth_limit: u8,
    lengths: &mut [u8],
) -> bool {
    lengths.fill(0);

    let n = non_zero.len();
    if n == 0 {
        return true;
    }
    if n == 1 {
        lengths[non_zero[0].0] = 1;
        return true;
    }

    #[derive(Clone, Copy)]
    struct Node {
        total_count: u32,
        /// Symbol index for leaves, -1 for internal nodes.
        value: i32,
        /// Indices into `pool` (`-1` for leaves).
        left: i32,
        right: i32,
    }

    // Two-queue O(N) Huffman matching libwebp's `GenerateOptimalTree` tie-breaking:
    // - Leaves sorted by `(total_count ASC, value DESC)` so the tail-pop order
    //   of libwebp's `(total_count DESC, value ASC)` array is read front-to-back.
    // - Internal nodes are pushed in creation order; because merged counts are
    //   monotonically non-decreasing, `internals` is automatically sorted by
    //   `(total_count ASC, creation_age ASC)`.
    // - On equal counts, leaves sit to the right of all internal nodes in
    //   libwebp's array (and older internal nodes sit to the right of newer
    //   ones), so `<=` prefers the leaf queue and FIFO pops older internals first.
    let mut leaves: Vec<Node> = non_zero
        .iter()
        .map(|&(sym, f)| Node {
            total_count: f.max(count_min),
            value: sym as i32,
            left: -1,
            right: -1,
        })
        .collect();
    leaves.sort_unstable_by(|a, b| {
        a.total_count
            .cmp(&b.total_count)
            .then(b.value.cmp(&a.value))
    });

    let mut internals: Vec<Node> = Vec::with_capacity(n - 1);
    let mut pool: Vec<Node> = Vec::with_capacity(2 * n);
    let mut leaf_head = 0usize;
    let mut int_head = 0usize;

    let pop_min = |leaf_head: &mut usize, int_head: &mut usize, internals: &[Node]| -> Node {
        let take_leaf = if *leaf_head < leaves.len() && *int_head < internals.len() {
            leaves[*leaf_head].total_count <= internals[*int_head].total_count
        } else {
            *leaf_head < leaves.len()
        };
        if take_leaf {
            let node = leaves[*leaf_head];
            *leaf_head += 1;
            node
        } else {
            let node = internals[*int_head];
            *int_head += 1;
            node
        }
    };

    for _ in 0..(n - 1) {
        let first = pop_min(&mut leaf_head, &mut int_head, &internals);
        let second = pop_min(&mut leaf_head, &mut int_head, &internals);
        let left_idx = pool.len() as i32;
        pool.push(first);
        let right_idx = pool.len() as i32;
        pool.push(second);
        let count = first.total_count + second.total_count;
        internals.push(Node {
            total_count: count,
            value: -1,
            left: left_idx,
            right: right_idx,
        });
    }

    // SetBitDepths: assign leaf depths from the root.
    fn set_bit_depths(node: &Node, pool: &[Node], lengths: &mut [u8], level: u8) -> u8 {
        if node.left >= 0 {
            let a = set_bit_depths(&pool[node.left as usize], pool, lengths, level + 1);
            let b = set_bit_depths(&pool[node.right as usize], pool, lengths, level + 1);
            a.max(b)
        } else {
            lengths[node.value as usize] = level.max(1);
            level
        }
    }
    let root = internals.last().unwrap();
    let max_depth = set_bit_depths(root, &pool, lengths, 0);
    max_depth <= tree_depth_limit
}

/// Build canonical Huffman codes from code lengths.
/// Codes are bit-reversed for LSB-first VP8L bitstream (matching libwebp).
pub fn build_huffman_codes(lengths: &[u8]) -> Vec<HuffmanCode> {
    let n = lengths.len();
    let mut codes = vec![HuffmanCode::default(); n];

    if n == 0 {
        return codes;
    }

    // Count lengths
    let mut length_counts = [0u32; MAX_CODE_LENGTH as usize + 1];
    for &len in lengths {
        if len > 0 {
            length_counts[len as usize] += 1;
        }
    }

    // Compute starting codes for each length
    let mut next_code = [0u32; MAX_CODE_LENGTH as usize + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_CODE_LENGTH as usize {
        code = (code + length_counts[bits - 1]) << 1;
        next_code[bits] = code;
    }

    // Assign reversed codes to symbols (matching libwebp's ConvertBitDepthsToSymbols)
    for (symbol, &len) in lengths.iter().enumerate() {
        if len > 0 {
            codes[symbol] = HuffmanCode {
                code: reverse_bits_16(len as u32, next_code[len as usize]) as u16,
                length: len,
            };
            next_code[len as usize] += 1;
        }
    }

    codes
}

/// Reverse bits for a code of given length (max 15 bits).
fn reverse_bits_16(num_bits: u32, bits: u32) -> u32 {
    const REVERSED_BITS: [u8; 16] = [
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    ];

    let mut retval = 0u32;
    let mut b = bits;
    let mut i = 0;
    while i < num_bits {
        i += 4;
        retval |= (REVERSED_BITS[(b & 0xf) as usize] as u32) << (16 - i);
        b >>= 4;
    }
    retval >> (16 - num_bits)
}

/// #38 BITDBG: which nested VP8L image the next TREE stores belong to
/// (pairs with libwebp's `g_lbit_img`). Indexes [`ZBIT_IMG_NAMES`].
#[cfg(feature = "__mode_debug")]
pub(crate) static ZBIT_IMG: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "__mode_debug")]
pub(crate) const ZBIT_IMG_NAMES: [&str; 5] =
    ["main", "palette", "entropy", "predictor", "crosscolor"];

/// Write a Huffman tree to the bitstream.
pub fn write_huffman_tree(w: &mut BitWriter, lengths: &[u8]) {
    // #38 bit-level parity trace marker (pairs with LBIT TREE in libwebp).
    #[cfg(feature = "__mode_debug")]
    if std::env::var("BITDBG").is_ok() {
        use core::fmt::Write as _;
        let mut line = alloc::string::String::new();
        let img = ZBIT_IMG_NAMES[ZBIT_IMG.load(core::sync::atomic::Ordering::Relaxed)];
        let _ = write!(line, "ZBIT TREE img={img} nsym={} lens:", lengths.len());
        for (i, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let _ = write!(line, " {i}:{l}");
            }
        }
        std::eprintln!("{line}");
    }

    // Check for trivial cases
    let non_zero: Vec<(usize, u8)> = lengths
        .iter()
        .enumerate()
        .filter(|&(_, &len)| len > 0)
        .map(|(i, &len)| (i, len))
        .collect();

    if non_zero.len() <= 2 && non_zero.iter().all(|(sym, _)| *sym < 256) {
        // Simple tree encoding
        w.write_bit(true); // simple tree flag

        if non_zero.len() == 1 || non_zero.is_empty() {
            // Single symbol (or empty - use symbol 0)
            w.write_bit(false); // 1 symbol (count - 1)
            let symbol = if non_zero.is_empty() {
                0
            } else {
                non_zero[0].0
            };
            // If symbol <= 1, use 1 bit; otherwise use 8 bits
            let is_8bit = symbol > 1;
            w.write_bit(is_8bit);
            if is_8bit {
                w.write_bits(symbol as u64, 8);
            } else {
                w.write_bits(symbol as u64, 1);
            }
        } else {
            // Two symbols
            w.write_bit(true); // 2 symbols (count - 1 = 1)
            let sym0 = non_zero[0].0;
            let sym1 = non_zero[1].0;
            // First symbol: if <= 1 use 1 bit, else 8 bits
            let first_is_8bit = sym0 > 1;
            w.write_bit(first_is_8bit);
            if first_is_8bit {
                w.write_bits(sym0 as u64, 8);
            } else {
                w.write_bits(sym0 as u64, 1);
            }
            // Second symbol always 8 bits
            w.write_bits(sym1 as u64, 8);
        }
    } else {
        // Normal tree encoding
        write_huffman_tree_complex(w, lengths);
    }
}

/// Token for RLE-encoded Huffman tree (matches libwebp's HuffmanTreeToken).
#[derive(Clone, Copy, Default)]
struct HuffmanTreeToken {
    code: u8, // 0-15 for code lengths, 16 = repeat, 17 = repeat 0s (3-10), 18 = repeat 0s (11-138)
    extra_bits: u8, // extra bits for codes 16, 17, 18
}

/// Write a complex Huffman tree using RLE encoding (matches libwebp exactly).
fn write_huffman_tree_complex(w: &mut BitWriter, lengths: &[u8]) {
    let n = lengths.len();

    w.write_bit(false); // not simple

    // Create RLE tokens from code lengths (matches VP8LCreateCompressedHuffmanTree)
    let mut tokens = Vec::with_capacity(n);
    let mut prev_value = 8u8; // Initial value for RLE (matches libwebp)
    let mut i = 0;

    while i < n {
        let value = lengths[i];
        // Count run of same value
        let mut k = i + 1;
        while k < n && lengths[k] == value {
            k += 1;
        }
        let runs = k - i;

        if value == 0 {
            // CodeRepeatedZeros
            code_repeated_zeros(runs, &mut tokens);
        } else {
            // CodeRepeatedValues
            code_repeated_values(runs, &mut tokens, value, prev_value);
            prev_value = value;
        }
        i += runs;
    }

    // Build histogram of tokens (0-18)
    let mut histogram = [0u32; CODE_LENGTH_CODES];
    for token in &tokens {
        histogram[token.code as usize] += 1;
    }

    // Build Huffman code for the code lengths (max depth 7)
    let mut code_length_bitdepth = [0u8; CODE_LENGTH_CODES];
    let mut code_length_codes = [0u16; CODE_LENGTH_CODES];
    build_code_length_huffman(
        &histogram,
        &mut code_length_bitdepth,
        &mut code_length_codes,
    );

    // Store the Huffman tree of Huffman tree (code length code lengths)
    // Throw away trailing zeros (matching StoreHuffmanTreeOfHuffmanTreeToBitMask)
    let mut codes_to_store = CODE_LENGTH_CODES;
    while codes_to_store > 4
        && code_length_bitdepth[CODE_LENGTH_CODE_ORDER[codes_to_store - 1]] == 0
    {
        codes_to_store -= 1;
    }

    w.write_bits((codes_to_store - 4) as u64, 4);
    for &order_idx in CODE_LENGTH_CODE_ORDER[..codes_to_store].iter() {
        w.write_bits(code_length_bitdepth[order_idx] as u64, 3);
    }

    // Clear huffman code if only one symbol (matching ClearHuffmanTreeIfOnlyOneSymbol)
    let symbol_count = code_length_bitdepth.iter().filter(|&&d| d != 0).count();
    if symbol_count <= 1 {
        code_length_bitdepth.fill(0);
        code_length_codes.fill(0);
    }

    // Calculate trimmed length and whether to write it
    // (matches StoreFullHuffmanCode logic)
    let num_tokens = tokens.len();
    let mut trimmed_length = num_tokens;
    let mut trailing_zero_bits = 0u32;

    // Count trailing zeros
    let mut idx = num_tokens;
    while idx > 0 {
        idx -= 1;
        let ix = tokens[idx].code as usize;
        if ix == 0 || ix == 17 || ix == 18 {
            trimmed_length -= 1;
            trailing_zero_bits += code_length_bitdepth[ix] as u32;
            if ix == 17 {
                trailing_zero_bits += 3;
            } else if ix == 18 {
                trailing_zero_bits += 7;
            }
        } else {
            break;
        }
    }

    let write_trimmed_length = trimmed_length > 1 && trailing_zero_bits > 12;
    let length = if write_trimmed_length {
        trimmed_length
    } else {
        num_tokens
    };

    w.write_bit(write_trimmed_length);
    if write_trimmed_length {
        if trimmed_length == 2 {
            w.write_bits(0, 3 + 2); // nbitpairs=1, trimmed_length=2
        } else {
            let nbits = 32 - ((trimmed_length - 2) as u32).leading_zeros();
            let nbitpairs = (nbits as usize).div_ceil(2);
            w.write_bits((nbitpairs - 1) as u64, 3);
            w.write_bits((trimmed_length - 2) as u64, (nbitpairs * 2) as u8);
        }
    }

    // Write the tokens (matching StoreHuffmanTreeToBitMask)
    for token in tokens[..length].iter() {
        let ix = token.code as usize;
        let extra_bits = token.extra_bits;

        w.write_bits(code_length_codes[ix] as u64, code_length_bitdepth[ix]);
        match ix {
            16 => w.write_bits(extra_bits as u64, 2),
            17 => w.write_bits(extra_bits as u64, 3),
            18 => w.write_bits(extra_bits as u64, 7),
            _ => {}
        }
    }
}

/// Encode repeated zero values using codes 0, 17, 18 (matches libwebp's CodeRepeatedZeros).
fn code_repeated_zeros(mut repetitions: usize, tokens: &mut Vec<HuffmanTreeToken>) {
    while repetitions >= 1 {
        if repetitions < 3 {
            for _ in 0..repetitions {
                tokens.push(HuffmanTreeToken {
                    code: 0,
                    extra_bits: 0,
                });
            }
            break;
        } else if repetitions < 11 {
            tokens.push(HuffmanTreeToken {
                code: 17,
                extra_bits: (repetitions - 3) as u8,
            });
            break;
        } else if repetitions < 139 {
            tokens.push(HuffmanTreeToken {
                code: 18,
                extra_bits: (repetitions - 11) as u8,
            });
            break;
        } else {
            tokens.push(HuffmanTreeToken {
                code: 18,
                extra_bits: 0x7f,
            }); // 138 repeated 0s
            repetitions -= 138;
        }
    }
}

/// Encode repeated non-zero values using codes 0-15 and 16 (matches libwebp's CodeRepeatedValues).
fn code_repeated_values(
    mut repetitions: usize,
    tokens: &mut Vec<HuffmanTreeToken>,
    value: u8,
    prev_value: u8,
) {
    if value != prev_value {
        tokens.push(HuffmanTreeToken {
            code: value,
            extra_bits: 0,
        });
        repetitions -= 1;
    }
    while repetitions >= 1 {
        if repetitions < 3 {
            for _ in 0..repetitions {
                tokens.push(HuffmanTreeToken {
                    code: value,
                    extra_bits: 0,
                });
            }
            break;
        } else if repetitions < 7 {
            tokens.push(HuffmanTreeToken {
                code: 16,
                extra_bits: (repetitions - 3) as u8,
            });
            break;
        } else {
            tokens.push(HuffmanTreeToken {
                code: 16,
                extra_bits: 3,
            }); // repeat 6 times
            repetitions -= 6;
        }
    }
}

/// Build Huffman code for code lengths (max depth 7).
fn build_code_length_huffman(
    histogram: &[u32; CODE_LENGTH_CODES],
    depths: &mut [u8; CODE_LENGTH_CODES],
    codes: &mut [u16; CODE_LENGTH_CODES],
) {
    // Build Huffman tree using existing function
    let freq_slice: Vec<u32> = histogram.to_vec();
    let computed_lengths = build_huffman_lengths(&freq_slice, 7);

    // Copy lengths
    depths[..CODE_LENGTH_CODES].copy_from_slice(&computed_lengths[..CODE_LENGTH_CODES]);

    // Generate reversed canonical codes (matching libwebp's ConvertBitDepthsToSymbols)
    let mut depth_count = [0u32; 16];
    for &d in depths.iter() {
        if d > 0 {
            depth_count[d as usize] += 1;
        }
    }

    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for bits in 1..=15 {
        code = (code + depth_count[bits - 1]) << 1;
        next_code[bits] = code;
    }

    for i in 0..CODE_LENGTH_CODES {
        let d = depths[i];
        if d > 0 {
            codes[i] = reverse_bits(d as u32, next_code[d as usize]) as u16;
            next_code[d as usize] += 1;
        }
    }
}

/// Reverse bits (matches libwebp's ReverseBits).
fn reverse_bits(num_bits: u32, bits: u32) -> u32 {
    const REVERSED_BITS: [u8; 16] = [
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    ];

    let mut retval = 0u32;
    let mut b = bits;
    let mut i = 0;
    while i < num_bits {
        i += 4;
        retval |= (REVERSED_BITS[(b & 0xf) as usize] as u32) << (16 - i);
        b >>= 4;
    }
    retval >> (16 - num_bits)
}

/// Write a single-entry Huffman tree (for trivial symbols).
pub fn write_single_entry_tree(w: &mut BitWriter, symbol: usize) {
    w.write_bit(true); // simple tree marker
    w.write_bit(false); // 1 symbol (count - 1)
    // If symbol <= 1, use 1 bit; otherwise use 8 bits
    let is_8bit = symbol > 1;
    w.write_bit(is_8bit);
    if is_8bit {
        w.write_bits(symbol as u64, 8);
    } else {
        w.write_bits(symbol as u64, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn test_build_huffman_16_equal() {
        // 16 equally-likely symbols should each get length 4
        let mut freq = vec![0u32; 256];
        for f in freq[..16].iter_mut() {
            *f = 16;
        }
        let lengths = build_huffman_lengths(&freq, 15);

        // Count how many at each length
        let mut length_counts = [0usize; 16];
        for &len in &lengths {
            if len > 0 {
                length_counts[len as usize] += 1;
            }
        }

        // Verify Kraft inequality
        let kraft: u32 = lengths
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1u32 << (15 - l))
            .sum();
        assert_eq!(kraft, 1u32 << 15);

        // All 16 symbols should have length 4
        assert_eq!(length_counts[4], 16, "Expected 16 symbols with length 4");
    }

    #[test]
    fn test_build_huffman_single() {
        let freq = [0, 0, 100, 0, 0];
        let lengths = build_huffman_lengths(&freq, 15);
        assert_eq!(lengths[2], 1);
        assert_eq!(lengths.iter().filter(|&&l| l > 0).count(), 1);
    }

    #[test]
    fn test_build_huffman_two() {
        let freq = [100, 100, 0, 0, 0];
        let lengths = build_huffman_lengths(&freq, 15);
        assert_eq!(lengths[0], 1);
        assert_eq!(lengths[1], 1);
    }

    #[test]
    fn test_build_huffman_uniform() {
        let freq = [100, 100, 100, 100];
        let lengths = build_huffman_lengths(&freq, 15);
        // Uniform distribution should give length 2 for all, or close to it
        // The algorithm may produce slightly different results depending on tie-breaking
        for &l in &lengths {
            assert!((1..=3).contains(&l), "length {} out of expected range", l);
        }
        // Total should satisfy Kraft inequality
        let kraft: u32 = lengths.iter().map(|&l| 1u32 << (15 - l)).sum();
        assert!(kraft <= (1u32 << 15));
    }

    #[test]
    fn test_build_huffman_skewed() {
        let freq = [1, 10, 100, 1000];
        let lengths = build_huffman_lengths(&freq, 15);
        // Most frequent should have shortest code
        assert!(lengths[3] <= lengths[2]);
        assert!(lengths[2] <= lengths[1]);
        assert!(lengths[1] <= lengths[0]);
    }

    #[test]
    fn test_canonical_codes() {
        let lengths = [2u8, 2, 3, 3];
        let codes = build_huffman_codes(&lengths);

        // Canonical codes (before bit reversal): 00, 01, 100, 101
        // After bit reversal for LSB-first VP8L:
        // 00 (2 bits) -> 00
        // 01 (2 bits) -> 10
        // 100 (3 bits) -> 001
        // 101 (3 bits) -> 101
        assert_eq!(codes[0].code, 0b00);
        assert_eq!(codes[1].code, 0b10);
        assert_eq!(codes[2].code, 0b001);
        assert_eq!(codes[3].code, 0b101);
    }

    #[test]
    fn test_two_queue_huffman_matches_reference_tie_breaking() {
        // Reference O(N^2) sorted-array merge matching libwebp's GenerateOptimalTree.
        fn reference_tree(
            non_zero: &[(usize, u32)],
            count_min: u32,
            limit: u8,
            n: usize,
        ) -> (bool, Vec<u8>) {
            #[derive(Clone, Copy)]
            struct Node {
                total_count: u32,
                value: i32,
                left: i32,
                right: i32,
            }
            let mut lengths = vec![0u8; n];
            let mut tree: Vec<Node> = non_zero
                .iter()
                .map(|&(sym, f)| Node {
                    total_count: f.max(count_min),
                    value: sym as i32,
                    left: -1,
                    right: -1,
                })
                .collect();
            tree.sort_by(|a, b| {
                b.total_count
                    .cmp(&a.total_count)
                    .then(a.value.cmp(&b.value))
            });
            let mut pool = Vec::with_capacity(tree.len() * 2);
            while tree.len() > 1 {
                let last = tree.pop().unwrap();
                let second = tree.pop().unwrap();
                pool.push(last);
                pool.push(second);
                let count = pool[pool.len() - 1].total_count + pool[pool.len() - 2].total_count;
                let k = tree
                    .iter()
                    .position(|n| n.total_count <= count)
                    .unwrap_or(tree.len());
                tree.insert(
                    k,
                    Node {
                        total_count: count,
                        value: -1,
                        left: (pool.len() - 1) as i32,
                        right: (pool.len() - 2) as i32,
                    },
                );
            }
            fn depths(node: &Node, pool: &[Node], lengths: &mut [u8], level: u8) -> u8 {
                if node.left >= 0 {
                    depths(&pool[node.left as usize], pool, lengths, level + 1).max(depths(
                        &pool[node.right as usize],
                        pool,
                        lengths,
                        level + 1,
                    ))
                } else {
                    lengths[node.value as usize] = level.max(1);
                    level
                }
            }
            let ok = if tree.len() == 1 {
                depths(&tree[0], &pool, &mut lengths, 0) <= limit
            } else {
                true
            };
            (ok, lengths)
        }

        let mut seed = 0x1357_9bdfu32;
        let cases: Vec<Vec<u32>> = vec![
            // Heavy internal-node and leaf ties (like alpha checker probe).
            vec![1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 16],
            vec![3; 27],
            // Fibonacci-like (triggers depth > 15 and count_min doubling).
            (0..32).map(|i| 1u32 << (i / 2)).collect(),
            // Large 1304-symbol alphabet (cache_bits = 10) with many ties.
            (0..1304)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let r = seed >> 24;
                    if r < 64 {
                        0
                    } else if r < 180 {
                        1 + (r & 7)
                    } else {
                        10 + ((seed >> 16) & 0xff)
                    }
                })
                .collect(),
        ];

        for (ci, freq) in cases.iter().enumerate() {
            let nz: Vec<(usize, u32)> = freq
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f > 0)
                .map(|(i, &f)| (i, f))
                .collect();
            for &count_min in &[1u32, 2, 4, 8] {
                let (ref_ok, ref_lens) = reference_tree(&nz, count_min, 15, freq.len());
                let mut got_lens = vec![0u8; freq.len()];
                let got_ok = generate_tree_with_min_count(freq, &nz, count_min, 15, &mut got_lens);
                assert_eq!(got_ok, ref_ok, "case {ci} count_min={count_min} ok");
                assert_eq!(got_lens, ref_lens, "case {ci} count_min={count_min} lens");
            }
        }
    }
}
