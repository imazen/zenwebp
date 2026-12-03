use alloc::boxed::Box;
use alloc::vec::Vec;

use whereat::{At, at};

use super::internal_error::InternalDecodeError;
use super::lossless::BitReader;

const MAX_ALLOWED_CODE_LENGTH: usize = 15;

/// Primary lookup table width in bits.
///
/// 9 bits (512 entries = 1 KiB per non-single tree) fits 4 active trees of a
/// Huffman group comfortably in L1d while hitting the primary table on >99% of
/// symbols even on high-entropy photographic streams.
const PRIMARY_BITS: u8 = 9;
const PRIMARY_SIZE: usize = 1 << PRIMARY_BITS;
const PRIMARY_MASK: usize = PRIMARY_SIZE - 1;

/// Fixed-size primary lookup table (eliminates per-lookup bounds checks).
pub(crate) type PrimaryTable = [u16; PRIMARY_SIZE];

#[derive(Clone, Debug)]
enum HuffmanTreeInner {
    Single(u16),
    Tree {
        primary_table: Box<PrimaryTable>,
        secondary_table: Vec<u16>,
    },
}

/// Huffman tree
#[derive(Clone, Debug)]
pub(crate) struct HuffmanTree(HuffmanTreeInner);

impl Default for HuffmanTree {
    fn default() -> Self {
        Self(HuffmanTreeInner::Single(0))
    }
}

impl HuffmanTree {
    /// Return the next code, or if the codeword is already all ones (which is the final code), return
    /// the same code again.
    fn next_codeword(mut codeword: u16, table_size: u16) -> u16 {
        if codeword == table_size - 1 {
            return codeword;
        }

        let adv = (u16::BITS - 1) - (codeword ^ (table_size - 1)).leading_zeros();
        let bit = 1 << adv;
        codeword &= bit - 1;
        codeword |= bit;
        codeword
    }

    /// Builds a tree implicitly, just from code lengths.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn build_implicit(code_lengths: &[u16]) -> Result<Self, At<InternalDecodeError>> {
        // Count symbols and build histogram
        let mut num_symbols = 0;
        let mut histogram = [0; MAX_ALLOWED_CODE_LENGTH + 1];
        for &length in code_lengths.iter() {
            histogram[usize::from(length)] += 1;
            if length != 0 {
                num_symbols += 1;
            }
        }

        // Handle special cases
        if num_symbols == 0 {
            return Err(at!(InternalDecodeError::HuffmanError));
        } else if num_symbols == 1 {
            let root_symbol = code_lengths.iter().position(|&x| x != 0).unwrap() as u16;
            return Ok(Self::build_single_node(root_symbol));
        }

        // Determine the maximum code length.
        let mut max_length = MAX_ALLOWED_CODE_LENGTH;
        while max_length > 1 && histogram[max_length] == 0 {
            max_length -= 1;
        }

        // Sort symbols by code length. Given the histogram, we can determine the starting offset
        // for each code length.
        let mut offsets = [0; 16];
        let mut codespace_used = 0;
        offsets[1] = histogram[0];
        for i in 1..max_length {
            offsets[i + 1] = offsets[i] + histogram[i];
            codespace_used = (codespace_used << 1) + histogram[i];
        }
        codespace_used = (codespace_used << 1) + histogram[max_length];

        // Confirm that the huffman tree is valid
        if codespace_used != (1 << max_length) {
            return Err(at!(InternalDecodeError::HuffmanError));
        }

        // Allocate fixed-size primary table directly on the heap (zero stack copy, fallible).
        let mut primary_table: Box<PrimaryTable> = bytemuck::allocation::try_zeroed_box()
            .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;

        // Sort the symbols by code length.
        let mut next_index = offsets;
        let mut sorted_symbols: Vec<u16> = bytemuck::allocation::try_zeroed_vec(code_lengths.len())
            .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
        for symbol in 0..code_lengths.len() {
            let length = code_lengths[symbol];
            sorted_symbols[next_index[length as usize]] = symbol as u16;
            next_index[length as usize] += 1;
        }

        let mut codeword = 0u16;
        let mut i = histogram[0];

        // Populate the primary decoding table up to min(max_length, PRIMARY_BITS),
        // then replicate to fill all PRIMARY_SIZE slots so lookups never need a runtime mask.
        let primary_bits = usize::from(PRIMARY_BITS);
        let used_primary_bits = max_length.min(primary_bits);
        for length in 1..=used_primary_bits {
            let current_table_end = 1usize << length;

            for _ in 0..histogram[length] {
                let symbol = sorted_symbols[i];
                i += 1;

                let entry = ((length as u16) << 12) | symbol;
                primary_table[codeword as usize] = entry;

                codeword = Self::next_codeword(codeword, current_table_end as u16);
            }

            if length < used_primary_bits {
                primary_table.copy_within(0..current_table_end, current_table_end);
            }
        }
        // Replicate remaining doublings when max_length < PRIMARY_BITS.
        let mut filled = 1usize << used_primary_bits;
        while filled < PRIMARY_SIZE {
            primary_table.copy_within(0..filled, filled);
            filled <<= 1;
        }

        // Populate the secondary decoding table.
        let mut secondary_table = Vec::new();
        if max_length > primary_bits {
            let primary_table_mask = (PRIMARY_SIZE - 1) as u16;
            let mut subtable_start = 0;
            let mut subtable_prefix = !0;
            for length in (primary_bits + 1)..=max_length {
                let subtable_size = 1 << (length - primary_bits);
                for _ in 0..histogram[length] {
                    if codeword & primary_table_mask != subtable_prefix {
                        subtable_prefix = codeword & primary_table_mask;
                        subtable_start = secondary_table.len();
                        primary_table[subtable_prefix as usize] =
                            ((length as u16) << 12) | subtable_start as u16;
                        secondary_table
                            .try_reserve(subtable_size)
                            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
                        secondary_table.resize(subtable_start + subtable_size, 0);
                    }

                    let symbol = sorted_symbols[i];
                    i += 1;

                    secondary_table[subtable_start + (codeword >> primary_bits) as usize] =
                        (symbol << 4) | (length as u16);
                    codeword = Self::next_codeword(codeword, 1 << length);
                }

                if length < max_length && codeword & primary_table_mask == subtable_prefix {
                    let extra = secondary_table.len() - subtable_start;
                    secondary_table
                        .try_reserve(extra)
                        .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
                    secondary_table.extend_from_within(subtable_start..);
                    primary_table[subtable_prefix as usize] =
                        (((length + 1) as u16) << 12) | subtable_start as u16;
                }
            }
        }

        // Ensure indexes into the secondary table fit in 12 bits.
        if secondary_table.len() > 4096 {
            return Err(at!(InternalDecodeError::HuffmanError));
        }

        Ok(Self(HuffmanTreeInner::Tree {
            primary_table,
            secondary_table,
        }))
    }

    pub(crate) const fn build_single_node(symbol: u16) -> Self {
        Self(HuffmanTreeInner::Single(symbol))
    }

    pub(crate) fn build_two_node(zero: u16, one: u16) -> Result<Self, At<InternalDecodeError>> {
        let mut primary_table: Box<PrimaryTable> = bytemuck::allocation::try_zeroed_box()
            .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
        let e0 = (1u16 << 12) | zero;
        let e1 = (1u16 << 12) | one;
        for pair in primary_table.as_chunks_mut::<2>().0 {
            pair[0] = e0;
            pair[1] = e1;
        }
        Ok(Self(HuffmanTreeInner::Tree {
            primary_table,
            secondary_table: Vec::new(),
        }))
    }

    /// Heap bytes owned by this Huffman tree (primary + secondary tables).
    #[inline]
    pub(crate) fn heap_bytes(&self) -> usize {
        match &self.0 {
            HuffmanTreeInner::Single(_) => 0,
            HuffmanTreeInner::Tree {
                secondary_table, ..
            } => {
                core::mem::size_of::<PrimaryTable>()
                    + secondary_table.capacity() * core::mem::size_of::<u16>()
            }
        }
    }

    #[inline(always)]
    pub(crate) const fn single_symbol(&self) -> Option<u16> {
        match self.0 {
            HuffmanTreeInner::Single(s) => Some(s),
            HuffmanTreeInner::Tree { .. } => None,
        }
    }

    #[inline(always)]
    pub(crate) const fn is_single_node(&self) -> bool {
        matches!(self.0, HuffmanTreeInner::Single(_))
    }

    /// Borrow primary and secondary tables directly when this is not a single-symbol tree.
    #[inline(always)]
    pub(crate) fn as_table(&self) -> Option<(&PrimaryTable, &[u16])> {
        match &self.0 {
            HuffmanTreeInner::Tree {
                primary_table,
                secondary_table,
            } => Some((primary_table, secondary_table)),
            HuffmanTreeInner::Single(_) => None,
        }
    }

    /// Returns the maximum code length (number of bits) used in this tree.
    pub(crate) fn max_code_bits(&self) -> u8 {
        match &self.0 {
            HuffmanTreeInner::Single(_) => 0,
            HuffmanTreeInner::Tree {
                primary_table,
                secondary_table,
            } => {
                if secondary_table.is_empty() {
                    let mut max_bits = 0u8;
                    for &entry in primary_table.iter() {
                        let bits = (entry >> 12) as u8;
                        if bits > max_bits {
                            max_bits = bits;
                        }
                    }
                    max_bits
                } else {
                    PRIMARY_BITS + 1
                }
            }
        }
    }

    /// Get symbol and bits for a given bit pattern from the primary table.
    #[inline(always)]
    pub(crate) fn decode_primary(&self, bits: u16) -> (u16, u8) {
        match &self.0 {
            HuffmanTreeInner::Tree { primary_table, .. } => {
                let entry = primary_table[(bits as usize) & PRIMARY_MASK];
                (entry & 0xfff, (entry >> 12) as u8)
            }
            HuffmanTreeInner::Single(symbol) => (*symbol, 0),
        }
    }

    /// Pure secondary-table lookup returning `(symbol, bits_consumed)`.
    ///
    /// Takes no `&mut BitReader` so callers keep `(buf, nbits, pos)` pinned in
    /// CPU registers across hot decode loops without spilling to memory.
    #[inline(never)]
    #[cold]
    fn lookup_secondary(secondary_table: &[u16], v: u16, primary_table_entry: u16) -> (u16, u8) {
        let length = primary_table_entry >> 12;
        let mask = (1u16 << (length - u16::from(PRIMARY_BITS))) - 1;
        let secondary_index = ((primary_table_entry & 0xfff) as usize)
            + (((v >> PRIMARY_BITS) as usize) & (mask as usize));
        let secondary_entry = secondary_table[secondary_index];
        (secondary_entry >> 4, (secondary_entry & 0xf) as u8)
    }

    #[inline(never)]
    #[cold]
    fn read_symbol_slowpath_checked(
        secondary_table: &[u16],
        v: u16,
        primary_table_entry: u16,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<u16, InternalDecodeError> {
        let (sym, bits) = Self::lookup_secondary(secondary_table, v, primary_table_entry);
        bit_reader.consume(bits)?;
        Ok(sym)
    }

    /// Checked symbol read (used in header/table parsing and the EOF tail).
    pub(crate) fn read_symbol(
        &self,
        bit_reader: &mut BitReader<'_>,
    ) -> Result<u16, InternalDecodeError> {
        match &self.0 {
            HuffmanTreeInner::Tree {
                primary_table,
                secondary_table,
            } => {
                let v = bit_reader.peek_full() as u16;
                let entry = primary_table[(v as usize) & PRIMARY_MASK];
                let bits = (entry >> 12) as u8;
                if bits <= PRIMARY_BITS {
                    bit_reader.consume(bits)?;
                    return Ok(entry & 0xfff);
                }
                Self::read_symbol_slowpath_checked(secondary_table, v, entry, bit_reader)
            }
            HuffmanTreeInner::Single(symbol) => Ok(*symbol),
        }
    }

    /// Unchecked fast symbol read directly on local `(buf, nbits)` registers.
    /// Caller guarantees `*nbits >= 15`.
    #[inline(always)]
    pub(crate) fn read_symbol_bits(&self, buf: &mut u64, nbits: &mut u8) -> u16 {
        match &self.0 {
            HuffmanTreeInner::Tree {
                primary_table,
                secondary_table,
            } => read_table_bits(primary_table, secondary_table, buf, nbits),
            HuffmanTreeInner::Single(symbol) => *symbol,
        }
    }

    /// Unchecked fast symbol read when caller guarantees `bit_reader.nbits >= 15`.
    #[inline(always)]
    pub(crate) fn read_symbol_unchecked(&self, bit_reader: &mut BitReader<'_>) -> u16 {
        match &self.0 {
            HuffmanTreeInner::Tree {
                primary_table,
                secondary_table,
            } => read_table_unchecked(primary_table, secondary_table, bit_reader),
            HuffmanTreeInner::Single(symbol) => *symbol,
        }
    }
}

/// Primary-table lookup directly on local `(buf, nbits)` registers (no `&mut BitReader`).
/// Caller guarantees `*nbits >= 15`.
#[inline(always)]
pub(crate) fn read_table_bits(
    primary_table: &PrimaryTable,
    secondary_table: &[u16],
    buf: &mut u64,
    nbits: &mut u8,
) -> u16 {
    let v = *buf as u16;
    let entry = primary_table[(v as usize) & PRIMARY_MASK];
    let bits = (entry >> 12) as u8;
    if bits <= PRIMARY_BITS {
        *buf >>= bits;
        *nbits -= bits;
        entry & 0xfff
    } else {
        let (sym, sec_bits) = HuffmanTree::lookup_secondary(secondary_table, v, entry);
        *buf >>= sec_bits;
        *nbits -= sec_bits;
        sym
    }
}

/// Branchless primary-table lookup without enum dispatch or EOF checks.
/// Caller guarantees `bit_reader.nbits >= 15`.
#[inline(always)]
fn read_table_unchecked(
    primary_table: &PrimaryTable,
    secondary_table: &[u16],
    bit_reader: &mut BitReader<'_>,
) -> u16 {
    let mut buf = bit_reader.buffer;
    let mut nbits = bit_reader.nbits;
    let sym = read_table_bits(primary_table, secondary_table, &mut buf, &mut nbits);
    bit_reader.buffer = buf;
    bit_reader.nbits = nbits;
    sym
}
