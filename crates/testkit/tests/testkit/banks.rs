//! Wavefronts of warp accesses whose conflicts are known.

use ptxc_core::ByteOffset;
use ptxc_testkit::banks::{AccessWidth, WARP_LANES, wavefronts};

/// Lane `l` at byte `address(l)`.
fn warp(address: impl Fn(u64) -> u64) -> [ByteOffset; WARP_LANES] {
    std::array::from_fn(|lane| ByteOffset::new(address(u64::try_from(lane).unwrap())))
}

/// A warp writing 4 columns of 8 rows of an f32 tile with rows
/// `row_words` long, down each column, as the CUDA-core rule's fill of a
/// transposed operand does: lane `l` at row `l % 8` of column `l / 8`.
fn down_columns(row_words: u64) -> [ByteOffset; WARP_LANES] {
    warp(|lane| 4 * ((lane % 8) * row_words + lane / 8))
}

fn count(addresses: &[ByteOffset; WARP_LANES], width: AccessWidth) -> usize {
    wavefronts(addresses, width).get()
}

#[test]
fn consecutive_words_take_one_wavefront() {
    assert_eq!(count(&warp(|lane| 4 * lane), AccessWidth::Four), 1);
}

#[test]
fn lanes_reading_one_word_share_it() {
    assert_eq!(count(&warp(|_| 64), AccessWidth::Four), 1);
}

#[test]
fn words_128_bytes_apart_fall_in_one_bank_and_take_one_wavefront_each() {
    assert_eq!(count(&warp(|lane| 128 * lane), AccessWidth::Four), 32);
}

#[test]
fn sixteen_lanes_reading_every_fourth_word_conflict_two_ways() {
    // Lanes 8 apart read words 32 apart, in one bank; lanes 16 apart, one word.
    assert_eq!(count(&warp(|lane| 16 * (lane % 16)), AccessWidth::Four), 2);
}

#[test]
fn consecutive_8_byte_accesses_take_one_wavefront_a_half_warp() {
    assert_eq!(count(&warp(|lane| 8 * lane), AccessWidth::Eight), 2);
}

#[test]
fn consecutive_16_byte_accesses_take_one_wavefront_a_quarter_warp() {
    assert_eq!(count(&warp(|lane| 16 * lane), AccessWidth::Sixteen), 4);
}

#[test]
fn sixteen_byte_accesses_32_bytes_apart_take_two_wavefronts_a_quarter_warp() {
    assert_eq!(count(&warp(|lane| 32 * lane), AccessWidth::Sixteen), 8);
}

#[test]
fn a_quarter_warp_reading_one_vector_shares_it() {
    assert_eq!(count(&warp(|lane| 16 * (lane / 8)), AccessWidth::Sixteen), 4);
}

#[test]
fn writing_down_the_columns_of_64_word_rows_conflicts_8_ways() {
    assert_eq!(count(&down_columns(64), AccessWidth::Four), 8);
}

#[test]
fn writing_down_the_columns_of_rows_padded_by_4_words_takes_one_wavefront() {
    assert_eq!(count(&down_columns(68), AccessWidth::Four), 1);
}

#[test]
fn a_conflict_free_access_takes_one_wavefront_a_phase() {
    let fewest = [AccessWidth::Four, AccessWidth::Eight, AccessWidth::Sixteen]
        .map(|width| width.fewest_wavefronts().get());

    assert_eq!(fewest, [1, 2, 4]);
}
