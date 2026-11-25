//! Hierarchical 3-tier landmark spans (sentence / word / byte) and analog window curriculum.

use super::connected_state::State;

/// Recent full-resolution byte suffix kept unpooled under `prefix_landmark`.
pub(super) const RECENT_BYTES: usize = 128;
/// Word-level landmark horizon behind the newest byte; older bytes pool by sentence boundary.
const WORD_HORIZON: usize = 1024;
/// Maximum raw byte window when hierarchical `prefix_landmark` is active.
pub(super) const MAX_LANDMARK_BYTES: usize = 4096;

/// 3-tier hierarchical spans: sentence-pooled (`0..sent_end`), word-pooled (`sent_end..word_end`),
/// and 1-byte (`word_end..len`).
pub(super) fn spans(bytes: &[u8], recent: usize) -> Vec<(usize, usize)> {
    let word_end = bytes.len().saturating_sub(recent);
    let sent_end = bytes.len().saturating_sub(WORD_HORIZON).min(word_end);
    let mut out = Vec::with_capacity(sent_end / 40 + (word_end - sent_end) / 4 + recent + 2);
    let mut start = 0;
    for (i, &b) in bytes[..sent_end].iter().enumerate() {
        if matches!(b, b'.' | b'!' | b'?' | b'\n' | b';' | 0x03) {
            out.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < sent_end {
        out.push((start, sent_end));
        start = sent_end;
    }
    for (i, &b) in bytes[sent_end..word_end].iter().enumerate() {
        let pos = sent_end + i;
        if b <= b' ' || b.is_ascii_punctuation() {
            out.push((start, pos + 1));
            start = pos + 1;
        }
    }
    if start < word_end {
        out.push((start, word_end));
    }
    for i in word_end..bytes.len() {
        out.push((i, i + 1));
    }
    out
}

/// Continuous (analog) loss-adaptive suffix of `full` in `[128, full]`: `128 + (full - 128) * u^exp`,
/// `exp` shifting smoothly from `2.5` (`baseline >= 4`) to `0.5` (`baseline -> 2`).
pub(super) fn slice_for_step(state: &State, full: Vec<u8>) -> Vec<u8> {
    if !state.options.window_curriculum || full.len() <= RECENT_BYTES {
        return full;
    }
    let progress = ((4.0 - f64::from(state.baseline)) / 2.0).clamp(0.0, 1.0);
    let exponent = 2.5 - 2.0 * progress;
    let draw = (super::tuning::hash(state.seed, &[state.anchors, 0x5749_4e44]) >> 11) as f64
        / (1u64 << 53) as f64;
    let keep = (RECENT_BYTES as f64 + (full.len() - RECENT_BYTES) as f64 * draw.powf(exponent))
        .round() as usize;
    full[full.len() - keep.min(full.len())..].to_vec()
}
