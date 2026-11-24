//! EXPERIMENT causal short-conv prefix rows: each row adds a learned depthwise linear mix of
//! preceding byte embeddings before RMS normalization, with exact gradients.

use super::connected_adam as adam;
use super::connected_config::{CreditMode, Options};
use super::connected_state::State;
use super::geometry::Geometry;
use super::tuning::Latent;
use anyhow::{ensure, Result};

/// Default 3-lag offsets (4-byte local receptive field).
pub(super) const NARROW_OFFSETS: [usize; 3] = [1, 2, 3];
/// Dilated 8-lag offsets (17-byte ~3-4 word phrase receptive field).
pub(super) const WIDE_OFFSETS: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

/// Serde skip: the default (off) stays out of options identity and serialization.
pub(super) fn is_off(value: &bool) -> bool {
    !*value
}

/// Active lag offsets for `options`.
pub(super) fn offsets(options: &Options) -> &'static [usize] {
    if options.prefix_conv_wide {
        &WIDE_OFFSETS
    } else {
        &NARROW_OFFSETS
    }
}

/// Resolves lag offsets from a weight vector length and model width.
pub(super) fn offsets_for_len(weights_len: usize, width: usize) -> Result<&'static [usize]> {
    if weights_len == NARROW_OFFSETS.len() * width {
        Ok(&NARROW_OFFSETS)
    } else if weights_len == WIDE_OFFSETS.len() * width {
        Ok(&WIDE_OFFSETS)
    } else {
        anyhow::bail!("prefix conv weight shape mismatch")
    }
}

/// Admission: `anchor_exact` only, and mutually exclusive with `context_rows` and `shared` so the
/// pilot stays attributable. `prefix_conv_wide` requires `prefix_conv`.
pub(super) fn validate_options(options: &Options) -> Result<()> {
    ensure!(
        !options.prefix_conv_wide || options.prefix_conv,
        "connected prefix_conv_wide requires prefix_conv"
    );
    if !options.prefix_conv {
        return Ok(());
    }
    ensure!(
        options.credit_mode == CreditMode::AnchorExact,
        "connected prefix_conv requires credit_mode anchor_exact"
    );
    ensure!(
        !options.context_rows,
        "connected prefix_conv refuses context_rows (keeps the pilot attributable)"
    );
    ensure!(
        options.shared.is_none(),
        "connected prefix_conv refuses connected.shared (keeps the pilot attributable)"
    );
    Ok(())
}

/// A fresh zero-initialized depthwise conv master (`lags * width` weights) when `prefix_conv` is
/// enabled; at step 0 the forward pass is bit-exact with raw prefix rows.
pub(super) fn fresh(geometry: Geometry, options: &Options) -> Option<Latent> {
    options.prefix_conv.then(|| {
        let len = offsets(options).len() * geometry.width;
        Latent {
            weights: vec![0.0; len],
            moments: vec![0.0; 2 * len],
            step: 0,
        }
    })
}

/// Current depthwise conv weights (`lags * width`), or `None` when off.
pub(super) fn weights(conv: &Option<Latent>) -> Option<&[f32]> {
    conv.as_ref().map(|latent| latent.weights.as_slice())
}

/// One AdamW step of the depthwise conv weights on the shared anchor clock (no-op when off).
pub(super) fn step(
    conv: &mut Option<Latent>,
    gradient: Option<&[f32]>,
    rate: f64,
    options: &Options,
) -> Result<()> {
    if let (Some(latent), Some(gradient)) = (conv, gradient) {
        super::connected_update::apply_vector(latent, gradient, rate, options)?;
    }
    Ok(())
}

/// Present exactly when the option is; finite `lags * width` master whose Adam clock tracks
/// `anchors`.
pub(super) fn validate(state: &State) -> Result<()> {
    ensure!(
        state.prefix_conv.is_some() == state.options.prefix_conv,
        "connected prefix_conv/options mismatch"
    );
    if let Some(latent) = &state.prefix_conv {
        let expected = offsets(&state.options).len() * state.geometry.width;
        adam::validate(latent, expected)?;
        ensure!(
            latent.step == state.anchors,
            "connected prefix_conv step mismatch"
        );
    }
    Ok(())
}

/// Builds a prefix with a learned depthwise causal short conv over preceding byte embeddings
/// before RMS normalization.
pub(super) fn build_prefix(
    shared: &super::shared::Shared,
    bytes: &[u8],
    weights: &[f32],
) -> Result<super::shared::Prefix> {
    let d = shared.geometry.width;
    let lags = offsets_for_len(weights.len(), d)?;
    super::norm::vector(weights, lags.len() * d)?;
    ensure!(
        (1..=shared.geometry.context).contains(&bytes.len()),
        "invalid visible prefix length"
    );
    let mut memory = Vec::with_capacity(bytes.len() * d);
    let mut inverse = Vec::with_capacity(bytes.len());
    let mut columns = Vec::with_capacity(bytes.len());
    for &byte in bytes {
        columns.push(shared.embedding_column(usize::from(byte))?);
    }
    for (position, base) in columns.iter().enumerate() {
        let mut column = base.clone();
        super::positions::add(position, &mut column)?;
        for (tap, &lag) in lags.iter().enumerate() {
            if let Some(prev) = position.checked_sub(lag) {
                let w = &weights[tap * d..(tap + 1) * d];
                let p = &columns[prev];
                for j in 0..d {
                    column[j] += w[j] * p[j];
                }
            }
        }
        let row = super::norm::rms(&column)?;
        memory.extend(row.values);
        inverse.push(row.inverse);
    }
    Ok(super::shared::Prefix {
        bytes: bytes.to_vec(),
        memory,
        inverse,
        shared_version: shared.version,
        gated_states: None,
        conv_weights: Some(weights.to_vec()),
    })
}

/// Accumulates the causal short-conv gradients into `gradient` (E) and `conv_grad` for row `i`.
pub(super) fn add_row_gradient(
    shared: &super::shared::Shared,
    bytes: &[u8],
    i: usize,
    row: &[f32],
    weights: &[f32],
    gradient: &mut [f32],
    conv_grad: &mut [f32],
) -> Result<()> {
    let d = shared.geometry.width;
    let lags = offsets_for_len(weights.len(), d)?;
    for (tap, &lag) in lags.iter().enumerate() {
        if let Some(prev) = i.checked_sub(lag) {
            let prev_byte = usize::from(bytes[prev]);
            let prev_col = shared.embedding_column(prev_byte)?;
            let offset = tap * d;
            for j in 0..d {
                gradient[j * super::geometry::VOCAB + prev_byte] += weights[offset + j] * row[j];
                conv_grad[offset + j] += prev_col[j] * row[j];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "connected_prefix_conv_contracts.rs"]
mod contracts;
