//! Expert banks and expert placement: what the runtime exposes about the
//! routed expert banks of a MoE model and where the placement fields of
//! [`super::Engine`] land.
//!
//! The placement is an inference option passed beside the geometry, never part
//! of it: [`EngineOptions`] carries it to the constructor, and a different
//! placement is a different set of resident weights rather than a different
//! request.

use std::path::Path;

use retrograd_core::{
    ExpertBank, ExpertCacheGroupStats, ExpertCachePathStats, ExpertCacheStats, ExpertPlacement,
    ExpertPlacementMode, TensorDtype,
};
use retrograd_ffi as ffi;

use crate::{EngineError, ffi_out_vec, path_to_cstring, probe::fixed_name, runtime_error};

/// Options of an [`super::Engine`] beside its geometry: the expert placement
/// of the loaded model. The default is `device` - every tensor follows the
/// device offload, exactly the historical behaviour.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EngineOptions {
    pub experts: ExpertPlacement,
}

/// Maps a resolved placement to the three wire fields of `retro_engine_config`.
pub(crate) fn expert_placement_to_ffi(experts: &ExpertPlacement) -> (std::ffi::c_int, u32, u64) {
    let placement = match experts.mode {
        ExpertPlacementMode::Device => ffi::RETRO_EXPERT_PLACEMENT_DEVICE,
        ExpertPlacementMode::Host => ffi::RETRO_EXPERT_PLACEMENT_HOST,
    };
    (placement, experts.host_layers, experts.device_cache_bytes)
}

/// The expert banks of a GGUF, read through the runtime's tensor inventory,
/// with the flags saying whether the model is a MoE at all and whether its
/// architecture is validated for explicit expert placement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertBanks {
    /// The model has at least one expert bank.
    pub moe: bool,
    /// The architecture is on the validated list: every bank of every layer is
    /// a single `ffn_*_exps` bank.
    pub validated: bool,
    pub banks: Vec<ExpertBank>,
}

fn bank_from_ffi(desc: &ffi::RetroExpertBankDesc) -> ExpertBank {
    ExpertBank {
        layer: desc.layer,
        role: fixed_name(&desc.role),
        name: fixed_name(&desc.tensor.name),
        ne: desc.tensor.ne,
        dtype: TensorDtype::from_ggml_name(&fixed_name(&desc.tensor.type_name)),
        n_bytes: desc.tensor.n_bytes,
    }
}

/// Reads the expert banks of the GGUF at `path` without loading any weight: the
/// model is opened mapped and host-only. This is the inventory a placement
/// decision or a validation is taken against before a model is loaded.
pub fn read_expert_banks(model_path: impl AsRef<Path>) -> Result<ExpertBanks, EngineError> {
    let c_path = path_to_cstring(model_path.as_ref())?;
    let mut flags = 0_u32;
    let mut count = 0_usize;
    // SAFETY: the size probe writes only `flags` and `count`.
    let code = unsafe {
        ffi::retro_read_expert_banks(
            c_path.as_ptr(),
            &mut flags,
            std::ptr::null_mut(),
            0,
            &mut count,
        )
    };
    if code != 0 {
        return Err(EngineError::Runtime(ffi::last_error()));
    }
    // SAFETY: `count` entries are initialized by the runtime on success.
    let banks = unsafe {
        ffi_out_vec(count, |out| {
            let mut written = 0_usize;
            let code =
                ffi::retro_read_expert_banks(c_path.as_ptr(), &mut flags, out, count, &mut written);
            if code != 0 {
                return Err(runtime_error());
            }
            Ok(written)
        })?
    };
    Ok(ExpertBanks {
        moe: flags & ffi::RETRO_EXPERT_BANKS_MOE != 0,
        validated: flags & ffi::RETRO_EXPERT_BANKS_VALIDATED != 0,
        banks: banks.iter().map(bank_from_ffi).collect(),
    })
}

impl super::Engine {
    /// The expert banks of this engine's loaded model, in the same order as
    /// [`read_expert_banks`] on its path.
    pub fn expert_banks(&self) -> Result<Vec<ExpertBank>, EngineError> {
        let mut count = 0_usize;
        // SAFETY: the size probe writes only `count`.
        let code = unsafe {
            ffi::retro_engine_expert_banks(self.raw.as_ptr(), std::ptr::null_mut(), 0, &mut count)
        };
        if code != 0 {
            return Err(EngineError::Runtime(ffi::last_error()));
        }
        // SAFETY: `count` entries are initialized by the runtime on success.
        Ok(unsafe {
            ffi_out_vec(count, |out| {
                let mut written = 0_usize;
                let code =
                    ffi::retro_engine_expert_banks(self.raw.as_ptr(), out, count, &mut written);
                if code != 0 {
                    return Err(runtime_error());
                }
                Ok(written)
            })?
        }
        .iter()
        .map(bank_from_ffi)
        .collect())
    }

    /// Read-only counters of this engine context's MoE expert device cache,
    /// monotonic since the context was created; all zero when the context was
    /// built without a cache.
    pub fn expert_stats(&self) -> Result<ExpertCacheStats, EngineError> {
        let mut stats = ffi::RetroExpertCacheStats::default();
        // SAFETY: the `Engine` invariant holds and `stats` is a valid out-pointer.
        let code = unsafe { ffi::retro_engine_expert_stats(self.raw.as_ptr(), &mut stats) };
        if code != 0 {
            return Err(EngineError::Runtime(ffi::last_error()));
        }
        let path = |raw: ffi::RetroExpertCachePathStats| ExpertCachePathStats {
            hits: raw.hits,
            misses: raw.misses,
            bytes: raw.bytes,
        };
        let n_groups = usize::try_from(stats.n_groups)
            .ok()
            .filter(|n| *n <= stats.groups.len())
            .unwrap_or(0);
        Ok(ExpertCacheStats {
            small: path(stats.small),
            large: path(stats.large),
            copy: path(stats.copy),
            pin: path(stats.pin),
            pin_revoked: stats.pin_revoked,
            groups: stats.groups[..n_groups]
                .iter()
                .map(|group| ExpertCacheGroupStats {
                    n_slots: group.n_slots,
                    n_layers: group.n_layers,
                    n_expert: group.n_expert,
                    device_bytes: group.device_bytes,
                    n_pinned: group.n_pinned,
                    pin_limit: group.pin_limit,
                })
                .collect(),
        })
    }
}

/// Counts for the expert IDs that index one bank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertRouteBank {
    pub bank: ExpertBank,
    pub counts: Vec<u32>,
}

/// A snapshot since telemetry was enabled or the counters were reset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertRouteCounts {
    pub banks: Vec<ExpertRouteBank>,
    /// Number of layer micro-batches observed by the slot planner, copy
    /// callback, and explicit readback, respectively.
    pub paths: [u64; 3],
}

/// What the paging advice of the mapped expert banks covers; all zero while it
/// is off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertAdviseStats {
    /// Bank bytes the kernel reads without readahead.
    pub bank_bytes: u64,
    /// Dense weight bytes mapped beside the banks and locked in memory.
    pub locked_bytes: u64,
    /// Dense weight bytes the lock was refused for (memlock limit).
    pub lock_failed_bytes: u64,
    /// Prefetch hints issued for the experts a layer was about to copy.
    pub willneed_calls: u64,
    pub willneed_bytes: u64,
}

impl super::Engine {
    /// Turns the paging advice of the expert banks on or off. It needs a
    /// validated MoE whose banks are mapped from the file (host placement), and
    /// a platform with `madvise`; otherwise it is refused. It changes no
    /// computed value: only how the kernel pages the banks in.
    pub fn set_expert_advise(&mut self, enable: bool) -> retrograd_core::Result<()> {
        // SAFETY: the engine is live and exclusively borrowed.
        match unsafe { ffi::retro_engine_expert_advise(self.raw.as_ptr(), enable.into()) } {
            0 => Ok(()),
            -2 => Err(retrograd_core::Error::invalid(ffi::last_error())),
            _ => Err(runtime_error()),
        }
    }

    pub fn expert_advise_stats(&self) -> Result<ExpertAdviseStats, EngineError> {
        let mut stats = ffi::RetroExpertAdviseStats::default();
        // SAFETY: `stats` is a valid out-parameter of the declared layout.
        let code = unsafe { ffi::retro_engine_expert_advise_stats(self.raw.as_ptr(), &mut stats) };
        if code != 0 {
            return Err(EngineError::Runtime(ffi::last_error()));
        }
        Ok(ExpertAdviseStats {
            bank_bytes: stats.bank_bytes,
            locked_bytes: stats.locked_bytes,
            lock_failed_bytes: stats.lock_failed_bytes,
            willneed_calls: stats.willneed_calls,
            willneed_bytes: stats.willneed_bytes,
        })
    }

    /// Opt into routing telemetry on a validated MoE. Count one micro-batch in
    /// `sample_every`, starting with the next one. Zero disables telemetry.
    /// Reconfiguring discards any previous counts.
    pub fn set_expert_route_sampling(&mut self, sample_every: u32) -> retrograd_core::Result<()> {
        let banks = if sample_every == 0 {
            Vec::new()
        } else {
            self.expert_banks()?
        };
        // SAFETY: the engine is live and exclusively borrowed.
        match unsafe { ffi::retro_engine_expert_route_enable(self.raw.as_ptr(), sample_every) } {
            0 => self.route_banks = banks,
            -2 => return Err(retrograd_core::Error::invalid(ffi::last_error())),
            _ => return Err(runtime_error()),
        }
        Ok(())
    }

    pub fn expert_route_counts(&self) -> Result<ExpertRouteCounts, EngineError> {
        let mut result = ExpertRouteCounts::default();
        if self.route_banks.is_empty() {
            return Ok(result);
        }
        let mut layers = std::collections::BTreeMap::new();
        for bank in &self.route_banks {
            use std::collections::btree_map::Entry;
            let counts = match layers.entry(bank.layer) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let n_expert = usize::try_from(bank.n_expert()).map_err(|_| {
                        EngineError::Runtime("expert bank does not fit in memory".into())
                    })?;
                    let mut counts = vec![0; n_expert];
                    // SAFETY: this buffer has exactly n_expert writable entries.
                    let code = unsafe {
                        ffi::retro_engine_expert_route_counts(
                            self.raw.as_ptr(),
                            bank.layer,
                            counts.as_mut_ptr(),
                            n_expert,
                        )
                    };
                    if code != 0 {
                        return Err(EngineError::Runtime(ffi::last_error()));
                    }
                    entry.insert(counts)
                }
            };
            result.banks.push(ExpertRouteBank {
                bank: bank.clone(),
                counts: counts.clone(),
            });
        }
        // SAFETY: paths has three writable entries as required by the ABI.
        let code = unsafe {
            ffi::retro_engine_expert_route_paths(self.raw.as_ptr(), result.paths.as_mut_ptr())
        };
        if code != 0 {
            return Err(EngineError::Runtime(ffi::last_error()));
        }
        Ok(result)
    }

    pub fn reset_expert_route_counts(&mut self) -> Result<(), EngineError> {
        // SAFETY: the engine is live and exclusively borrowed.
        let code = unsafe { ffi::retro_engine_expert_route_reset(self.raw.as_ptr()) };
        if code != 0 {
            return Err(EngineError::Runtime(ffi::last_error()));
        }
        Ok(())
    }
}

/// What a pin, unpin or prewarm call does to the experts it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertCacheOp {
    /// Make resident and pin: a revocable preference, never a reservation.
    Pin,
    /// Release a pin; the expert stays resident while nothing evicts it.
    Unpin,
    /// Make resident without pinning.
    Prewarm,
}

impl super::Engine {
    /// The index, in [`ExpertCacheStats::groups`], of the cache group holding
    /// `layer`; `None` when the layer is not cached.
    pub fn expert_cache_group(&self, layer: u32) -> Result<Option<usize>, EngineError> {
        let mut group = -1_i32;
        // SAFETY: the engine is live and `group` is a valid out-pointer.
        let code = unsafe {
            ffi::retro_engine_expert_cache_layer_group(self.raw.as_ptr(), layer, &mut group)
        };
        if code != 0 {
            return Err(EngineError::Runtime(ffi::last_error()));
        }
        // A negative group is the runtime's "not cached".
        Ok(usize::try_from(group).ok())
    }

    /// Applies `op` to the experts of `layer`, between two decodes. Pin and
    /// prewarm stop at the first expert that finds no slot outside the pins
    /// and return how many are resident; unpin returns how many were pinned.
    /// None of them changes what the model computes.
    pub fn expert_cache_apply(
        &mut self,
        op: ExpertCacheOp,
        layer: u32,
        experts: &[u32],
    ) -> Result<usize, EngineError> {
        let ids = experts
            .iter()
            .map(|&expert| {
                i32::try_from(expert).map_err(|_| {
                    EngineError::InvalidArgument(format!("expert id {expert} is out of range"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let call = match op {
            ExpertCacheOp::Pin => ffi::retro_engine_expert_pin,
            ExpertCacheOp::Unpin => ffi::retro_engine_expert_unpin,
            ExpertCacheOp::Prewarm => ffi::retro_engine_expert_prewarm,
        };
        let mut count = 0_usize;
        // SAFETY: the engine is exclusively borrowed and `ids` holds `ids.len()`
        // readable entries for the duration of the call.
        let code = unsafe {
            call(
                self.raw.as_ptr(),
                layer,
                ids.as_ptr(),
                ids.len(),
                &mut count,
            )
        };
        match code {
            0 => Ok(count),
            -2 => Err(EngineError::InvalidArgument(ffi::last_error())),
            _ => Err(EngineError::Runtime(ffi::last_error())),
        }
    }
}
