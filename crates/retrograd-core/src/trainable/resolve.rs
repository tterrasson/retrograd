//! The resolution pass: turns an inventory and a policy into a resolved set,
//! refusing loudly what it cannot train.

use std::collections::{BTreeMap, btree_map::Entry};

use crate::capability::{ArchitectureCapability, architecture_capability, tensor_family};
use crate::error::{Error, Result};

use super::inventory::{TensorDesc, TensorDtype, TensorInventory};
use super::names::{ALWAYS_FROZEN, OUTPUT_HEAD, OUTPUT_HEAD_BIAS};
use super::policy::{TrainablePolicy, TrainableSelector};
use super::set::{ExclusionReason, TensorRole, TrainableEntry, TrainableExclusion, TrainableSet};

/// Resolves the base half of the trainable set.
///
/// LoRA entries are not produced here. The A/B factors do not exist in the
/// GGUF: they are created or loaded by the runtime, which appends them in its
/// own registration order. This function answers the question the inventory
/// *can* answer, and answers it deterministically.
pub fn resolve_base(
    inventory: &TensorInventory,
    policy: TrainablePolicy,
    selector: &TrainableSelector,
) -> Result<TrainableSet> {
    inventory.check_version()?;
    let mut set = TrainableSet {
        policy,
        ..Default::default()
    };
    match policy {
        TrainablePolicy::Lora => return Ok(set),
        TrainablePolicy::Full => resolve_full(inventory, &mut set)?,
        TrainablePolicy::Partial | TrainablePolicy::Hybrid => {
            resolve_selected(inventory, selector, &mut set)?;
        }
    }
    if set.entries.is_empty() {
        return Err(Error::config(format!(
            "trainable = '{policy}' resolved to no tensor; \
             widen the selection or check the model's tensor names"
        )));
    }
    Ok(set)
}

/// Every supported eligible base tensor.
///
/// A dtype refusal here is loud on purpose: silently keeping the F32 norms of a
/// Q4 model and calling that "full" would report a trainable set two orders of
/// magnitude smaller than the word promises.
///
fn resolve_full(inventory: &TensorInventory, set: &mut TrainableSet) -> Result<()> {
    let capability = architecture_capability(&inventory.architecture)
        .ok_or_else(|| untabled_architecture_error(&inventory.architecture))?;
    let frozen_reason = frozen_reason(inventory);
    let mut unsupported: Vec<(&str, &TensorDtype)> = Vec::new();
    let mut candidates: Vec<&TensorDesc> = Vec::new();
    for tensor in &inventory.tensors {
        match frozen_reason(tensor) {
            Some(reason) => set.exclusions.push(TrainableExclusion {
                name: tensor.name.clone(),
                reason,
            }),
            // Before the dtype check (no format question for a family this
            // build does not train) and after the frozen one (the more
            // specific reason).
            None if !capability.admits(&tensor.name) => {
                set.exclusions.push(TrainableExclusion {
                    name: tensor.name.clone(),
                    reason: ExclusionReason::UnlistedFamily {
                        architecture: inventory.architecture.clone(),
                        family: tensor_family(&tensor.name).to_string(),
                    },
                });
            }
            None if !tensor.dtype.is_trainable_base() => {
                unsupported.push((&tensor.name, &tensor.dtype));
            }
            None => candidates.push(tensor),
        }
    }
    if !unsupported.is_empty() {
        return Err(unsupported_dtype_error("full", &unsupported));
    }
    push_deduplicated(candidates, set);
    Ok(())
}

/// `full` on an architecture this build has no family list for. The message
/// points at the way out: `partial` reads its tensors from the document.
fn untabled_architecture_error(architecture: &str) -> Error {
    let known: Vec<&str> = crate::capability::CAPABILITY_TABLE
        .iter()
        .map(|row| row.architecture)
        .collect();
    Error::config(format!(
        "trainable = 'full' has to derive the trainable set itself, and this build lists no \
         trainable families for architecture '{architecture}' (it lists: {}). Use \
         trainable = 'partial' and name the tensors, or add '{architecture}' to the \
         capability table once a lane resolves against its real tensor names",
        known.join(", ")
    ))
}

/// The union of the requested modules, norms and biases, intersected with the
/// layer range, plus the two tensors that live outside every block.
fn resolve_selected(
    inventory: &TensorInventory,
    selector: &TrainableSelector,
    set: &mut TrainableSet,
) -> Result<()> {
    if selector.is_empty() {
        return Err(Error::config(
            "trainable = 'partial' needs an explicit selection: \
             set at least one of [trainable].modules, .norms, .biases or .output_head",
        ));
    }
    // A selection is the set, so `partial` works on an untabled architecture:
    // the user spelled the tensors. Where a row exists, it is checked.
    let capability = architecture_capability(&inventory.architecture);
    let layers = selector.layers.resolve(inventory.n_layer)?;
    let in_range = |tensor: &TensorDesc| match tensor.layer() {
        Some(layer) => layers.contains(&layer),
        None => false,
    };

    // The head is checked before the scan, not during it: "you asked for a
    // tied head" is a different sentence from "this tensor is frozen", and the
    // user needs the one that explains the alias.
    if selector.output_head {
        head_is_selectable(inventory)?;
    }

    // One request, one verdict. An alias expands to the stems several
    // architectures spell their attention with, and a model carrying `attn_q`
    // and `attn_v` but no `attn_qkv` is the normal case - so the "matched
    // nothing" check belongs to what the user wrote, never to the expansion.
    // An explicit stem is its own one-element expansion, which is what keeps
    // `modules = ["attn_nope"]` a typo rather than a silently smaller set.
    struct Request {
        written: String,
        stems: Vec<String>,
        patterns: Vec<String>,
        matched: bool,
    }
    let mut requests: Vec<Request> = Vec::new();
    for module in &selector.modules {
        let module = module.trim();
        if module.is_empty() {
            return Err(Error::config("trainable.modules contains an empty entry"));
        }
        let (stems, patterns) =
            if module.contains('*') || module.contains(".weight") || module.contains(".bias") {
                (Vec::new(), vec![module.to_string()])
            } else {
                let stems = match expand_module_alias(module) {
                    Some(expanded) => expanded.iter().map(|stem| (*stem).to_string()).collect(),
                    None => vec![module.to_string()],
                };
                (stems, Vec::new())
            };
        requests.push(Request {
            written: module.to_string(),
            stems,
            patterns,
            matched: false,
        });
    }

    let mut selected: Vec<&TensorDesc> = Vec::new();
    let frozen_reason = frozen_reason(inventory);
    for tensor in &inventory.tensors {
        let mut wanted = false;
        let in_block_range = in_range(tensor);
        // Family, not stem: a stem is `None` for a name with no suffix, which
        // would make `blk.N.ssm_a` reachable only by wildcard.
        let family = tensor_family(&tensor.name);

        for request in &mut requests {
            let hit = (in_block_range
                && !tensor.is_bias()
                && !tensor.is_norm()
                && request.stems.iter().any(|want| want == family))
                || (tensor.layer().is_none() || in_block_range)
                    && request
                        .patterns
                        .iter()
                        .any(|pattern| wildcard_match(pattern, &tensor.name));
            if hit {
                request.matched = true;
                wanted = true;
            }
        }
        if in_block_range {
            if selector.norms && tensor.is_norm() && !tensor.is_bias() {
                wanted = true;
            }
            if selector.biases && tensor.is_bias() {
                wanted = true;
            }
        }
        // Outside every block, and therefore outside the layer range: the
        // model-wide norms follow `norms`, the head follows `output_head`.
        // Keyed on the shape of the name, not on a list of two: a model that
        // normalizes its embeddings carries `token_embd_norm.weight`, and a
        // `norms = true` that quietly skipped it would be selecting "the norms
        // someone remembered to enumerate".
        // `layer().is_none()`, not `!in_block_range`: a block norm the range
        // excluded is excluded, not promoted to model-wide.
        if selector.norms && tensor.layer().is_none() && tensor.is_norm() && !tensor.is_bias() {
            wanted = true;
        }
        // Projection and bias together: the fused loss differentiates neither.
        if selector.output_head && (tensor.name == OUTPUT_HEAD || tensor.name == OUTPUT_HEAD_BIAS) {
            wanted = true;
        }
        if !wanted {
            continue;
        }
        match frozen_reason(tensor) {
            Some(reason) => {
                return Err(Error::config(format!(
                    "trainable selection names '{}', which cannot be trained: {reason}",
                    tensor.name
                )));
            }
            None => {
                if let Some(capability) = capability {
                    check_family_is_trainable(capability, &tensor.name)?;
                }
                selected.push(tensor);
            }
        }
    }

    let unmatched: Vec<&str> = requests
        .iter()
        .filter(|request| !request.matched)
        .map(|request| request.written.as_str())
        .collect();
    if !unmatched.is_empty() {
        return Err(Error::config(format!(
            "trainable.modules selects nothing in the chosen layers: {}. \
             Check the spelling against the model's own tensor names",
            unmatched.join(", ")
        )));
    }

    let unsupported: Vec<(&str, &TensorDtype)> = selected
        .iter()
        .filter(|tensor| !tensor.dtype.is_trainable_base())
        .map(|tensor| (tensor.name.as_str(), &tensor.dtype))
        .collect();
    if !unsupported.is_empty() {
        // Only the *selected* tensors are checked: a Q4 model may still carry
        // trainable F32 norms, and refusing it on its dominant dtype would
        // refuse exactly the run partial training exists for.
        return Err(unsupported_dtype_error(set.policy.as_str(), &unsupported));
    }
    push_deduplicated(selected, set);
    Ok(())
}

/// Refuses a selected tensor whose family the row does not name, listing the
/// families that are available: a miss is usually a name spelled the way
/// another architecture spells it.
fn check_family_is_trainable(capability: &ArchitectureCapability, name: &str) -> Result<()> {
    if capability.admits(name) {
        return Ok(());
    }
    const SHOWN: usize = 12;
    let available: Vec<&str> = capability.families().take(SHOWN).collect();
    let rest = capability
        .families()
        .count()
        .saturating_sub(available.len());
    let tail = if rest > 0 {
        format!(" and {rest} more")
    } else {
        String::new()
    };
    Err(Error::config(format!(
        "trainable selection names '{name}', whose family '{}' is not a trainable parameter \
         of {} in this build. Trainable families: {}{tail}",
        tensor_family(name),
        capability.architecture,
        available.join(", "),
    )))
}

/// Builds the exclusion check for one inventory, looking up frozen storage
/// identities once before scanning the trainable candidates.
fn frozen_reason(inventory: &TensorInventory) -> impl Fn(&TensorDesc) -> Option<ExclusionReason> {
    let storage = ALWAYS_FROZEN.map(|name| inventory.get(name).map(|tensor| tensor.storage_id));
    let tied_embeddings = inventory.tied_embeddings;
    // Freezing is a property of storage, not only of its canonical name.
    // Unknown identities (zero) must never make unrelated tensors aliases.
    move |tensor| {
        let aliases = |index: usize| {
            tensor.name == ALWAYS_FROZEN[index]
                || (tensor.storage_id != 0 && storage[index] == Some(tensor.storage_id))
        };
        if tensor.name == OUTPUT_HEAD && (tied_embeddings || aliases(0)) {
            Some(ExclusionReason::TiedOutputHead)
        } else if aliases(0) {
            Some(ExclusionReason::InputEmbedding)
        } else if aliases(1) || tensor.is_rotary_constant() {
            Some(ExclusionReason::RotaryConstant)
        } else {
            None
        }
    }
}

/// A tied head has no storage of its own; asking for it is asking to train the
/// input embedding through an alias, which is an error rather than a silent
/// no-op.
fn head_is_selectable(inventory: &TensorInventory) -> Result<()> {
    if inventory.tied_embeddings {
        return Err(Error::config(
            "trainable.output_head = true, but this model ties its vocabulary \
             projection to token_embd.weight: training the head would train the \
             input embedding through an alias. Keep the head frozen",
        ));
    }
    if inventory.get(OUTPUT_HEAD).is_none() {
        return Err(Error::config(format!(
            "trainable.output_head = true, but the model declares no '{OUTPUT_HEAD}'"
        )));
    }
    Ok(())
}

/// Appends candidates in canonical order, dropping any whose storage is already
/// in the set.
///
/// Two updates to one allocation is not a slow set, it is a wrong one: the
/// second update would read the weights the first had already moved.
fn push_deduplicated(mut candidates: Vec<&TensorDesc>, set: &mut TrainableSet) {
    candidates.sort_by_key(|tensor| canonical_key(tensor));
    let mut seen = BTreeMap::new();
    for tensor in candidates {
        // Zero is what a descriptor carries when the producer records no
        // storage identity at all; treating every such tensor as sharing one
        // allocation would collapse the whole set into its first entry.
        if tensor.storage_id != 0 {
            match seen.entry(tensor.storage_id) {
                Entry::Occupied(owner) => {
                    set.exclusions.push(TrainableExclusion {
                        name: tensor.name.clone(),
                        reason: ExclusionReason::DuplicateStorage {
                            of: String::from(*owner.get()),
                        },
                    });
                    continue;
                }
                Entry::Vacant(entry) => {
                    entry.insert(tensor.name.as_str());
                }
            }
        }
        set.entries.push(TrainableEntry {
            name: tensor.name.clone(),
            role: TensorRole::Base,
            ne: tensor.ne,
            dtype: tensor.dtype.clone(),
            n_elements: tensor.n_elements,
            n_bytes: tensor.n_bytes,
            storage_id: tensor.storage_id,
        });
    }
}

/// Layer-major, then name. Sorting on the raw name alone would order `blk.10`
/// before `blk.2`, which makes a golden test read as if the set had changed
/// whenever a model gained a layer.
fn canonical_key(tensor: &TensorDesc) -> (u32, u32, &str) {
    match tensor.layer() {
        Some(layer) => (0, layer, &tensor.name),
        None => (1, 0, &tensor.name),
    }
}

/// Names the tensors and their dtypes, capped: a full-policy refusal on a
/// quantized model would otherwise list every matmul in the file.
fn unsupported_dtype_error(policy: &str, unsupported: &[(&str, &TensorDtype)]) -> Error {
    const SHOWN: usize = 6;
    let listed: Vec<String> = unsupported
        .iter()
        .take(SHOWN)
        .map(|(name, dtype)| format!("{name} ({dtype})"))
        .collect();
    let rest = unsupported.len().saturating_sub(listed.len());
    let tail = if rest > 0 {
        format!(" and {rest} more")
    } else {
        String::new()
    };
    let mut admitted: Vec<&str> = vec!["F32"];
    admitted.extend(
        crate::base_dtype::BASE_DTYPE_TABLE
            .iter()
            .map(|row| row.dtype),
    );
    admitted.dedup();
    Error::config(format!(
        "trainable = '{policy}' selects {} tensor(s) whose dtype base training does not \
         support yet: {}{tail}. Base training admits {}; quantized weights are out of scope",
        unsupported.len(),
        listed.join(", "),
        admitted.join(", "),
    ))
}

/// Module aliases, expanded to the stems a GGUF actually spells.
///
/// Keyed on the tensors present rather than on the architecture name, the same
/// way LoRA target detection is: a model spelling its attention `attn_qkv`
/// resolves under `attn` without a per-architecture table.
fn expand_module_alias(alias: &str) -> Option<&'static [&'static str]> {
    match alias {
        "attn" | "attention" => Some(&["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output"]),
        "ffn" | "mlp" => Some(&["ffn_up", "ffn_down", "ffn_gate"]),
        _ => None,
    }
}

fn wildcard_match(pattern: &str, value: &str) -> bool {
    // Only '*' is special. Anchor the ends, then take the earliest match of
    // each literal so the remaining patterns have as much room as possible.
    // All slices are at UTF-8 boundaries and no backtracking table is needed.
    let Some((prefix, rest)) = pattern.split_once('*') else {
        return pattern == value;
    };
    let Some(remaining) = value.strip_prefix(prefix) else {
        return false;
    };
    let (middle, suffix) = rest.rsplit_once('*').unwrap_or(("", rest));
    let Some(mut remaining) = remaining.strip_suffix(suffix) else {
        return false;
    };
    for literal in middle.split('*').filter(|s| !s.is_empty()) {
        let Some((_, tail)) = remaining.split_once(literal) else {
            return false;
        };
        remaining = tail;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::wildcard_match;

    #[test]
    fn a_star_heavy_pattern_that_misses_terminates() {
        // The recursive matcher this replaces tried every split of every
        // star: eight stars over a thirty-character name that misses is
        // millions of paths.
        assert!(!wildcard_match(
            "*a*a*a*a*a*a*a*b",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ));
    }

    #[test]
    fn the_glob_semantics_are_unchanged() {
        assert!(wildcard_match("blk.*.attn_q.weight", "blk.3.attn_q.weight"));
        assert!(wildcard_match(
            "blk.*.attn_q.weight",
            "blk.10.attn_q.weight"
        ));
        assert!(!wildcard_match(
            "blk.*.attn_q.weight",
            "blk.3.attn_k.weight"
        ));
        assert!(!wildcard_match("blk.*.attn_q.weight", "attn_q.weight"));
        assert!(wildcard_match("*", "anything"));
        assert!(wildcard_match("", ""));
        assert!(!wildcard_match("", "x"));
        assert!(wildcard_match("a*c", "abc"));
        assert!(!wildcard_match("a*c", "ab"));
        assert!(wildcard_match("a**b", "ab"));
        assert!(wildcard_match("*a*a", "aa"));
        assert!(!wildcard_match("*a*a", "a"));
        assert!(wildcard_match("é*中*🙂", "éö中🙂"));
        assert!(!wildcard_match("ab*bc", "abc"));
    }
}
