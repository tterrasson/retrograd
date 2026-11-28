//! What a finished answer needs to be written to the store, and the checks a
//! continuation (`previous_response_id`) passes before its stored chain is
//! replayed: ownership visibility, the model and weights identity, and the
//! 404 an unknown or evicted id gets.

use std::sync::Arc;

use serde_json::Value;

use crate::Target;
use crate::error::OpenAiError;
use crate::responses::store::{ResponseStore, StoredResponse};
use crate::responses::wire::Response;

/// What a successful answer needs to be written to the store: the store
/// itself, the ownership and weights identity of the request, and the input
/// items a continuation of this response replays.
pub(crate) struct StoreCtx {
    pub(crate) store: Arc<dyn ResponseStore>,
    pub(crate) owner: Option<String>,
    pub(crate) model: String,
    pub(crate) weights: String,
    pub(crate) fingerprint: String,
    pub(crate) base_model: Option<String>,
    pub(crate) input_items: Vec<Value>,
    pub(crate) previous_response_id: Option<String>,
    pub(crate) store_response: bool,
    pub(crate) created_at: u64,
}

impl StoreCtx {
    /// Writes one finished response to the store. A store that refuses (full,
    /// chain too deep) does not fail the answer: the client got it, and a
    /// later read answers 404 with the eviction message - logged here so the
    /// operator sees the store is the problem.
    pub(crate) fn record(&self, response: &Response) {
        if !self.store_response {
            return;
        }
        let mut input_items = self.input_items.clone();
        ensure_item_ids(&mut input_items);
        let response_value = serde_json::to_value(response).unwrap_or(Value::Null);
        let bytes = response_value.to_string().len()
            + input_items
                .iter()
                .map(|item| item.to_string().len())
                .sum::<usize>();
        let chain_depth = self
            .store
            .get(self.previous_response_id.as_deref().unwrap_or(""))
            .map(|parent| parent.chain_depth + 1)
            .unwrap_or(1);
        let stored = StoredResponse {
            response: response_value,
            input_items,
            created_at: self.created_at,
            bytes,
            previous_response_id: self.previous_response_id.clone(),
            chain_depth,
            model: self.model.clone(),
            weights: self.weights.clone(),
            fingerprint: self.fingerprint.clone(),
            base_model: self.base_model.clone(),
            owner: self.owner.clone(),
        };
        if let Err(error) = self.store.put(stored) {
            tracing::warn!(error = %error, "could not store a response the client asked to keep");
        }
    }
}

/// Gives an `id` to every input item that lacks one, so pagination cursors
/// (`before`/`after`) and the `first_id`/`last_id` of the list envelope can
/// name every item - the way the hosted API assigns item ids server-side.
fn ensure_item_ids(items: &mut [Value]) {
    for (index, item) in items.iter_mut().enumerate() {
        if let Some(object) = item.as_object_mut()
            && !object.contains_key("id")
        {
            object.insert("id".to_owned(), Value::String(format!("item_{index}")));
        }
    }
}

/// The weights identity a target runs on: `cold:<model path>|<adapter>` for
/// weights on disk, `live:<model id>` for a run that is training. A
/// continuation refuses a different base model instead of replaying tokens
/// computed under another one.
pub(crate) fn weights_identity(target: &Target, model: &str) -> (String, Option<String>) {
    match target {
        Target::Cold { spec, .. } => {
            let adapter = spec
                .adapter
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_default();
            (
                format!("cold:{}|{adapter}", spec.model.display()),
                Some(spec.model.display().to_string()),
            )
        }
        Target::Live { .. } => (format!("live:{model}"), None),
    }
}

/// Whether `owner` may read a response stored under `stored`'s owner.
pub(crate) fn visible_to(owner: &Option<String>, stored: &StoredResponse) -> bool {
    stored.owner == *owner
}

/// A continuation replays the stored chain only when the model and the base
/// weights are the ones the stored response was produced with. A different
/// adapter or a live run that advanced is fine (its pinned KV would be
/// invalidated - none is pinned yet); a different base model is refused.
pub(crate) fn check_continuation(
    stored: &StoredResponse,
    model: &str,
    target: &Target,
) -> Result<(), OpenAiError> {
    let id = stored
        .response
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("resp_?");
    if stored.model != model {
        return Err(OpenAiError::invalid_param(
            "previous_response_id",
            format!(
                "the response `{id}` was created for model `{}`; continue it with the same model",
                stored.model
            ),
        ));
    }
    if let (Some(stored_base), Target::Cold { spec, .. }) = (&stored.base_model, target)
        && *stored_base != spec.model.display().to_string()
    {
        return Err(OpenAiError::invalid_param(
            "previous_response_id",
            format!(
                "the response `{id}` was produced from the base model `{stored_base}`, but \
                 `{model}` runs on `{}`; a different base model cannot replay its tokens",
                spec.model.display()
            ),
        ));
    }
    Ok(())
}

/// The 404 a `previous_response_id` gets when the store does not know it.
pub(crate) fn evicted_or_unknown(id: &str) -> OpenAiError {
    OpenAiError::response_not_found(
        id,
        "it is unknown to this server's response store, or it was evicted from the in-memory \
         store (it is bounded)",
    )
    .with_param("previous_response_id")
}
