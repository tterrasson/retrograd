//! The `/v1/responses` routes: `POST /v1/responses`, answered streamed (a
//! cold target) or buffered (a live run), and the read routes
//! `GET/DELETE /v1/responses/{id}` and `GET /v1/responses/{id}/input_items`
//! over the store.

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Extension, Path, Query, State};
use axum::response::{IntoResponse, Response as AxumResponse};
use axum::routing::{get, post};
use retrograd_infer::Retention;
use serde::Deserialize;
use serde_json::Value;

use crate::error::OpenAiError;
use crate::render::finish;
use crate::responses::convert::{self, Prepared, prepare};
use crate::responses::persist::{
    StoreCtx, check_continuation, evicted_or_unknown, visible_to, weights_identity,
};
use crate::responses::store::{StoreOwner, valid_id};
use crate::responses::stream::responses_stream;
use crate::responses::template::{Template, output_items, status_of};
use crate::responses::wire::{self, Input};
use crate::{Endpoint, unix_seconds};

/// The responses routes, relative to wherever the caller mounts them - `/v1`
/// for every OpenAI client.
pub fn router() -> Router<Endpoint> {
    Router::new()
        .route("/responses", post(responses_create))
        .route(
            "/responses/{id}",
            get(responses_get).delete(responses_delete),
        )
        .route("/responses/{id}/input_items", get(responses_input_items))
}

async fn responses_create(
    State(endpoint): State<Endpoint>,
    owner: Option<Extension<StoreOwner>>,
    body: Bytes,
) -> Result<AxumResponse, OpenAiError> {
    endpoint.check_enabled()?;
    let owner = owner.map(|Extension(owner)| owner.0);
    let request = serde_json::from_slice::<wire::ResponsesRequest>(&body).map_err(|error| {
        OpenAiError::invalid(format!("the body is not a responses request: {error}"))
    })?;
    let model = request.model.clone();
    let target = endpoint.source.resolve(&model).await?;
    // A continuation merges the stored chain's items in front of the new
    // `input` - without re-injecting the previous request's `instructions`,
    // which stay echoed on the stored response; the new ones apply to the new
    // turn.
    let mut effective = request.clone();
    let mut replay_items: Vec<Value> = Vec::new();
    if let Some(previous_id) = &request.previous_response_id {
        let stored = endpoint
            .store
            .get(previous_id)
            .filter(|stored| visible_to(&owner, stored))
            .ok_or_else(|| evicted_or_unknown(previous_id))?;
        check_continuation(&stored, &model, &target)?;
        let mut items = stored.input_items;
        if let Some(output) = stored.response.get("output").and_then(Value::as_array) {
            items.extend(output.iter().cloned());
        }
        let Some(input) = &request.input else {
            return Err(OpenAiError::invalid_param("input", "`input` is required"));
        };
        items.extend(convert::input_items_of(input));
        replay_items = items;
        effective.input = Some(Input::Items(replay_items.clone()));
    } else if let Some(input) = &request.input {
        replay_items = convert::input_items_of(input);
    }
    let mut prepared = prepare(effective)?;
    let id = format!("resp_{}", uuid::Uuid::new_v4().simple());
    // A stored turn keeps its KV pinned in the prefix cache for the turn that
    // continues it, which releases it in turn: the chain's tail stays warm
    // and its next turn prefills only what is new.
    if prepared.store {
        prepared.request.retention = Some(Retention {
            key: id.clone(),
            release: prepared.previous_response_id.clone(),
        });
    }
    let created = unix_seconds();
    let (weights, base_model) = weights_identity(&target, &model);
    let store_ctx = StoreCtx {
        store: endpoint.store.clone(),
        owner,
        model: model.clone(),
        weights,
        fingerprint: String::new(),
        base_model,
        input_items: replay_items,
        previous_response_id: prepared.previous_response_id.clone(),
        store_response: prepared.store,
        created_at: created,
    };
    let template = Template {
        id,
        created,
        model,
        fingerprint: String::new(),
        prepared,
    };
    if template.prepared.stream {
        return Ok(responses_stream(endpoint, target, template, store_ctx).into_response());
    }
    let Prepared { request, .. } = template.prepared.clone();
    let (answers, fingerprint) = endpoint.sample(target, request).await?;
    let mut template = template;
    template.fingerprint = fingerprint.clone();
    // Responses asks for a single completion (`n` is not a field).
    let answer = answers
        .into_iter()
        .next()
        .ok_or_else(|| OpenAiError::internal("the serving thread answered without a request"))?;
    let completion = finish(answer, &[]);
    let status = status_of(&completion);
    let usage = template.usage(
        completion.usage.prompt_tokens as usize,
        completion.usage.completion_tokens as usize,
        completion.reasoning_tokens,
        completion.usage.prompt_tokens_details.cached_tokens as usize,
    );
    let output = output_items(&completion);
    let response = template.response(status, output, usage);
    let mut store_ctx = store_ctx;
    store_ctx.fingerprint = fingerprint;
    store_ctx.record(&response);
    Ok(axum::Json(response).into_response())
}

/// `GET /v1/responses/{id}`: the stored response object, as it was answered.
async fn responses_get(
    State(endpoint): State<Endpoint>,
    owner: Option<Extension<StoreOwner>>,
    Path(id): Path<String>,
) -> Result<AxumResponse, OpenAiError> {
    endpoint.check_enabled()?;
    if !valid_id(&id) {
        return Err(OpenAiError::response_not_found(&id, "not a response id"));
    }
    let owner = owner.map(|Extension(owner)| owner.0);
    let stored = endpoint
        .store
        .get(&id)
        .filter(|stored| visible_to(&owner, stored))
        .ok_or_else(|| {
            OpenAiError::response_not_found(
                &id,
                "it is unknown, or it was evicted from the in-memory store (it is bounded)",
            )
        })?;
    Ok(axum::Json(stored.response).into_response())
}

/// `DELETE /v1/responses/{id}`: removes the response and releases the pin it
/// held on its ancestor.
async fn responses_delete(
    State(endpoint): State<Endpoint>,
    owner: Option<Extension<StoreOwner>>,
    Path(id): Path<String>,
) -> Result<AxumResponse, OpenAiError> {
    endpoint.check_enabled()?;
    if !valid_id(&id) {
        return Err(OpenAiError::response_not_found(&id, "not a response id"));
    }
    let owner = owner.map(|Extension(owner)| owner.0);
    let visible = endpoint
        .store
        .get(&id)
        .is_some_and(|stored| visible_to(&owner, &stored));
    if !visible {
        return Err(OpenAiError::response_not_found(
            &id,
            "it is unknown, or it was evicted from the in-memory store (it is bounded)",
        ));
    }
    endpoint.store.delete(&id);
    Ok(axum::Json(serde_json::json!({
        "id": id,
        "object": "response",
        "deleted": true,
    }))
    .into_response())
}

/// The query parameters of `GET /v1/responses/{id}/input_items`: the list
/// envelope's pagination.
#[derive(Deserialize)]
struct InputItemsQuery {
    limit: Option<u64>,
    order: Option<String>,
    before: Option<String>,
    after: Option<String>,
}

const MAX_INPUT_ITEMS_PAGE: u64 = 100;

const DEFAULT_INPUT_ITEMS_PAGE: u64 = 20;

/// `GET /v1/responses/{id}/input_items`: the input items of one response -
/// the chain it continues included - in the list envelope, paginated.
async fn responses_input_items(
    State(endpoint): State<Endpoint>,
    owner: Option<Extension<StoreOwner>>,
    Path(id): Path<String>,
    query: Result<Query<InputItemsQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<AxumResponse, OpenAiError> {
    endpoint.check_enabled()?;
    if !valid_id(&id) {
        return Err(OpenAiError::response_not_found(&id, "not a response id"));
    }
    let owner = owner.map(|Extension(owner)| owner.0);
    let stored = endpoint
        .store
        .get(&id)
        .filter(|stored| visible_to(&owner, stored))
        .ok_or_else(|| {
            OpenAiError::response_not_found(
                &id,
                "it is unknown, or it was evicted from the in-memory store (it is bounded)",
            )
        })?;
    let Query(query) = query.map_err(|error| {
        OpenAiError::invalid(format!("invalid input-items query: {}", error.body_text()))
    })?;
    let mut items = stored.input_items;
    let limit = match query.limit {
        None => DEFAULT_INPUT_ITEMS_PAGE,
        Some(0) => {
            return Err(OpenAiError::invalid_param(
                "limit",
                "`limit` must be between 1 and 100",
            ));
        }
        Some(value) if value > MAX_INPUT_ITEMS_PAGE => {
            return Err(OpenAiError::invalid_param(
                "limit",
                format!("`limit` must be at most {MAX_INPUT_ITEMS_PAGE}"),
            ));
        }
        Some(value) => value,
    };
    let descending = match query.order.as_deref() {
        None | Some("asc") => false,
        Some("desc") => true,
        Some(other) => {
            return Err(OpenAiError::invalid_param(
                "order",
                format!("`order` must be `asc` or `desc`; got `{other}`"),
            ));
        }
    };
    if descending {
        items.reverse();
    }
    // `before`/`after` are item ids: the page ends before / starts after the
    // item that id names.
    let position_of = |cursor: &str| -> Option<usize> {
        items
            .iter()
            .position(|item| item.get("id").and_then(Value::as_str) == Some(cursor))
    };
    if let Some(before) = &query.before
        && position_of(before).is_none()
    {
        return Err(OpenAiError::invalid_param(
            "before",
            format!("no input item has id `{before}`"),
        ));
    }
    if let Some(after) = &query.after
        && position_of(after).is_none()
    {
        return Err(OpenAiError::invalid_param(
            "after",
            format!("no input item has id `{after}`"),
        ));
    }
    let mut start = 0_usize;
    let mut end = items.len();
    if let Some(after) = &query.after {
        start = position_of(after).expect("checked above") + 1;
    }
    if let Some(before) = &query.before {
        end = position_of(before).expect("checked above");
    }
    let window = &items[start.min(end)..end];
    // The limit is bounded by MAX_INPUT_ITEMS_PAGE: the narrowing is exact.
    let has_more = window.len() > limit as usize;
    let page: Vec<Value> = window.iter().take(limit as usize).cloned().collect();
    let first_id = page
        .first()
        .and_then(|item| item.get("id"))
        .and_then(Value::as_str);
    let last_id = page
        .last()
        .and_then(|item| item.get("id"))
        .and_then(Value::as_str);
    Ok(axum::Json(serde_json::json!({
        "object": "list",
        "data": page,
        "first_id": first_id,
        "last_id": last_id,
        "has_more": has_more,
    }))
    .into_response())
}
