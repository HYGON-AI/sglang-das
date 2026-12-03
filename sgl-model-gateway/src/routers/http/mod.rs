//! HTTP router implementations

use axum::{
    body::Body,
    http::{header::AUTHORIZATION, HeaderMap},
    response::Response,
};
use reqwest::Client;
use serde_json::Value;

use crate::{
    core::{ConnectionMode, RuntimeType, WorkerRegistry, WorkerType},
    routers::{error, header_utils},
};

pub mod pd_router;
pub mod pd_types;
pub mod router;

async fn proxy_count_tokens(
    client: &Client,
    registry: &WorkerRegistry,
    headers: &HeaderMap,
    body: &Value,
    model_id: Option<&str>,
    prefill: bool,
) -> Response {
    // Counting uses the engine's tokenizer and takes no inference slot.
    // A PD deployment only needs one prefill worker for this operation.
    let workers = registry.get_workers_filtered(
        model_id,
        None,
        Some(ConnectionMode::Http),
        Some(RuntimeType::Sglang),
        false,
    );
    let Some(worker) = workers.iter().find(|worker| {
        worker.is_available()
            && match worker.worker_type() {
                WorkerType::Regular => !prefill,
                WorkerType::Prefill { .. } => prefill,
                WorkerType::Decode => false,
            }
    }) else {
        return error::service_unavailable("no_available_workers", "No available SGLang worker");
    };

    let url = format!(
        "{}/v1/messages/count_tokens",
        worker.base_url().trim_end_matches('/')
    );
    let mut request = client.post(url).json(body);
    // Authenticate with the worker's key when configured. Otherwise pass
    // along a client credential in the format expected by SGLang.
    if let Some(key) = worker.api_key() {
        request = request.bearer_auth(key);
    } else if let Some(value) = headers.get(AUTHORIZATION) {
        request = request.header(AUTHORIZATION, value);
    } else if let Some(key) = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
    {
        request = request.bearer_auth(key);
    }
    for (name, value) in headers {
        let name = name.as_str();
        if name != "authorization"
            && (header_utils::should_forward_request_header(name)
                || matches!(name, "anthropic-version" | "anthropic-beta"))
        {
            request = request.header(name, value);
        }
    }

    match request.send().await {
        Ok(upstream) => {
            let status = upstream.status();
            let headers = header_utils::preserve_response_headers(upstream.headers());
            let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
            *response.status_mut() = status;
            *response.headers_mut() = headers;
            response
        }
        Err(err) => {
            tracing::warn!(%err, "CountTokens request to worker failed");
            error::bad_gateway(
                "count_tokens_failed",
                "Failed to reach the worker tokenizer",
            )
        }
    }
}
