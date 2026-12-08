//! HTTP router implementations

use serde::{ser::Error as _, Serialize, Serializer};
use serde_json::{json, Value};

use crate::protocols::{chat::ChatCompletionRequest, common::GenerationRequest};

pub mod pd_router;
pub mod pd_types;
pub mod router;

/// Wraps a translated Anthropic `/v1/messages` request so HTTP SGLang/vLLM
/// workers receive `stream_options.continuous_usage_stats = true` without
/// changing the locked `openai-protocol` dependency or normal `/v1/chat/completions`.
#[derive(Clone)]
pub(super) struct ContinuousUsageChatRequest<'a>(pub(super) &'a ChatCompletionRequest);

impl GenerationRequest for ContinuousUsageChatRequest<'_> {
    fn is_stream(&self) -> bool {
        self.0.is_stream()
    }

    fn get_model(&self) -> Option<&str> {
        self.0.get_model()
    }

    fn extract_text_for_routing(&self) -> String {
        self.0.extract_text_for_routing()
    }
}

impl Serialize for ContinuousUsageChatRequest<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = serde_json::to_value(self.0).map_err(S::Error::custom)?;
        if self.0.stream {
            if let Some(obj) = value.as_object_mut() {
                let opts = obj.entry("stream_options").or_insert_with(|| json!({}));
                if let Some(opts_obj) = opts.as_object_mut() {
                    opts_obj.insert("include_usage".to_string(), Value::Bool(true));
                    opts_obj.insert("continuous_usage_stats".to_string(), Value::Bool(true));
                }
            }
        }
        value.serialize(serializer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routers::anthropic;

    #[test]
    fn continuous_usage_wrapper_sets_stream_options_and_preserves_routing() {
        let converted = anthropic::convert_request(json!({
            "model": "glm53",
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap();
        let wrapped = ContinuousUsageChatRequest(&converted.chat);
        assert!(wrapped.is_stream());
        assert_eq!(wrapped.get_model(), Some("glm53"));
        assert_eq!(
            wrapped.extract_text_for_routing(),
            converted.chat.extract_text_for_routing()
        );

        let mut value = serde_json::to_value(&wrapped).unwrap();
        assert_eq!(
            value["stream_options"],
            json!({"include_usage": true, "continuous_usage_stats": true})
        );
        // Simulate DP-aware rank injection on the serialized JSON value.
        value["data_parallel_rank"] = json!(2);
        assert_eq!(value["data_parallel_rank"], json!(2));
        assert_eq!(
            value["stream_options"]["continuous_usage_stats"],
            Value::Bool(true)
        );
    }

    #[test]
    fn continuous_usage_wrapper_skips_non_streaming_requests() {
        let converted = anthropic::convert_request(json!({
            "model": "glm53",
            "max_tokens": 64,
            "stream": false,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap();
        let wrapped = ContinuousUsageChatRequest(&converted.chat);
        let value = serde_json::to_value(&wrapped).unwrap();
        assert!(value.get("stream_options").is_none());
    }
}
