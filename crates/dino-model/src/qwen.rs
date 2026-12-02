//! Qwen sessions over an OpenAI-compatible Chat Completions endpoint.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use async_stream::try_stream;
use dino_protocol::ChatServer;
use dino_protocol::ModelEvent;
use dino_protocol::ModelProfile;
use dino_protocol::ProviderKind;
use dino_protocol::ReasoningEffort;
use dino_protocol::ReasoningSupport;
use dino_protocol::SamplingDefaults;
use dino_protocol::StopReason;
use dino_protocol::TokenUsage;
use dino_protocol::ToolCall;
use dino_protocol::ToolDefinition;
use dino_protocol::TurnInput;
use futures_util::StreamExt;
use reqwest::Client;
use reqwest::Url;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use serde_json::json;

use crate::ELIDED_MARKER_FLOOR;
use crate::Elision;
use crate::ModelError;
use crate::ModelEventStream;
use crate::ModelFuture;
use crate::ModelSession;
use crate::RetryPolicy;
use crate::SessionState;
use crate::elide_arguments;
use crate::elided_marker;
use crate::sse::SseDecoder;

/// Bump when the persisted history shape changes. RFC-0014 section 3.
pub(crate) const STATE_VERSION: u32 = 1;

/// What introduces the pictures tool results returned, sent after them.
const TOOL_IMAGES: &str = "[The pictures the tool results above returned.]";

#[derive(Clone)]
pub struct QwenConfig {
    pub api_base: String,
    pub api_key: Option<String>,
    pub profile: ModelProfile,
    pub system_prompt: String,
    pub tools: Vec<ToolDefinition>,
    pub max_output_tokens: Option<u32>,
    pub sampling: Option<SamplingDefaults>,
    pub enable_thinking: Option<bool>,
    /// For a profile with [`ReasoningSupport::Effort`]. Absent leaves the
    /// server's default.
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
    pub retry: RetryPolicy,
    /// Most reasoning tokens per turn: vLLM's `thinking_token_budget`, or
    /// `DashScope`'s `thinking_budget`. Measured on vLLM 0.32 with Qwen3.8 27B:
    /// reasoning stops one token short of the budget and the model still
    /// answers.
    pub thinking_budget: Option<u32>,
    /// Mark the system prompt and the newest message for `DashScope`'s explicit
    /// context cache, which replaces its implicit one for the request.
    pub explicit_cache: bool,
}

impl QwenConfig {
    #[must_use]
    pub fn new(api_base: impl Into<String>, profile: ModelProfile) -> Self {
        Self {
            api_base: api_base.into(),
            api_key: None,
            profile,
            system_prompt: String::new(),
            tools: Vec::new(),
            max_output_tokens: None,
            sampling: None,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            retry: RetryPolicy::default(),
            thinking_budget: None,
            explicit_cache: false,
        }
    }
}

pub struct QwenSession {
    client: Client,
    endpoint: Url,
    config: QwenConfig,
    history: Arc<Mutex<Vec<ChatMessage>>>,
    limits_discovered: bool,
}

impl QwenSession {
    /// Creates a Qwen session for a vLLM, `SGLang`, or compatible endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Configuration`] when the selected profile is not
    /// a Qwen profile, does not offer the requested effort, or the API base is
    /// not a valid URL.
    pub fn new(config: QwenConfig) -> Result<Self, ModelError> {
        if config.profile.provider != ProviderKind::Qwen {
            return Err(ModelError::Configuration(format!(
                "profile {} is not a Qwen profile",
                config.profile.key
            )));
        }
        // Moonshot takes any effort string without complaint, so nothing the
        // profile does not list is sent.
        if let Some(effort) = config.reasoning_effort {
            let offered = match &config.profile.reasoning {
                ReasoningSupport::Effort(efforts) => efforts.contains(&effort),
                _ => false,
            };
            let named = matches!(
                config.profile.chat_server,
                ChatServer::Moonshot | ChatServer::DeepSeek
            );
            if !offered || !named {
                return Err(ModelError::Configuration(format!(
                    "{} does not offer {effort} reasoning effort",
                    config.profile.display_name
                )));
            }
        }

        let endpoint = format!("{}/chat/completions", config.api_base.trim_end_matches('/'));
        let endpoint = Url::parse(&endpoint).map_err(|error| {
            ModelError::Configuration(format!("invalid Qwen API base: {error}"))
        })?;

        Ok(Self {
            client: crate::http_client()?,
            endpoint,
            config,
            history: Arc::new(Mutex::new(Vec::new())),
            limits_discovered: false,
        })
    }

    fn pending_messages(input: TurnInput) -> Vec<ChatMessage> {
        match input {
            TurnInput::User { content } => vec![ChatMessage::user(content)],
            TurnInput::UserWithImages { content, images } => {
                let mut message = ChatMessage::user(content);
                message.images = images.iter().map(dino_protocol::Image::data_url).collect();
                vec![message]
            }
            TurnInput::ToolResults { results, note } => {
                let mut images = Vec::new();
                let mut messages: Vec<ChatMessage> = results
                    .into_iter()
                    .map(|result| {
                        images.extend(
                            result
                                .output
                                .images
                                .iter()
                                .map(dino_protocol::Image::data_url),
                        );
                        let content = if result.output.is_error {
                            format!("Tool error: {}", result.output.content)
                        } else {
                            result.output.content
                        };
                        ChatMessage::tool(result.call_id, content)
                    })
                    .collect();
                // Chat Completions takes only text in a tool message, so the
                // pictures follow in a user message, with the note if there is one.
                if images.is_empty() {
                    messages.extend(note.map(ChatMessage::user));
                } else {
                    let text = note.map_or_else(
                        || TOOL_IMAGES.to_owned(),
                        |note| format!("{TOOL_IMAGES}\n\n{note}"),
                    );
                    let mut message = ChatMessage::user(text);
                    message.images = images;
                    messages.push(message);
                }
                messages
            }
        }
    }

    async fn send_with_retry(
        &self,
        body: &serde_json::Map<String, Value>,
    ) -> Result<reqwest::Response, ModelError> {
        crate::send_with_retry(self.config.retry, || async {
            let mut request = self.client.post(self.endpoint.clone()).json(body);
            if self.explicit_cache() {
                request = request.header("X-DashScope-CacheControl", "enable");
            }
            if let Some(api_key) = &self.config.api_key {
                request = request.bearer_auth(api_key);
            }
            let response = request
                .send()
                .await
                .map_err(|error| self.send_error(&error))?;
            if response.status().is_success() {
                return Ok(response);
            }
            // The chat adapter serves other providers too; an outage is theirs to be named for.
            let provider = crate::hosted_endpoint(&self.config.profile.key)
                .map_or("Qwen endpoint", |hosted| hosted.provider);
            let error = crate::http_error(provider, response).await;
            match error {
                ModelError::Http { status, ref body, .. } if refuses_account(status, body) => {
                    Err(ModelError::Account(error.to_string()))
                }
                // Ollama answers a model it has not pulled with a 404 that names
                // the model; point the user at `ollama pull`.
                ModelError::Http {
                    provider,
                    status: 404,
                    body,
                } if self.config.profile.chat_server == ChatServer::Ollama => {
                    let model = &self.config.profile.provider_model;
                    Err(ModelError::Http {
                        provider,
                        status: 404,
                        body: format!(
                            "{body}\nOllama does not have the model {model}; pull it first: ollama pull {model}"
                        ),
                    })
                }
                _ => Err(error),
            }
        })
        .await
    }

    /// [`crate::send_error`], with Ollama's "server is not running" message
    /// told how to start it.
    fn send_error(&self, error: &reqwest::Error) -> ModelError {
        match crate::send_error(error) {
            ModelError::Offline(message)
                if self.config.profile.chat_server == ChatServer::Ollama =>
            {
                ModelError::Offline(format!("{message}; start it with `ollama serve`"))
            }
            other => other,
        }
    }

    fn explicit_cache(&self) -> bool {
        self.config.explicit_cache && self.config.profile.chat_server == ChatServer::DashScope
    }

    async fn get_json<T: serde::de::DeserializeOwned>(&self, url: String) -> Option<T> {
        let mut request = self.client.get(url).timeout(Duration::from_secs(10));
        if let Some(api_key) = &self.config.api_key {
            request = request.bearer_auth(api_key);
        }
        request.send().await.ok()?.json().await.ok()
    }

    async fn served_max_model_len(&self) -> Option<u32> {
        let base = self.config.api_base.trim_end_matches('/');
        let models: ModelList = self.get_json(format!("{base}/models")).await?;
        models
            .data
            .into_iter()
            .find(|model| model.id == self.config.profile.provider_model)
            .and_then(|model| model.max_model_len)
    }

    /// The window Ollama loaded the model with. Its Chat Completions surface
    /// never says, and past it Ollama drops the oldest prompt tokens in silence.
    async fn ollama_loaded_window(&self) -> Option<u32> {
        let base = self.config.api_base.trim_end_matches('/');
        let root = base.strip_suffix("/v1").unwrap_or(base);
        let loaded: OllamaLoaded = self.get_json(format!("{root}/api/ps")).await?;
        loaded
            .models
            .into_iter()
            .find(|model| model.name == self.config.profile.provider_model)
            .and_then(|model| model.context_length)
    }

    fn request_body(
        &self,
        pending: &[ChatMessage],
    ) -> Result<serde_json::Map<String, Value>, ModelError> {
        let history = self
            .history
            .lock()
            .map_err(|_| ModelError::Protocol("Qwen history lock was poisoned".into()))?;
        let mut messages = Vec::with_capacity(history.len() + pending.len() + 1);
        if !self.config.system_prompt.is_empty() {
            messages.push(ChatMessage::system(self.config.system_prompt.clone()));
        }
        // Reasoning is most of what a thinking model writes, so replaying it
        // all would fill a self-hosted context window in a few turns. It goes
        // back only when the profile asks the template to preserve it, or
        // when Moonshot's thinking, and so its preservation, cannot be turned off.
        let profile = &self.config.profile;
        let replay_reasoning = match profile.chat_server {
            ChatServer::Vllm => {
                matches!(profile.reasoning, ReasoningSupport::Toggle)
                    && self.config.preserve_thinking
            }
            ChatServer::Moonshot => profile.reasoning == ReasoningSupport::ProviderManaged,
            ChatServer::DashScope | ChatServer::DeepSeek | ChatServer::Ollama => false,
        };
        messages.extend(history.iter().map(|message| {
            let mut message = message.clone();
            if !replay_reasoning {
                message.reasoning_content = None;
            }
            message
        }));
        messages.extend_from_slice(pending);
        drop(history);

        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(self.config.profile.provider_model));
        let mut messages = with_image_parts(json!(messages));
        if self.explicit_cache() {
            mark_for_cache(&mut messages);
        }
        body.insert("messages".into(), messages);
        body.insert("stream".into(), json!(true));
        body.insert("stream_options".into(), json!({ "include_usage": true }));

        if let Some(max_tokens) = self.config.max_output_tokens {
            body.insert("max_tokens".into(), json!(max_tokens));
        }
        match self.config.profile.chat_server {
            ChatServer::Vllm => self.insert_vllm_controls(&mut body),
            ChatServer::DashScope => self.insert_dashscope_controls(&mut body),
            ChatServer::Moonshot | ChatServer::DeepSeek => self.insert_moonshot_controls(&mut body),
            ChatServer::Ollama => self.insert_ollama_controls(&mut body),
        }
        if !self.config.tools.is_empty() {
            let tools = self
                .config
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        }
                    })
                })
                .collect::<Vec<_>>();
            body.insert("tools".into(), Value::Array(tools));
            body.insert("tool_choice".into(), json!("auto"));
            // An adapter may expose less than a model can do and never more,
            // per RFC-0001 section 5. Asking a profile that says no for
            // parallel calls would be asking for more.
            body.insert(
                "parallel_tool_calls".into(),
                json!(self.config.profile.parallel_tool_calls),
            );
        }

        Ok(body)
    }

    fn insert_vllm_controls(&self, body: &mut serde_json::Map<String, Value>) {
        if let Some(budget) = self.config.thinking_budget {
            body.insert("thinking_token_budget".into(), json!(budget));
        }
        self.insert_sampling(body);
        if matches!(self.config.profile.reasoning, ReasoningSupport::Toggle) {
            let mut template = serde_json::Map::new();
            if let Some(enable_thinking) = self.config.enable_thinking {
                template.insert("enable_thinking".into(), json!(enable_thinking));
            }
            if self.config.preserve_thinking {
                template.insert("preserve_thinking".into(), json!(true));
            }
            if !template.is_empty() {
                body.insert("chat_template_kwargs".into(), Value::Object(template));
            }
        }
    }

    /// Measured 2026-11-04 on Ollama 0.32.15: `reasoning_effort` of `none` is
    /// the one thinking switch its Chat Completions surface honours. `think`,
    /// `chat_template_kwargs` and a budget are all accepted and ignored.
    fn insert_ollama_controls(&self, body: &mut serde_json::Map<String, Value>) {
        self.insert_sampling(body);
        if self.config.enable_thinking == Some(false) {
            body.insert("reasoning_effort".into(), json!("none"));
        }
    }

    fn insert_sampling(&self, body: &mut serde_json::Map<String, Value>) {
        let profile_sampling = if matches!(self.config.profile.reasoning, ReasoningSupport::Toggle)
            && self.config.enable_thinking == Some(false)
        {
            Some(SamplingDefaults {
                temperature: 0.7,
                top_p: 0.8,
                top_k: Some(20),
                min_p: Some(0.0),
                presence_penalty: Some(1.5),
                repetition_penalty: Some(1.0),
            })
        } else {
            self.config.profile.sampling
        };
        if let Some(sampling) = self.config.sampling.or(profile_sampling) {
            body.insert("temperature".into(), json!(sampling.temperature));
            body.insert("top_p".into(), json!(sampling.top_p));
            if let Some(top_k) = sampling.top_k {
                body.insert("top_k".into(), json!(top_k));
            }
            if let Some(min_p) = sampling.min_p {
                body.insert("min_p".into(), json!(min_p));
            }
            if let Some(presence_penalty) = sampling.presence_penalty {
                body.insert("presence_penalty".into(), json!(presence_penalty));
            }
            if let Some(repetition_penalty) = sampling.repetition_penalty {
                body.insert("repetition_penalty".into(), json!(repetition_penalty));
            }
        }
    }

    fn insert_dashscope_controls(&self, body: &mut serde_json::Map<String, Value>) {
        if let Some(budget) = self.config.thinking_budget {
            body.insert("thinking_budget".into(), json!(budget));
        }
        if let Some(enable_thinking) = self.config.enable_thinking {
            body.insert("enable_thinking".into(), json!(enable_thinking));
        }
    }

    fn insert_moonshot_controls(&self, body: &mut serde_json::Map<String, Value>) {
        let effort = self.config.reasoning_effort;
        if self.config.enable_thinking == Some(false) || effort == Some(ReasoningEffort::None) {
            body.insert("thinking".into(), json!({"type": "disabled"}));
        } else if let Some(effort) = effort {
            body.insert("reasoning_effort".into(), json!(effort.name()));
        }
    }
}

impl ModelSession for QwenSession {
    fn profile(&self) -> &ModelProfile {
        &self.config.profile
    }

    fn export_state(&self) -> Result<SessionState, ModelError> {
        let history = self
            .history
            .lock()
            .map_err(|_| ModelError::Protocol("Qwen history lock was poisoned".into()))?;
        Ok(SessionState {
            provider: ProviderKind::Qwen,
            model_key: self.config.profile.key.clone(),
            version: STATE_VERSION,
            payload: serde_json::to_value(&*history).map_err(|error| {
                ModelError::Protocol(format!("cannot serialise Qwen history: {error}"))
            })?,
        })
    }

    fn restore_state(&mut self, state: &SessionState) -> Result<(), ModelError> {
        state.check(&self.config.profile, STATE_VERSION)?;
        let restored: Vec<ChatMessage> =
            serde_json::from_value(state.payload.clone()).map_err(|error| {
                ModelError::Configuration(format!("cannot read Qwen history: {error}"))
            })?;
        let mut history = self
            .history
            .lock()
            .map_err(|_| ModelError::Protocol("Qwen history lock was poisoned".into()))?;
        *history = restored;
        Ok(())
    }

    fn elide_tool_results(
        &mut self,
        keep_recent: usize,
        keep_bytes: usize,
    ) -> Result<Elision, ModelError> {
        let mut history = self
            .history
            .lock()
            .map_err(|_| ModelError::Protocol("Qwen history lock was poisoned".into()))?;

        let mut seen = 0_usize;
        let mut elision = Elision::default();
        for message in history.iter_mut().rev() {
            if message.role == Role::Assistant && seen > keep_recent {
                elide_calls(&mut message.tool_calls, &mut elision);
            }
            if message.role != Role::Tool {
                continue;
            }
            seen += 1;
            if seen <= keep_recent {
                continue;
            }
            let Some(content) = message.content.as_ref() else {
                continue;
            };
            let bytes = content.len();
            if bytes <= keep_bytes.max(ELIDED_MARKER_FLOOR) {
                continue;
            }
            let replacement = elided_marker(bytes);
            elision.bytes_reclaimed += bytes.saturating_sub(replacement.len());
            elision.results_elided += 1;
            // The tool_call_id is left alone: the provider needs every call to
            // keep a matching result, and an elided one is still a result.
            message.content = Some(replacement);
        }
        Ok(elision)
    }

    fn discover_limits(&mut self) -> ModelFuture<'_, ()> {
        Box::pin(async move {
            if self.limits_discovered {
                return Ok(());
            }
            // The profile records the model's native window, but a server is
            // often started with less, and only the server knows how much.
            let ollama = self.config.profile.chat_server == ChatServer::Ollama;
            let served = if ollama {
                self.ollama_loaded_window().await
            } else {
                self.served_max_model_len().await
            };
            // Ollama lists a model only once it is loaded, so ask again next turn.
            self.limits_discovered = !ollama || served.is_some();
            if let Some(served) = served {
                let window = &mut self.config.profile.context_window_tokens;
                *window = Some(window.map_or(served, |native| native.min(served)));
            }
            Ok(())
        })
    }

    fn next(&mut self, input: TurnInput) -> ModelFuture<'_, ModelEventStream> {
        Box::pin(async move {
            let input = if self.config.profile.image_input {
                input
            } else {
                input.without_tool_images()
            };
            let mut pending = Self::pending_messages(input);
            {
                let history = self
                    .history
                    .lock()
                    .map_err(|_| ModelError::Protocol("Qwen history lock was poisoned".into()))?;
                answer_orphans(&history, &mut pending);
            }
            let body = self.request_body(&pending)?;
            let response = self.send_with_retry(&body).await?;

            let history = Arc::clone(&self.history);
            let stream = try_stream! {
                let mut chunks = response.bytes_stream();
                let mut decoder = SseDecoder::default();
                let mut parser = QwenStreamParser::default();
                let mut done = false;

                while let Some(chunk) = chunks.next().await {
                    let chunk = chunk.map_err(|error| ModelError::Transport(error.to_string()))?;
                    for data in decoder.push(&chunk)? {
                        if data == "[DONE]" {
                            let (final_events, assistant) = parser.finish()?;
                            commit_history(&history, &pending, assistant)?;
                            for event in final_events {
                                yield event;
                            }
                            done = true;
                            break;
                        }

                        for event in parser.consume(&data)? {
                            yield event;
                        }
                    }
                    if done {
                        break;
                    }
                }

                if !done {
                    Err(ModelError::Protocol(
                        "Qwen stream ended before the [DONE] marker".into(),
                    ))?;
                }
            };

            Ok(Box::pin(stream) as ModelEventStream)
        })
    }
}

/// A request that failed after the model asked for tools leaves the calls of
/// the last recorded message with no result, and a chat server refuses or
/// misreads the next message. Writes an error result for each into `pending`,
/// ahead of the rest, which is where results go.
fn answer_orphans(history: &[ChatMessage], pending: &mut Vec<ChatMessage>) {
    let Some(last) = history.last().filter(|last| last.role == Role::Assistant) else {
        return;
    };
    let orphans: Vec<ChatMessage> = last
        .tool_calls
        .iter()
        .filter(|call| {
            !pending.iter().any(|message| {
                message.role == Role::Tool && message.tool_call_id.as_deref() == Some(&call.id)
            })
        })
        .map(|call| {
            ChatMessage::tool(
                call.id.clone(),
                crate::anthropic::UNANSWERED_CALL.to_owned(),
            )
        })
        .collect();
    pending.splice(0..0, orphans);
}

fn commit_history(
    history: &Mutex<Vec<ChatMessage>>,
    pending: &[ChatMessage],
    assistant: ChatMessage,
) -> Result<(), ModelError> {
    let mut history = history
        .lock()
        .map_err(|_| ModelError::Protocol("Qwen history lock was poisoned".into()))?;
    history.extend(pending.iter().cloned());
    history.push(assistant);
    Ok(())
}

/// Whether a refusal is about the account rather than the request.
///
/// Model Studio's codes for an unpaid balance, a spent allocation and an
/// unbought plan; `Throttling.RateQuota` is a rate limit and is not here.
fn refuses_account(status: u16, body: &str) -> bool {
    const MARKERS: [&str; 8] = [
        "arrearage",
        "allocationquota",
        "insufficient_quota",
        "exceeded your current quota",
        "exceeded_current_quota",
        "insufficient balance",
        "unpurchased",
        "freetieronly",
    ];
    let body = body.to_ascii_lowercase();
    matches!(status, 401..=403) || MARKERS.iter().any(|marker| body.contains(marker))
}

/// A closed set rather than a string, for the same reason as Anthropic's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct ChatMessage {
    role: Role,
    // Every optional field is skipped when empty on the way out and defaulted on
    // the way back in. Without the defaults a message that legitimately has no
    // tool calls serialises fine and then fails to read, which is what the
    // round-trip test caught. Content is the exception: it goes out as null,
    // since Open WebUI's proxy rejects an assistant tool call without the field.
    #[serde(default)]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    /// Data URLs of images a person attached, sent as content parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    images: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ChatToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

impl ChatMessage {
    fn system(content: String) -> Self {
        Self::plain(Role::System, content)
    }

    fn user(content: String) -> Self {
        Self::plain(Role::User, content)
    }

    fn plain(role: Role, content: String) -> Self {
        Self {
            role,
            content: Some(content),
            reasoning_content: None,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    fn tool(tool_call_id: String, content: String) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content),
            reasoning_content: None,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id),
        }
    }
}

/// Rewrites each message carrying `images` into OpenAI-style content parts,
/// the shape vLLM and `DashScope` both read.
fn with_image_parts(mut messages: Value) -> Value {
    for message in messages.as_array_mut().into_iter().flatten() {
        let Some(fields) = message.as_object_mut() else {
            continue;
        };
        let Some(Value::Array(images)) = fields.remove("images") else {
            continue;
        };
        let text = fields
            .remove("content")
            .unwrap_or(Value::String(String::new()));
        let mut parts = vec![json!({"type": "text", "text": text})];
        parts.extend(
            images
                .into_iter()
                .map(|url| json!({"type": "image_url", "image_url": {"url": url}})),
        );
        fields.insert("content".into(), Value::Array(parts));
    }
    messages
}

/// Hollows the long arguments of calls whose results are being elided.
fn elide_calls(calls: &mut [ChatToolCall], elision: &mut Elision) {
    for call in calls {
        let Ok(mut arguments) = serde_json::from_str::<Value>(&call.function.arguments) else {
            continue;
        };
        if elide_arguments(&mut arguments) == 0 {
            continue;
        }
        let shorter = arguments.to_string();
        elision.bytes_reclaimed += call.function.arguments.len().saturating_sub(shorter.len());
        elision.calls_elided += 1;
        call.function.arguments = shorter;
    }
}

/// The only kind of tool call this surface defines. An enum rather than a
/// literal so a restored history is validated rather than trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CallKind {
    Function,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ChatToolCall {
    id: String,
    r#type: CallKind,
    function: ChatFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ChatFunction {
    name: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct QwenStreamParser {
    started: bool,
    content: String,
    reasoning: String,
    tool_calls: BTreeMap<u32, ToolCallAccumulator>,
    finish_reason: Option<StopReason>,
}

impl QwenStreamParser {
    fn consume(&mut self, data: &str) -> Result<Vec<ModelEvent>, ModelError> {
        let chunk: ChatCompletionChunk = serde_json::from_str(data)
            .map_err(|error| ModelError::Protocol(format!("invalid Qwen stream JSON: {error}")))?;
        let mut events = Vec::new();

        if !self.started {
            events.push(ModelEvent::Started {
                response_id: chunk.id.clone(),
            });
            self.started = true;
        }

        if let Some(usage) = chunk.usage {
            let prompt = usage.prompt_tokens_details.unwrap_or_default();
            events.push(ModelEvent::Usage {
                usage: TokenUsage {
                    input_tokens: usage.prompt_tokens,
                    cached_input_tokens: prompt.cached_tokens,
                    cache_write_input_tokens: prompt.cache_write_tokens,
                    output_tokens: usage.completion_tokens,
                    reasoning_tokens: usage
                        .completion_tokens_details
                        .map_or(0, |details| details.reasoning_tokens),
                },
            });
        }

        for choice in chunk.choices {
            if choice.index != 0 {
                return Err(ModelError::Protocol(format!(
                    "Qwen returned unsupported choice index {}",
                    choice.index
                )));
            }
            if let Some(content) = choice.delta.content {
                self.content.push_str(&content);
                if !content.is_empty() {
                    events.push(ModelEvent::TextDelta { text: content });
                }
            }
            if let Some(reasoning) = choice.delta.reasoning_content.or(choice.delta.reasoning) {
                self.reasoning.push_str(&reasoning);
                if !reasoning.is_empty() {
                    events.push(ModelEvent::ReasoningDelta { text: reasoning });
                }
            }
            for delta in choice.delta.tool_calls {
                let accumulator = self.tool_calls.entry(delta.index).or_default();
                let mut argument_delta = None;
                if let Some(id) = delta.id {
                    accumulator.id.push_str(&id);
                }
                if let Some(function) = delta.function {
                    if let Some(name) = function.name {
                        accumulator.name.push_str(&name);
                    }
                    if let Some(arguments) = function.arguments {
                        accumulator.arguments.push_str(&arguments);
                        argument_delta = Some(arguments);
                    }
                }
                if !accumulator.started
                    && !accumulator.id.is_empty()
                    && !accumulator.name.is_empty()
                {
                    events.push(ModelEvent::ToolCallStarted {
                        id: accumulator.id.clone(),
                        name: accumulator.name.clone(),
                    });
                    accumulator.started = true;
                }
                if let Some(delta) = argument_delta {
                    events.push(ModelEvent::ToolCallArgumentsDelta {
                        id: accumulator.id.clone(),
                        delta,
                    });
                }
            }
            if let Some(reason) = choice.finish_reason {
                let reason = parse_finish_reason(&reason)?;
                if self.finish_reason.replace(reason).is_some() {
                    return Err(ModelError::Protocol(
                        "Qwen returned more than one finish reason".into(),
                    ));
                }
            }
        }

        Ok(events)
    }

    fn finish(&mut self) -> Result<(Vec<ModelEvent>, ChatMessage), ModelError> {
        let reason = self.finish_reason.ok_or_else(|| {
            ModelError::Protocol("Qwen sent [DONE] without a finish reason".into())
        })?;
        let mut events = Vec::new();
        let mut wire_calls = Vec::with_capacity(self.tool_calls.len());

        for accumulator in self.tool_calls.values() {
            if accumulator.id.is_empty() || accumulator.name.is_empty() {
                return Err(ModelError::Protocol(
                    "Qwen returned an incomplete tool identity".into(),
                ));
            }
            if !accumulator.started {
                events.push(ModelEvent::ToolCallStarted {
                    id: accumulator.id.clone(),
                    name: accumulator.name.clone(),
                });
            }
            let (arguments, wire_arguments) = match serde_json::from_str(&accumulator.arguments) {
                Ok(arguments) => (arguments, accumulator.arguments.clone()),
                // The output allowance ran out mid-call; the call was never made.
                Err(_) if reason == StopReason::MaxTokens => continue,
                // Handed to the tool set to refuse, so the model can try again.
                // History keeps `{}`, which a provider will accept back.
                Err(error) => (
                    crate::unparsed(&accumulator.arguments, &error),
                    "{}".to_owned(),
                ),
            };
            events.push(ModelEvent::ToolCallCompleted {
                call: ToolCall {
                    id: accumulator.id.clone(),
                    name: accumulator.name.clone(),
                    arguments,
                },
            });
            wire_calls.push(ChatToolCall {
                id: accumulator.id.clone(),
                r#type: CallKind::Function,
                function: ChatFunction {
                    name: accumulator.name.clone(),
                    arguments: wire_arguments,
                },
            });
        }
        events.push(ModelEvent::Finished { reason });

        let assistant = ChatMessage {
            role: Role::Assistant,
            content: (!self.content.is_empty()).then(|| self.content.clone()),
            reasoning_content: (!self.reasoning.is_empty()).then(|| self.reasoning.clone()),
            tool_calls: wire_calls,
            tool_call_id: None,
            images: Vec::new(),
        };
        Ok((events, assistant))
    }
}

fn parse_finish_reason(reason: &str) -> Result<StopReason, ModelError> {
    match reason {
        "stop" => Ok(StopReason::EndTurn),
        "tool_calls" => Ok(StopReason::ToolUse),
        "length" => Ok(StopReason::MaxTokens),
        "content_filter" => Ok(StopReason::Refusal),
        other => Err(ModelError::Protocol(format!(
            "unknown Qwen finish reason {other:?}"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunk {
    id: Option<String>,
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct ModelList {
    data: Vec<ServedModel>,
}

#[derive(Debug, Deserialize)]
struct ServedModel {
    id: String,
    max_model_len: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OllamaLoaded {
    models: Vec<LoadedModel>,
}

#[derive(Debug, Deserialize)]
struct LoadedModel {
    name: String,
    context_length: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    index: u32,
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct Delta {
    content: Option<String>,
    reasoning_content: Option<String>,
    // vLLM renamed the field; 0.32 sends only `reasoning`. Kept apart rather
    // than aliased, because a server sending both would fail as a duplicate.
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCallDelta>,
}

#[derive(Debug, Deserialize)]
struct ToolCallDelta {
    index: u32,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

/// Puts `DashScope`'s `cache_control` marker on the system message and on the
/// newest message with text, turning each one's string content into a text
/// part. Two markers of the four a request may carry: the stable prefix, and
/// everything up to now, which the next turn will extend.
fn mark_for_cache(messages: &mut Value) {
    let Some(messages) = messages.as_array_mut() else {
        return;
    };
    let mut marked = Vec::new();
    if messages
        .first()
        .is_some_and(|first| first["role"] == "system")
    {
        marked.push(0);
    }
    if let Some(last) = messages
        .iter()
        .rposition(|message| message["content"].is_string())
        && !marked.contains(&last)
    {
        marked.push(last);
    }
    for index in marked {
        let content = &mut messages[index]["content"];
        if let Some(text) = content.as_str().map(str::to_owned) {
            *content = json!([{
                "type": "text",
                "text": text,
                "cache_control": {"type": "ephemeral"}
            }]);
        }
    }
}

#[derive(Debug, Deserialize)]
struct Usage {
    prompt_tokens: u64,
    completion_tokens: u64,
    prompt_tokens_details: Option<PromptTokenDetails>,
    completion_tokens_details: Option<CompletionTokenDetails>,
}

#[derive(Debug, Default, Deserialize)]
struct PromptTokenDetails {
    #[serde(default)]
    cached_tokens: u64,
    /// Moonshot's. Part of `prompt_tokens`, as the cached reads are.
    #[serde(default)]
    cache_write_tokens: u64,
}

#[derive(Debug, Deserialize)]
struct CompletionTokenDetails {
    #[serde(default)]
    reasoning_tokens: u64,
}

#[derive(Debug, Default)]
struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
    started: bool,
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use futures_util::TryStreamExt;
    use pretty_assertions::assert_eq;
    use tokio::io::AsyncReadExt;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    use super::*;
    use crate::test_server::serve_in_turn;
    use crate::test_server::status;

    #[test]
    fn calls_a_failed_request_left_unanswered_get_an_error_result_first() {
        let call = |id: &str| ChatToolCall {
            id: id.into(),
            r#type: CallKind::Function,
            function: ChatFunction {
                name: "read".into(),
                arguments: "{}".into(),
            },
        };
        let history = [
            ChatMessage::plain(Role::User, "finish the wave".to_owned()),
            ChatMessage {
                role: Role::Assistant,
                content: None,
                reasoning_content: None,
                images: Vec::new(),
                tool_calls: vec![call("call-1"), call("call-2")],
                tool_call_id: None,
            },
        ];
        let mut pending = vec![
            ChatMessage::tool("call-2".into(), "ok".into()),
            ChatMessage::user("continue".to_owned()),
        ];

        answer_orphans(&history, &mut pending);

        let ids: Vec<_> = pending
            .iter()
            .map(|message| message.tool_call_id.as_deref())
            .collect();
        assert_eq!(ids, [Some("call-1"), Some("call-2"), None]);
        assert_eq!(
            pending[0].content.as_deref(),
            Some(crate::anthropic::UNANSWERED_CALL)
        );

        let mut answered = vec![ChatMessage::user("thanks".to_owned())];
        answer_orphans(&history[..1], &mut answered);
        assert_eq!(answered.len(), 1);
    }

    #[test]
    fn a_spent_quota_is_an_account_refusal_and_a_rate_limit_is_not() {
        assert!(refuses_account(
            429,
            r#"{"error":{"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"}}"#
        ));
        assert!(refuses_account(
            400,
            r#"{"code":"Arrearage","message":"Access denied"}"#
        ));
        assert!(refuses_account(401, "invalid api key"));
        assert!(refuses_account(
            429,
            r#"{"error":{"message":"Your account org-0123 <ak-0123> is suspended due to insufficient balance, please recharge your account or check your plan and billing details","type":"exceeded_current_quota_error"}}"#
        ));
        assert!(!refuses_account(
            429,
            r#"{"error":{"code":"Throttling.RateQuota","message":"Requests rate limit exceeded"}}"#
        ));
        assert!(!refuses_account(400, "context length exceeded"));
    }

    #[test]
    fn state_round_trips_into_a_request_that_is_byte_identical() {
        let profile = crate::builtin_profile("qwen3-coder-next").unwrap();
        let build = || {
            QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile.clone())).unwrap()
        };
        let original = build();
        original.history.lock().unwrap().extend([
            ChatMessage::plain(Role::User, "read the file".to_owned()),
            ChatMessage {
                role: Role::Assistant,
                content: None,
                reasoning_content: None,
                tool_calls: vec![ChatToolCall {
                    id: "call-1".into(),
                    r#type: CallKind::Function,
                    function: ChatFunction {
                        name: "read".into(),
                        arguments: "{\"path\":\"src/lib.rs\"}".into(),
                    },
                }],
                tool_call_id: None,
                images: Vec::new(),
            },
        ]);
        original
            .history
            .lock()
            .unwrap()
            .extend(QwenSession::pending_messages(TurnInput::ToolResults {
                results: vec![dino_protocol::ToolResult {
                    call_id: "call-1".into(),
                    output: dino_protocol::ToolOutput::success("fn main() {}"),
                }],
                note: Some("[dino: verified]".into()),
            }));

        let state = original.export_state().unwrap();
        let mut restored = build();
        restored.restore_state(&state).unwrap();
        let history = restored.history.lock().unwrap().clone();
        assert_eq!(history[2].content.as_deref(), Some("fn main() {}"));
        assert_eq!(history[3].role, Role::User);
        assert_eq!(history[3].content.as_deref(), Some("[dino: verified]"));

        let pending = QwenSession::pending_messages(TurnInput::User {
            content: "and now?".into(),
        });
        assert_eq!(
            restored.request_body(&pending).unwrap(),
            original.request_body(&pending).unwrap()
        );
    }

    #[test]
    fn elision_hollows_the_oldest_tool_messages_and_keeps_their_ids() {
        let profile = crate::builtin_profile("qwen3-coder-next").unwrap();
        let mut session =
            QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile)).unwrap();
        {
            let mut history = session.history.lock().unwrap();
            for index in 0..4 {
                history.push(ChatMessage {
                    role: Role::Tool,
                    content: Some("y".repeat(1_000)),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(format!("call-{index}")),
                    images: Vec::new(),
                });
            }
            // An assistant turn between them must survive untouched.
            history.push(ChatMessage::plain(
                Role::Assistant,
                "carrying on".to_owned(),
            ));
        }

        let elision = session.elide_tool_results(2, ELIDED_MARKER_FLOOR).unwrap();

        let history = session.history.lock().unwrap();
        assert_eq!(elision.results_elided, 2);
        for (index, message) in history.iter().take(4).enumerate() {
            let content = message.content.as_deref().unwrap();
            if index < 2 {
                assert!(content.starts_with("[dino elided"), "{index}");
            } else {
                assert_eq!(content.len(), 1_000, "{index}");
            }
            assert_eq!(
                message.tool_call_id.as_deref(),
                Some(&*format!("call-{index}"))
            );
        }
        assert_eq!(history[4].content.as_deref(), Some("carrying on"));
    }

    #[test]
    fn elision_keeps_results_under_the_floor_it_is_given() {
        let profile = crate::builtin_profile("qwen3-coder-next").unwrap();
        let mut session =
            QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile)).unwrap();
        session.history.lock().unwrap().extend([
            ChatMessage::tool("diary".into(), "d".repeat(288)),
            ChatMessage::tool("page".into(), "p".repeat(7_000)),
        ]);

        let elision = session.elide_tool_results(0, 1_024).unwrap();

        let history = session.history.lock().unwrap();
        assert_eq!(elision.results_elided, 1);
        assert_eq!(history[0].content.as_deref().unwrap().len(), 288);
        assert!(
            history[1]
                .content
                .as_deref()
                .unwrap()
                .starts_with("[dino elided 7000 bytes")
        );
    }

    #[test]
    fn elision_hollows_long_arguments_of_old_calls_and_keeps_recent_ones() {
        let profile = crate::builtin_profile("qwen3-coder-next").unwrap();
        let mut session =
            QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile)).unwrap();
        let write = |id: &str| ChatMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: None,
            tool_calls: vec![ChatToolCall {
                id: id.into(),
                r#type: CallKind::Function,
                function: ChatFunction {
                    name: "write_file".into(),
                    arguments: json!({"path": "src/lib.rs", "content": "z".repeat(5_000)})
                        .to_string(),
                },
            }],
            tool_call_id: None,
            images: Vec::new(),
        };
        let result = |id: &str| ChatMessage::tool(id.into(), "wrote src/lib.rs".into());
        session.history.lock().unwrap().extend([
            write("old"),
            result("old"),
            write("new"),
            result("new"),
        ]);

        let elision = session.elide_tool_results(1, ELIDED_MARKER_FLOOR).unwrap();

        let history = session.history.lock().unwrap();
        assert_eq!(elision.calls_elided, 1);
        assert!(elision.bytes_reclaimed > 4_500, "{elision:?}");
        let old: Value =
            serde_json::from_str(&history[0].tool_calls[0].function.arguments).unwrap();
        assert_eq!(old["path"], "src/lib.rs");
        assert!(
            old["content"]
                .as_str()
                .unwrap()
                .starts_with("[dino elided 5000 bytes")
        );
        assert_eq!(history[0].tool_calls[0].id, "old");
        let new: Value =
            serde_json::from_str(&history[2].tool_calls[0].function.arguments).unwrap();
        assert_eq!(new["content"].as_str().unwrap().len(), 5_000);

        drop(history);
        let again = session.elide_tool_results(1, ELIDED_MARKER_FLOOR).unwrap();
        assert_eq!(again.calls_elided, 0, "a marker is not elided again");
    }

    #[test]
    fn invalid_arguments_become_a_marked_call_rather_than_a_dead_run() {
        let mut parser = QwenStreamParser::default();
        let chunks = [
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"exec","arguments":"{\"command\": cargo --version}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ];
        for chunk in chunks {
            parser.consume(chunk).unwrap();
        }

        let (events, assistant) = parser.finish().unwrap();

        let call = events
            .iter()
            .find_map(|event| match event {
                ModelEvent::ToolCallCompleted { call } => Some(call),
                _ => None,
            })
            .unwrap();
        let unparsed = &call.arguments[dino_protocol::UNPARSED_ARGUMENTS];
        assert_eq!(unparsed["raw"], "{\"command\": cargo --version}");
        assert!(
            unparsed["error"]
                .as_str()
                .unwrap()
                .contains("expected value")
        );
        // History carries valid JSON, which the provider will accept back.
        assert_eq!(assistant.tool_calls[0].function.arguments, "{}");
    }

    #[test]
    fn parser_reads_reasoning_in_the_shape_vllm_0_32_sends() {
        let mut parser = QwenStreamParser::default();
        let chunks = [
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"reasoning":"check the "},"finish_reason":null}]}"#,
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"reasoning":"borrow"},"finish_reason":null}]}"#,
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"content":"Done."},"finish_reason":"stop"}]}"#,
        ];
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(parser.consume(chunk).unwrap());
        }
        let (_, assistant) = parser.finish().unwrap();

        let reasoning: String = events
            .iter()
            .filter_map(|event| match event {
                ModelEvent::ReasoningDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "check the borrow");
        // Carried on the assistant message, so the next turn replays it.
        assert_eq!(
            assistant.reasoning_content.as_deref(),
            Some("check the borrow")
        );
    }

    #[test]
    fn moonshot_cache_writes_are_recorded_inside_the_input() {
        let mut parser = QwenStreamParser::default();
        let events = parser
            .consume(r#"{"id":"chat-1","choices":[],"usage":{"prompt_tokens":5232,"completion_tokens":8,"total_tokens":5240,"prompt_tokens_details":{"cache_write_tokens":5120}}}"#)
            .unwrap();

        assert_eq!(
            events.last(),
            Some(&ModelEvent::Usage {
                usage: TokenUsage {
                    input_tokens: 5232,
                    cached_input_tokens: 0,
                    cache_write_input_tokens: 5120,
                    output_tokens: 8,
                    reasoning_tokens: 0,
                }
            })
        );
    }

    #[test]
    fn parser_accumulates_reasoning_text_tools_and_usage() {
        let mut parser = QwenStreamParser::default();
        let chunks = [
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"reasoning_content":"inspect "},"finish_reason":null}]}"#,
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"content":"I will read.","tool_calls":[{"index":0,"id":"call-1","function":{"name":"read_file","arguments":"{\"path\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chat-1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"src/lib.rs\"}"}}]},"finish_reason":"tool_calls"}]}"#,
            r#"{"id":"chat-1","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":2}}}"#,
        ];
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(parser.consume(chunk).unwrap());
        }
        let (final_events, assistant) = parser.finish().unwrap();
        events.extend(final_events);

        assert_eq!(
            events.last(),
            Some(&ModelEvent::Finished {
                reason: StopReason::ToolUse
            })
        );
        assert!(events.iter().any(|event| matches!(
            event,
            ModelEvent::ToolCallCompleted { call }
                if call.arguments == json!({"path": "src/lib.rs"})
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            ModelEvent::Usage { usage }
                if usage.cached_input_tokens == 4 && usage.reasoning_tokens == 2
        )));
        assert_eq!(assistant.reasoning_content.as_deref(), Some("inspect "));
        assert_eq!(assistant.tool_calls.len(), 1);
        let started = events
            .iter()
            .position(|event| matches!(event, ModelEvent::ToolCallStarted { .. }))
            .unwrap();
        let arguments = events
            .iter()
            .position(|event| matches!(event, ModelEvent::ToolCallArgumentsDelta { .. }))
            .unwrap();
        assert!(started < arguments);
    }

    #[test]
    fn a_call_cut_off_by_the_length_limit_is_dropped() {
        let mut parser = QwenStreamParser::default();
        parser
            .consume(
                r#"{"id":"chat-1","choices":[{"index":0,"delta":{"content":"Writing it.","tool_calls":[{"index":0,"id":"call-1","function":{"name":"write_file","arguments":"{\"path\": \"src/li"}}]},"finish_reason":"length"}]}"#,
            )
            .unwrap();

        let (events, assistant) = parser.finish().unwrap();

        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ModelEvent::ToolCallCompleted { .. })),
            "{events:?}"
        );
        assert!(events.contains(&ModelEvent::Finished {
            reason: StopReason::MaxTokens
        }));
        assert!(assistant.tool_calls.is_empty());
        assert_eq!(assistant.content.as_deref(), Some("Writing it."));
    }

    #[test]
    fn request_preserves_provider_native_tool_history_shape() {
        let profile = crate::builtin_profile("qwen3.6-27b").unwrap();
        let mut config = QwenConfig::new("http://127.0.0.1:8000/v1", profile);
        config.enable_thinking = Some(true);
        config.tools.push(ToolDefinition {
            name: "read_file".into(),
            description: "Read a file".into(),
            input_schema: json!({"type": "object"}),
        });
        let session = QwenSession::new(config).unwrap();
        let pending = QwenSession::pending_messages(TurnInput::ToolResults {
            results: vec![dino_protocol::ToolResult {
                call_id: "call-1".into(),
                output: dino_protocol::ToolOutput::success("fn main() {}"),
            }],
            note: Some("[dino: verified]".into()),
        });
        let body = session.request_body(&pending).unwrap();

        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][0]["content"], "fn main() {}");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "[dino: verified]");
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": true, "preserve_thinking": true})
        );
    }

    #[test]
    fn a_thinking_budget_is_sent_only_when_set() {
        let profile = crate::builtin_profile("qwen3.8-27b").unwrap();
        let mut config = QwenConfig::new("http://127.0.0.1:8000/v1", profile);
        let unset = QwenSession::new(config.clone()).unwrap();
        assert!(
            !unset
                .request_body(&[])
                .unwrap()
                .contains_key("thinking_token_budget")
        );

        config.thinking_budget = Some(4_096);
        let set = QwenSession::new(config).unwrap();
        assert_eq!(
            set.request_body(&[]).unwrap()["thinking_token_budget"],
            4_096
        );
    }

    #[test]
    fn images_go_out_as_content_parts_after_the_text() {
        let profile = crate::builtin_profile("qwen3.7-plus").unwrap();
        let session =
            QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile)).unwrap();
        let pending = QwenSession::pending_messages(TurnInput::UserWithImages {
            content: "what is on screen?".into(),
            images: vec![dino_protocol::Image {
                media_type: "image/png".into(),
                data: "iVBORw0K".into(),
            }],
        });

        let body = session.request_body(&pending).unwrap();

        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "what is on screen?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}}
            ])
        );
        assert!(body["messages"][0].get("images").is_none());
    }

    #[test]
    fn pictures_from_a_tool_follow_its_result_in_a_user_message() {
        let profile = crate::builtin_profile("qwen3.7-plus").unwrap();
        let session =
            QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile)).unwrap();
        let pending = QwenSession::pending_messages(TurnInput::ToolResults {
            results: vec![dino_protocol::ToolResult {
                call_id: "call-1".into(),
                output: dino_protocol::ToolOutput::success("[page 3]").with_images(vec![
                    dino_protocol::Image {
                        media_type: "image/png".into(),
                        data: "iVBORw0K".into(),
                    },
                ]),
            }],
            note: Some("[dino: verified]".into()),
        });

        let body = session.request_body(&pending).unwrap();

        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][0]["content"], "[page 3]");
        assert_eq!(
            body["messages"][1]["content"],
            json!([
                {"type": "text", "text": format!("{TOOL_IMAGES}\n\n[dino: verified]")},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}}
            ])
        );
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn explicit_cache_marks_the_system_prompt_and_the_newest_text() {
        let profile = crate::builtin_profile("qwen3.7-max").unwrap();
        let mut config = QwenConfig::new("https://dashscope.example/v1", profile);
        config.system_prompt = "You are Dino.".into();
        config.explicit_cache = true;
        let session = QwenSession::new(config).unwrap();
        let body = session
            .request_body(&[ChatMessage::user("fix the bug".to_owned())])
            .unwrap();

        let marked = |index: usize| body["messages"][index]["content"][0]["cache_control"].clone();
        assert_eq!(marked(0), json!({"type": "ephemeral"}));
        assert_eq!(body["messages"][0]["content"][0]["text"], "You are Dino.");
        assert_eq!(marked(1), json!({"type": "ephemeral"}));
        assert_eq!(body["messages"][1]["content"][0]["text"], "fix the bug");
    }

    #[test]
    fn without_explicit_cache_content_stays_a_string() {
        let profile = crate::builtin_profile("qwen3.7-max").unwrap();
        let mut config = QwenConfig::new("https://dashscope.example/v1", profile);
        config.system_prompt = "You are Dino.".into();
        let session = QwenSession::new(config).unwrap();
        let body = session.request_body(&[]).unwrap();
        assert_eq!(body["messages"][0]["content"], "You are Dino.");
    }

    #[test]
    fn dashscope_takes_thinking_controls_at_the_top_level_and_no_vllm_extensions() {
        let profile = crate::builtin_profile("qwen3.7-plus").unwrap();
        let mut config = QwenConfig::new("https://coding-intl.dashscope.aliyuncs.com/v1", profile);
        config.enable_thinking = Some(false);
        config.thinking_budget = Some(4_096);
        let session = QwenSession::new(config).unwrap();
        session.history.lock().unwrap().push(ChatMessage {
            role: Role::Assistant,
            content: Some("reading".into()),
            reasoning_content: Some("the bug is in wrap".into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            images: Vec::new(),
        });
        let body = session.request_body(&[]).unwrap();

        assert_eq!(body["model"], "qwen3.7-plus");
        assert_eq!(body["enable_thinking"], false);
        assert_eq!(body["thinking_budget"], 4_096);
        for vllm_only in [
            "chat_template_kwargs",
            "thinking_token_budget",
            "top_k",
            "min_p",
            "repetition_penalty",
        ] {
            assert!(!body.contains_key(vllm_only), "sent {vllm_only}");
        }
        let assistant = &body["messages"][0];
        assert_eq!(assistant["role"], "assistant");
        assert!(assistant.get("reasoning_content").is_none());
    }

    #[test]
    fn a_tool_call_without_text_sends_content_as_null() {
        let profile = crate::builtin_profile("qwen3.6-35b-a3b-abliterated").unwrap();
        let session =
            QwenSession::new(QwenConfig::new("http://127.0.0.1:11434/v1", profile)).unwrap();
        session.history.lock().unwrap().push(ChatMessage {
            role: Role::Assistant,
            content: None,
            reasoning_content: None,
            tool_calls: vec![ChatToolCall {
                id: "c1".into(),
                r#type: CallKind::Function,
                function: ChatFunction {
                    name: "read".into(),
                    arguments: r#"{"path":"a.rs"}"#.into(),
                },
            }],
            tool_call_id: None,
            images: Vec::new(),
        });
        let body = session.request_body(&[]).unwrap();

        let assistant = body["messages"][0].as_object().unwrap();
        assert_eq!(assistant.get("content"), Some(&Value::Null));
    }

    #[test]
    fn ollama_takes_reasoning_effort_none_and_nothing_vllm_sends_for_thinking() {
        let body = |enable_thinking: Option<bool>| {
            let profile = crate::builtin_profile("qwen3.6-35b-a3b-abliterated").unwrap();
            let mut config = QwenConfig::new("http://127.0.0.1:11434/v1", profile);
            config.enable_thinking = enable_thinking;
            config.thinking_budget = Some(4_096);
            QwenSession::new(config).unwrap().request_body(&[]).unwrap()
        };

        let off = body(Some(false));
        assert_eq!(off["model"], "huihui_ai/qwen3.6-abliterated:35b");
        assert_eq!(off["reasoning_effort"], "none");
        assert_eq!(off["temperature"], 0.7, "non-thinking sampling");
        for other in [
            "chat_template_kwargs",
            "thinking_token_budget",
            "enable_thinking",
            "thinking",
        ] {
            assert!(!off.contains_key(other), "sent {other}");
        }
        let default = body(None);
        assert!(!default.contains_key("reasoning_effort"));
        assert_eq!(default["temperature"], 0.6);
        assert_eq!(default["top_k"], 20);
    }

    #[test]
    fn moonshot_takes_reasoning_effort_and_none_of_the_dashscope_controls() {
        let body = |effort: Option<ReasoningEffort>, enable_thinking: Option<bool>| {
            let profile = crate::builtin_profile("kimi-k3.1-pro").unwrap();
            let mut config = QwenConfig::new("https://api.moonshot.ai/v1", profile);
            config.reasoning_effort = effort;
            config.enable_thinking = enable_thinking;
            config.thinking_budget = Some(4_096);
            QwenSession::new(config).unwrap().request_body(&[]).unwrap()
        };

        let low = body(Some(ReasoningEffort::Low), None);
        assert_eq!(low["reasoning_effort"], "low");
        for other in ["thinking", "thinking_budget", "enable_thinking"] {
            assert!(!low.contains_key(other), "sent {other}");
        }
        let disabled = json!({"type": "disabled"});
        assert_eq!(
            body(Some(ReasoningEffort::None), None)["thinking"],
            disabled
        );
        let off = body(Some(ReasoningEffort::High), Some(false));
        assert_eq!(off["thinking"], disabled);
        assert!(!off.contains_key("reasoning_effort"));
        let default = body(None, None);
        assert!(!default.contains_key("reasoning_effort") && !default.contains_key("thinking"));
    }

    #[test]
    fn an_always_thinking_kimi_is_sent_no_thinking_or_sampling_controls() {
        let profile = crate::builtin_profile("kimi-k2.7-code").unwrap();
        let mut config = QwenConfig::new("https://api.moonshot.ai/v1", profile);
        config.thinking_budget = Some(4_096);
        let body = QwenSession::new(config).unwrap().request_body(&[]).unwrap();

        assert_eq!(body["model"], "kimi-k2.7-code");
        for other in [
            "reasoning_effort",
            "thinking",
            "thinking_budget",
            "enable_thinking",
            "temperature",
            "top_p",
        ] {
            assert!(!body.contains_key(other), "sent {other}");
        }
    }

    #[test]
    fn an_effort_the_profile_does_not_list_is_refused() {
        let refused = |key: &str, effort: ReasoningEffort| {
            let profile = crate::builtin_profile(key).unwrap();
            let mut config = QwenConfig::new("https://api.moonshot.ai/v1", profile);
            config.reasoning_effort = Some(effort);
            matches!(
                QwenSession::new(config),
                Err(ModelError::Configuration(message)) if message.contains("does not offer")
            )
        };

        assert!(refused("kimi-k3.1-pro", ReasoningEffort::Max));
        assert!(refused("qwen3.7-plus", ReasoningEffort::Low));
        assert!(!refused("kimi-k3.1-pro", ReasoningEffort::Low));
        assert!(refused("kimi-k2.7-code", ReasoningEffort::Low));
        assert!(refused("deepseek-flash", ReasoningEffort::Medium));
        assert!(!refused("deepseek-flash", ReasoningEffort::Max));
    }

    #[test]
    fn deepseek_takes_moonshot_thinking_controls() {
        let body = |effort| {
            let profile = crate::builtin_profile("deepseek-flash").unwrap();
            let mut config = QwenConfig::new("https://api.deepseek.com/v1", profile);
            config.reasoning_effort = Some(effort);
            QwenSession::new(config).unwrap().request_body(&[]).unwrap()
        };
        assert_eq!(body(ReasoningEffort::Low)["reasoning_effort"], "low");
        assert_eq!(
            body(ReasoningEffort::None)["thinking"],
            json!({"type": "disabled"})
        );
    }

    #[test]
    fn reasoning_is_replayed_only_when_the_profile_preserves_thinking() {
        let replayed = |key: &str| {
            let profile = crate::builtin_profile(key).unwrap();
            let session =
                QwenSession::new(QwenConfig::new("http://127.0.0.1:8000/v1", profile)).unwrap();
            session.history.lock().unwrap().push(ChatMessage {
                role: Role::Assistant,
                content: Some("reading".into()),
                reasoning_content: Some("the bug is in wrap".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
                images: Vec::new(),
            });
            let body = session.request_body(&[]).unwrap();
            let assistant = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find(|message| message["role"] == "assistant")
                .unwrap()
                .clone();
            assistant.get("reasoning_content").cloned()
        };

        assert_eq!(replayed("qwen3.8-27b"), None);
        assert_eq!(replayed("qwen3.6-27b"), Some(json!("the bug is in wrap")));
        assert_eq!(replayed("kimi-k3.1-pro"), None);
        assert_eq!(
            replayed("kimi-k2.7-code"),
            Some(json!("the bug is in wrap"))
        );
    }

    #[test]
    fn parallel_tool_calls_follows_the_profile_rather_than_the_adapter() {
        let profile = crate::builtin_profile("qwen3-8b").unwrap();
        assert!(
            !profile.parallel_tool_calls,
            "fixture assumes a serial model"
        );
        let mut config = QwenConfig::new("http://127.0.0.1:8000/v1", profile);
        config.tools = vec![ToolDefinition {
            name: "read".into(),
            description: "read a file".into(),
            input_schema: json!({"type": "object"}),
        }];
        let session = QwenSession::new(config).unwrap();
        let pending = QwenSession::pending_messages(TurnInput::User {
            content: "hello".into(),
        });

        let body = session.request_body(&pending).unwrap();

        assert_eq!(body["parallel_tool_calls"], false);
    }

    #[test]
    fn non_thinking_qwen_3_6_uses_its_own_sampling_profile() {
        let profile = crate::builtin_profile("qwen3.6-35b-a3b").unwrap();
        let mut config = QwenConfig::new("http://127.0.0.1:8000/v1", profile);
        config.enable_thinking = Some(false);
        let session = QwenSession::new(config).unwrap();
        let pending = QwenSession::pending_messages(TurnInput::User {
            content: "hello".into(),
        });
        let body = session.request_body(&pending).unwrap();

        assert_eq!(body["temperature"], 0.7);
        assert_eq!(body["top_p"], 0.8);
        assert_eq!(body["presence_penalty"], 1.5);
    }

    #[tokio::test]
    async fn session_posts_and_streams_a_plain_answer() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 2_048];
            let expected_length = loop {
                let read = socket.read(&mut buffer).await.unwrap();
                assert_ne!(read, 0, "request ended before its body");
                request.extend_from_slice(&buffer[..read]);
                if let Some(headers_end) = find_bytes(&request, b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..headers_end]);
                    let content_length = headers
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap();
                    let expected_length = headers_end + 4 + content_length;
                    if request.len() >= expected_length {
                        break expected_length;
                    }
                }
            };

            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
                )
                .await
                .unwrap();
            socket
                .write_all(
                    b"data: {\"id\":\"chat-live\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\n",
                )
                .await
                .unwrap();
            socket.write_all(b"data: [DONE]\n\n").await.unwrap();

            request.truncate(expected_length);
            String::from_utf8(request).unwrap()
        });

        let profile = crate::builtin_profile("qwen3-coder-next").unwrap();
        let config = QwenConfig::new(format!("http://{address}/v1"), profile);
        let mut session = QwenSession::new(config).unwrap();
        let stream = session
            .next(TurnInput::User {
                content: "say hello".into(),
            })
            .await
            .unwrap();
        let events = stream.try_collect::<Vec<_>>().await.unwrap();
        let request = server.await.unwrap();

        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(request.contains("\"content\":\"say hello\""));
        assert!(
            events.iter().any(|event| {
                matches!(event, ModelEvent::TextDelta { text } if text == "hello")
            })
        );
        assert_eq!(
            events.last(),
            Some(&ModelEvent::Finished {
                reason: StopReason::EndTurn
            })
        );
    }

    /// Answers one request with `body` as JSON, and returns the request head.
    async fn serve_json_once(body: &'static str) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 2_048];
            while find_bytes(&request, b"\r\n\r\n").is_none() {
                let read = socket.read(&mut buffer).await.unwrap();
                assert_ne!(read, 0);
                request.extend_from_slice(&buffer[..read]);
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&request).into_owned()
        });
        (base, server)
    }

    const SSE_HELLO: &str = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\ndata: {\"id\":\"chat-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

    fn quick_retries(base: String) -> QwenSession {
        quick_retries_with(base, crate::builtin_profile("qwen3.8-27b").unwrap())
    }

    fn quick_retries_with(base: String, profile: crate::ModelProfile) -> QwenSession {
        let mut config = QwenConfig::new(base, profile);
        config.retry = RetryPolicy {
            attempts: 3,
            first_delay: Duration::from_millis(1),
        };
        QwenSession::new(config).unwrap()
    }

    #[tokio::test]
    async fn a_proxy_that_briefly_loses_the_server_is_retried() {
        let (base, server) = serve_in_turn(vec![
            "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into(),
            "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                .into(),
            SSE_HELLO.into(),
        ])
        .await;
        let mut session = quick_retries(base);

        let events: Vec<_> = session
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        assert!(events.contains(&ModelEvent::TextDelta {
            text: "hello".into()
        }));
        assert_eq!(server.await.unwrap(), 3);
    }

    #[tokio::test]
    async fn a_kimi_turn_of_several_calls_is_answered_call_by_call_in_order() {
        let chunks = [
            r#"{"id":"chat-k","choices":[{"index":0,"delta":{"role":"assistant","content":"","tool_calls":[{"index":0,"id":"functions.read:0","type":"function","function":{"name":"read","arguments":""}}]},"finish_reason":null}]}"#,
            r#"{"id":"chat-k","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"functions.read:1","type":"function","function":{"name":"read","arguments":"{\"path\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chat-k","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":\"src/a.rs\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chat-k","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\"src/b.rs\"}"}},{"index":2,"id":"functions.todo:2","type":"function","function":{"name":"todo","arguments":"{\"items\":[]}"}}]},"finish_reason":"tool_calls"}]}"#,
        ];
        let stream = chunks.iter().fold(String::new(), |mut stream, chunk| {
            let _ = write!(stream, "data: {chunk}\n\n");
            stream
        });
        let (base, _server) = serve_in_turn(vec![format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{stream}data: [DONE]\n\n"
        )])
        .await;
        let profile = crate::builtin_profile("kimi-k3.1-pro").unwrap();
        let mut config = QwenConfig::new(base, profile);
        config.tools = vec![ToolDefinition {
            name: "read".into(),
            description: "read a file".into(),
            input_schema: json!({"type": "object"}),
        }];
        let mut session = QwenSession::new(config).unwrap();

        let events: Vec<_> = session
            .next(TurnInput::User {
                content: "read both".into(),
            })
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let calls: Vec<(String, Value)> = events
            .iter()
            .filter_map(|event| match event {
                ModelEvent::ToolCallCompleted { call } => {
                    Some((call.id.clone(), call.arguments.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            calls,
            [
                ("functions.read:0".to_owned(), json!({"path": "src/a.rs"})),
                ("functions.read:1".to_owned(), json!({"path": "src/b.rs"})),
                ("functions.todo:2".to_owned(), json!({"items": []})),
            ]
        );

        let results = TurnInput::ToolResults {
            results: calls
                .iter()
                .map(|(id, _)| dino_protocol::ToolResult {
                    call_id: id.clone(),
                    output: dino_protocol::ToolOutput::success(format!("for {id}")),
                })
                .collect(),
            note: None,
        };
        let body = session
            .request_body(&QwenSession::pending_messages(results))
            .unwrap();
        assert_eq!(body["parallel_tool_calls"], true);
        let messages = body["messages"].as_array().unwrap();
        let [assistant, answers @ ..] = &messages[messages.len() - 4..] else {
            unreachable!()
        };
        let asked: Vec<&Value> = assistant["tool_calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|call| &call["id"])
            .collect();
        assert_eq!(
            asked,
            ["functions.read:0", "functions.read:1", "functions.todo:2"]
        );
        for (answer, (id, _)) in answers.iter().zip(&calls) {
            assert_eq!(answer["role"], "tool");
            assert_eq!(answer["tool_call_id"], json!(id));
            assert_eq!(answer["content"], json!(format!("for {id}")));
        }
    }

    #[tokio::test]
    async fn a_connection_dropped_before_any_response_is_retried() {
        let (base, server) = serve_in_turn(vec![String::new(), SSE_HELLO.into()]).await;
        let mut session = quick_retries(base);

        let events: Vec<_> = session
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        assert!(events.contains(&ModelEvent::TextDelta {
            text: "hello".into()
        }));
        assert_eq!(server.await.unwrap(), 2);
    }

    #[tokio::test]
    async fn the_server_saying_the_model_does_not_exist_is_not_retried() {
        let body =
            r#"{"object":"error","message":"The model `qwen-typo` does not exist.","code":404}"#;
        let (base, server) = serve_in_turn(vec![format!(
            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )])
        .await;
        let mut session = quick_retries(base);

        let error = session
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .err()
            .unwrap();

        assert!(error.to_string().contains("does not exist"), "{error}");
        assert_eq!(server.await.unwrap(), 1);
    }

    #[tokio::test]
    async fn a_local_server_that_is_not_running_fails_fast_with_a_hint() {
        // A loopback port nobody listens on: bind to claim a free one, drop it.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let profile = crate::builtin_profile("qwen3.6-35b-a3b-abliterated").unwrap();
        // The full five-attempt, two-second policy: a transient classification
        // would spend thirty seconds here, so a quick return proves fast-fail.
        let mut session =
            QwenSession::new(QwenConfig::new(format!("http://{addr}/v1"), profile)).unwrap();

        let started = std::time::Instant::now();
        let error = session
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .err()
            .unwrap();

        assert!(matches!(error, ModelError::Offline(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("not running"), "{message}");
        assert!(message.contains("ollama serve"), "{message}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn ollamas_404_for_a_model_not_pulled_suggests_ollama_pull() {
        let body = r#"{"error":{"message":"model 'huihui_ai/qwen3.6-abliterated:35b' not found"}}"#;
        let (base, server) = serve_in_turn(vec![status("404 Not Found", body)]).await;
        let profile = crate::builtin_profile("qwen3.6-35b-a3b-abliterated").unwrap();
        let mut session = quick_retries_with(base, profile);

        let error = session
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .err()
            .unwrap();

        let message = error.to_string();
        assert!(
            message.contains("ollama pull huihui_ai/qwen3.6-abliterated:35b"),
            "{message}"
        );
        assert_eq!(server.await.unwrap(), 1);
    }

    async fn first_error(responses: Vec<String>) -> (ModelError, usize) {
        let (base, server) = serve_in_turn(responses).await;
        let error = quick_retries(base)
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .err()
            .unwrap();
        (error, server.await.unwrap())
    }

    #[tokio::test]
    async fn a_rejected_request_is_typed_and_not_retried() {
        let (error, served) = first_error(vec![status(
            "400 Bad Request",
            r#"{"error":{"message":"invalid tool schema"}}"#,
        )])
        .await;
        assert!(
            matches!(&error, ModelError::Http { status: 400, body, .. } if body.contains("invalid tool schema")),
            "{error}"
        );
        assert_eq!(served, 1);
    }

    #[tokio::test]
    async fn an_error_names_the_provider_the_profile_is_served_by() {
        let (base, server) = serve_in_turn(vec![status(
            "400 Bad Request",
            r#"{"error":{"message":"invalid tool schema"}}"#,
        )])
        .await;
        let kimi = crate::builtin_profile("kimi-k3.1-pro").unwrap();
        let error = quick_retries_with(base, kimi)
            .next(TurnInput::User {
                content: "hi".into(),
            })
            .await
            .err()
            .unwrap();
        assert!(
            error.to_string().starts_with("Moonshot returned 400"),
            "{error}"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_spent_quota_stays_an_account_refusal_and_is_not_retried() {
        let (error, served) = first_error(vec![status(
            "429 Too Many Requests",
            r#"{"error":{"code":"Throttling.AllocationQuota","message":"Allocated quota exceeded"}}"#,
        )])
        .await;
        assert!(
            matches!(&error, ModelError::Account(message) if message.starts_with("Qwen endpoint returned 429 Too Many Requests: ")),
            "{error}"
        );
        assert_eq!(served, 1);
    }

    #[tokio::test]
    async fn a_rate_limit_is_retried_and_its_last_status_reported() {
        let limited = || status("429 Too Many Requests", "slow down");
        let (error, served) = first_error(vec![limited(), limited(), limited()]).await;
        assert!(
            matches!(error, ModelError::Http { status: 429, .. }),
            "{error}"
        );
        assert_eq!(served, 3);
    }

    #[tokio::test]
    async fn the_window_shrinks_to_what_the_server_serves() {
        let (base, server) = serve_json_once(
            r#"{"object":"list","data":[{"id":"other","max_model_len":8192},{"id":"qwen3.8-27b","max_model_len":65536}]}"#,
        )
        .await;
        let profile = crate::builtin_profile("qwen3.8-27b").unwrap();
        let mut session = QwenSession::new(QwenConfig::new(base, profile)).unwrap();

        session.discover_limits().await.unwrap();

        assert_eq!(session.profile().context_window_tokens, Some(65_536));
        assert!(
            server
                .await
                .unwrap()
                .starts_with("GET /v1/models HTTP/1.1\r\n")
        );
    }

    #[tokio::test]
    async fn ollama_narrows_the_window_to_the_one_it_loaded() {
        let (base, server) = serve_json_once(
            r#"{"models":[{"name":"other","context_length":4096},{"name":"huihui_ai/qwen3.6-abliterated:35b","context_length":32768}]}"#,
        )
        .await;
        let profile = crate::builtin_profile("qwen3.6-35b-a3b-abliterated").unwrap();
        let mut session = QwenSession::new(QwenConfig::new(base, profile)).unwrap();

        session.discover_limits().await.unwrap();

        assert_eq!(session.profile().context_window_tokens, Some(32_768));
        assert!(session.limits_discovered);
        assert!(
            server
                .await
                .unwrap()
                .starts_with("GET /api/ps HTTP/1.1\r\n")
        );
    }

    #[tokio::test]
    async fn ollama_is_asked_again_until_the_model_is_loaded() {
        let (base, _server) = serve_json_once(r#"{"models":[]}"#).await;
        let profile = crate::builtin_profile("qwen3.6-35b-a3b-abliterated").unwrap();
        let mut session = QwenSession::new(QwenConfig::new(base, profile)).unwrap();

        session.discover_limits().await.unwrap();

        assert_eq!(session.profile().context_window_tokens, Some(262_144));
        assert!(!session.limits_discovered);
    }

    #[tokio::test]
    async fn requests_name_their_client() {
        let (base, server) = serve_json_once(r#"{"object":"list","data":[]}"#).await;
        let profile = crate::builtin_profile("qwen3.7-plus").unwrap();
        let mut session = QwenSession::new(QwenConfig::new(base, profile)).unwrap();

        session.discover_limits().await.unwrap();

        let head = server.await.unwrap().to_ascii_lowercase();
        assert!(head.contains("\r\nuser-agent: dino/"), "{head}");
    }

    #[tokio::test]
    async fn a_server_that_reports_no_limit_leaves_the_profile_alone() {
        let (base, _server) =
            serve_json_once(r#"{"object":"list","data":[{"id":"qwen3.8-27b"}]}"#).await;
        let profile = crate::builtin_profile("qwen3.8-27b").unwrap();
        let mut session = QwenSession::new(QwenConfig::new(base, profile)).unwrap();

        session.discover_limits().await.unwrap();

        assert_eq!(session.profile().context_window_tokens, Some(262_144));
    }

    fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }
}
