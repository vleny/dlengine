//! Process-wide stderr logging. Default output keeps the legacy `dlengine: <message>` text
//! lines; `VLENY_LOG_FORMAT=json` emits one JSON object per line instead. `RUST_LOG` (overridden
//! by `VLENY_RUST_LOG`) selects the filter; the default is `dlengine=info`.

use crate::err::CErr;
use crate::pb;
use std::fmt;
use tracing::field::{Field, Visit};
use tracing::Event;
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::EnvFilter;

const DEFAULT_FILTER: &str = "dlengine=info";

/// Install the global subscriber on stderr. A second call is a no-op.
pub fn init() {
    let json = std::env::var("VLENY_LOG_FORMAT").is_ok_and(|v| v == "json");
    let spec = first_non_empty(&["VLENY_RUST_LOG", "RUST_LOG"]);
    let filter = EnvFilter::builder()
        .with_default_directive(DEFAULT_FILTER.parse().expect("valid default log filter"))
        .parse_lossy(spec);
    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_writer(std::io::stderr);
    let installed = if json {
        builder
            .json()
            .flatten_event(false)
            .with_current_span(false)
            .with_span_list(false)
            .try_init()
    } else {
        builder.event_format(TextFormat).try_init()
    };
    let _ = installed;
}

fn first_non_empty(keys: &[&str]) -> String {
    for key in keys {
        if let Ok(value) = std::env::var(key) {
            if !value.trim().is_empty() {
                return value;
            }
        }
    }
    String::new()
}

/// Legacy text output: `dlengine: <message>` per event, byte-identical to the old `eprintln!`
/// lines so existing scripts and stderr assertions keep working.
struct TextFormat;

/// Streams the event message straight into the output writer; no per-event `String` is built.
struct MessageWriter<'a> {
    writer: Writer<'a>,
    seen: bool,
}

impl Visit for MessageWriter<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" && !self.seen {
            self.seen = true;
            let _ = write!(self.writer, "{value:?}");
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" && !self.seen {
            self.seen = true;
            let _ = self.writer.write_str(value);
        }
    }
}

impl<S, N> FormatEvent<S, N> for TextFormat
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(&self, _ctx: &FmtContext<'_, S, N>, mut writer: Writer<'_>, event: &Event<'_>) -> fmt::Result {
        writer.write_str("dlengine: ")?;
        let mut visitor = MessageWriter { writer, seen: false };
        event.record(&mut visitor);
        visitor.writer.write_str("\n")
    }
}

fn optional_id(id: &str) -> Option<&str> {
    (!id.is_empty()).then_some(id)
}

/// Formats the model/request suffix without allocating; written straight into the message.
#[derive(Debug)]
struct RequestLabel<'a> {
    model_id: Option<&'a str>,
    request_id: Option<&'a str>,
}

impl fmt::Display for RequestLabel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(model_id) = self.model_id {
            write!(f, " for model `{model_id}`")?;
        }
        if let Some(request_id) = self.request_id {
            write!(f, " (request `{request_id}`)")?;
        }
        Ok(())
    }
}

/// One terminal event for a successful inference request, shared by Infer, InferStream and
/// Submit/Collect.
pub(crate) fn inference_ok(model_id: &str, request_id: &str, result: &pb::InferResult) {
    // Skip building the label and timing fields when the event is filtered out.
    if !tracing::enabled!(target: "dlengine::inference", tracing::Level::INFO) {
        return;
    }
    let model_id = optional_id(model_id);
    let request_id = optional_id(request_id);
    let label = RequestLabel { model_id, request_id };
    let timing = result.timing.as_ref();
    let wait_ns = timing.map(|t| t.wait_ns);
    let preprocess_ns = timing.map(|t| t.preprocess_ns);
    let infer_ns = timing.map(|t| t.infer_ns);
    let postprocess_ns = timing.map(|t| t.postprocess_ns);
    let total_ns = timing.map(|t| t.total_ns);
    tracing::info!(
        target: "dlengine::inference",
        model_id,
        request_id,
        outcome = "ok",
        wait_ns,
        preprocess_ns,
        infer_ns,
        postprocess_ns,
        total_ns,
        "inference completed{}: total_ns={} wait_ns={} preprocess_ns={} infer_ns={} postprocess_ns={}",
        label,
        total_ns.unwrap_or(0),
        wait_ns.unwrap_or(0),
        preprocess_ns.unwrap_or(0),
        infer_ns.unwrap_or(0),
        postprocess_ns.unwrap_or(0),
    );
}

/// One terminal event for a failed inference request. `error_code` is omitted when there is
/// no engine error code (e.g. an internal task join failure).
pub(crate) fn inference_failed(model_id: &str, request_id: &str, error_code: Option<&str>, detail: impl fmt::Display) {
    if !tracing::enabled!(target: "dlengine::inference", tracing::Level::WARN) {
        return;
    }
    let model_id = optional_id(model_id);
    let request_id = optional_id(request_id);
    let label = RequestLabel { model_id, request_id };
    tracing::warn!(
        target: "dlengine::inference",
        model_id,
        request_id,
        outcome = "error",
        error_code,
        "inference failed{}: {}",
        label,
        detail,
    );
}

/// `"<code>: <message>"` without allocating.
struct ErrorDetail<'a> {
    code: &'a str,
    message: &'a str,
}

impl fmt::Display for ErrorDetail<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

/// One terminal event for a failed inference request carrying an engine error. A request whose
/// panic event (`dlengine::panic`) was already emitted is skipped so each request logs once.
pub(crate) fn inference_error(model_id: &str, request_id: &str, err: &CErr) {
    if err.panic_logged() {
        return;
    }
    let code = err.code.proto().as_str_name();
    let detail = ErrorDetail { code, message: &err.message };
    inference_failed(model_id, request_id, Some(code), &detail);
}

/// Log the terminal result of an already-built `InferResponse` (Submit/Collect results). The
/// caller suppresses this when a panic event was already emitted for the request.
pub(crate) fn inference_response(model_id: &str, response: &pb::InferResponse) {
    match &response.result {
        Some(pb::infer_response::Result::Success(result)) => {
            inference_ok(model_id, &response.request_id, result);
        }
        Some(pb::infer_response::Result::Error(err)) => {
            let code = pb::ErrorCode::try_from(err.code)
                .map(|c| c.as_str_name())
                .unwrap_or("ERROR_CODE_UNSPECIFIED");
            let detail = ErrorDetail { code, message: &err.message };
            inference_failed(model_id, &response.request_id, Some(code), &detail);
        }
        None => inference_failed(model_id, &response.request_id, None, "missing result"),
    }
}
