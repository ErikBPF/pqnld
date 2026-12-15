// pqnld-rs — turn any served vLLM/OpenAI model into a typed decision engine.
//
// Drop-in replacement for the Python sidecar: renders a Decision Index question
// with letter-labelled options, reads the model's answer-slot distribution over
// those labels in one (or ceil(n/128)) chat requests, and serves the typed
// distribution at POST /v1/decide (alias /v1/systemone). A /v1/chat/completions
// shim answers decision JSON and returns a notice for ordinary chat.
//
// The readout route comes from a models/<name>.json descriptor (lettered|echo|
// auto). "auto" probes the model at startup and falls back to echo when the
// lettered readout does not hold. Option labels are tokenizer-verified single
// tokens; questions with more than 26 options relabel with an extended
// single-token alphabet and the shared prompt is split across requests when the
// engine's 128 explicit-token cap is exceeded.
use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::{Mutex, Semaphore};

mod engine;
mod labels;
mod mcp;

#[cfg(test)]
mod tests_readout;

use engine::{Engine, EngineError};

const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz";
const MAX_LOGPROB_IDS: usize = 128;
const MAX_QUESTION_WORKERS: usize = 1;
const DEFAULT_BATCH: usize = 16;
const DEFAULT_CACHE_SIZE: usize = 256;

const SYSTEM_PROMPT: &str = "You are a decision engine. Read the state, then answer the question by replying with exactly one option key from the list. Do not explain.";
const LETTER_SYSTEM_PROMPT: &str = "You are a decision engine. Read the state, then answer the question by replying with exactly one option letter from the list. Do not explain.";
const CHAT_TEMPLATE: &str = "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n";
const PROBE_STATE: &str = "The sky is blue.";
const CHAT_NOTICE: &str = "This model is a typed decision engine. Send a JSON object with 'state' and 'questions' (Decision Index format) as the user message.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Lettered,
    Echo,
}

fn default_readout() -> String {
    "auto".to_string()
}
fn default_letters() -> String {
    LETTERS.to_string()
}
fn default_temperature() -> f64 {
    1.0
}
fn default_system_prompt() -> String {
    SYSTEM_PROMPT.to_string()
}
fn default_letter_system_prompt() -> String {
    LETTER_SYSTEM_PROMPT.to_string()
}
fn default_chat_template() -> Option<String> {
    Some(CHAT_TEMPLATE.to_string())
}
fn default_engine_profile() -> String {
    "full".to_string()
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedChoice {
    id: String,
    keys: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct ModelSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fixed_choice: Option<FixedChoice>,
    #[serde(default = "default_readout")]
    readout: String,
    #[serde(default = "default_letters")]
    letters: String,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default)]
    enable_thinking: bool,
    #[serde(default = "default_system_prompt")]
    system_prompt: String,
    #[serde(default = "default_letter_system_prompt")]
    letter_system_prompt: String,
    #[serde(default = "default_chat_template")]
    chat_template: Option<String>,
    #[serde(default = "default_engine_profile")]
    engine_profile: String,
    #[serde(default)]
    specific_token_scores: bool,
    /// Which surface the lettered readout uses on llama.cpp: `chat` (default)
    /// sends the rendered question through `/v1/chat/completions` with the letter
    /// system prompt, `native` keeps the raw `/completion` prompt. Ignored by the
    /// other engine kinds, which have their own surfaces.
    #[serde(default)]
    lettered_surface: Option<String>,
    /// *Starting* width for the generic top-k read when the exact-id path is
    /// unavailable. The readout escalates from here while option labels are
    /// missing; it is not a ceiling.
    #[serde(default)]
    top_k_floor: Option<usize>,
    /// Widest generic top-k read the deployment serves. OpenAI-compatible
    /// servers default to 20; a decision-oriented server declares its real
    /// width, which caps both the request and the escalation ladder.
    #[serde(default)]
    max_top_k: Option<usize>,
    /// Certify an answer from a partial read: when some offered labels never appear
    /// in the read, answer with the visible distribution only if the visible winner
    /// provably beats every unread label (top-k is ordered, so each unread token's
    /// probability is at most the read's last entry).
    #[serde(default)]
    allow_partial_readout: bool,
}

impl Default for ModelSpec {
    fn default() -> Self {
        ModelSpec {
            fixed_choice: None,
            readout: default_readout(),
            letters: default_letters(),
            temperature: default_temperature(),
            enable_thinking: false,
            system_prompt: default_system_prompt(),
            letter_system_prompt: default_letter_system_prompt(),
            chat_template: default_chat_template(),
            engine_profile: default_engine_profile(),
            specific_token_scores: false,
            lettered_surface: None,
            top_k_floor: None,
            max_top_k: None,
            allow_partial_readout: false,
        }
    }
}

struct Lru {
    map: HashMap<String, Value>,
    order: VecDeque<String>,
    cap: usize,
}

impl Lru {
    fn new(cap: usize) -> Self {
        Lru {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap,
        }
    }

    fn touch(&mut self, key: &str) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.to_string());
    }

    fn get(&mut self, key: &str) -> Option<Value> {
        if self.map.contains_key(key) {
            self.touch(key);
            self.map.get(key).cloned()
        } else {
            None
        }
    }

    fn put(&mut self, key: String, value: Value) {
        if self.map.contains_key(&key) {
            self.touch(&key);
        } else {
            self.order.push_back(key.clone());
        }
        self.map.insert(key, value);
        while self.map.len() > self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }
}

#[derive(Clone)]
struct Ctx {
    engine: Arc<dyn Engine>,
    model: String,
    spec: Arc<ModelSpec>,
    temperature: f64,
    batch: usize,
    extended: Arc<Vec<char>>,
    mode: Arc<Mutex<Option<Mode>>>,
    cache: Arc<StdMutex<Lru>>,
    label_ids: Arc<Mutex<HashMap<String, u32>>>,
    sem: Arc<Semaphore>,
    workers: usize,
    /// Default label permutation seed for the lettered readout; `None` keeps the
    /// historical in-order binding. A question may override it with `label_seed`.
    label_seed: Option<u64>,
}

/// The label permutation seed for one question: the question's own `label_seed`
/// when present, otherwise the process default.
fn question_label_seed(ctx: &Ctx, question: &Value) -> Option<u64> {
    question
        .get("label_seed")
        .and_then(Value::as_u64)
        .or(ctx.label_seed)
}

/// What the running engine can and cannot do, for operators and for tests.
fn capabilities_report(ctx: &Ctx) -> Value {
    let caps = ctx.engine.capabilities();
    json!({
        "engine": match caps.surface {
            engine::Surface::ChatCompletions => "chat-completions",
            engine::Surface::Completions => "completions",
            engine::Surface::NativeGenerate => "native-generate",
            engine::Surface::Score => "score",
        },
        "tokenize": caps.tokenize,
        "exact_ids": caps.exact_ids,
        "top_k": caps.top_k,
        "prompt_logprobs": caps.prompt_logprobs,
        "max_top_k": caps.max_top_k,
        "read_width_start": read_ladder(0, ctx.spec.top_k_floor, caps.max_top_k)[0],
        "read_width_ladder": read_ladder(0, ctx.spec.top_k_floor, caps.max_top_k),
        "lettered_surface": if lettered_chat_surface(ctx.spec.lettered_surface.as_deref()) { "chat" } else { "native" },
        "readout": ctx.spec.readout,
        "letters": ctx.spec.letters.chars().count(),
        "unsupported": {
            "exact_token_ids": !caps.exact_ids,
            "prompt_logprob_echo": !caps.prompt_logprobs,
        },
    })
}

/// The llama.cpp lettered surface: `native` opts out, everything else (including
/// the default) uses the measured chat surface.
fn lettered_chat_surface(lettered_surface: Option<&str>) -> bool {
    !matches!(lettered_surface, Some("native"))
}

/// Read widths to try on the generic top-k path, narrowest first. The engine has
/// no exact-id scoring here, so a label the server ranks below the read width is
/// simply invisible; a bounded ladder finds the width the model actually needs
/// instead of refusing a question that a wider read would answer.
fn read_ladder(options: usize, floor: Option<usize>, served: Option<usize>) -> Vec<usize> {
    let requested = topk_request_size(options, floor);
    let start = served.map(|served| requested.min(served)).unwrap_or(requested);
    let mut ladder = vec![start];
    for step in [512usize, 2048, 4096] {
        if step > start && served.map(|served| step <= served).unwrap_or(true) {
            ladder.push(step);
        }
    }
    // The served width is the last rung even when it is not one of the fixed
    // steps: reading narrower than the deployment allows would refuse questions
    // a full-width read answers.
    if let Some(served) = served {
        if served > start && !ladder.contains(&served) {
            ladder.push(served);
        }
    }
    ladder
}

/// Width of the generic top-k read. The default keeps the historical floor of
/// 20; an exact-id-less engine (llama.cpp) can declare a wider read because its
/// answer-slot distribution may rank option labels far below the default.
fn topk_request_size(options: usize, floor: Option<usize>) -> usize {
    match floor {
        Some(floor) => std::cmp::max(options, 20).max(floor),
        None => std::cmp::max(options, 20),
    }
}

fn extended_labels() -> Vec<char> {    let mut v = Vec::new();
    for c in 'a'..='z' {
        v.push(c);
    }
    for c in 'A'..='Z' {
        v.push(c);
    }
    for c in '0'..='9' {
        v.push(c);
    }
    for c in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".chars() {
        v.push(c);
    }
    for cp in 0x391u32..0x3AA {
        if let Some(c) = char::from_u32(cp) {
            v.push(c);
        }
    }
    for cp in 0x3B1u32..0x3CA {
        if let Some(c) = char::from_u32(cp) {
            v.push(c);
        }
    }
    for cp in 0x410u32..0x450 {
        if let Some(c) = char::from_u32(cp) {
            v.push(c);
        }
    }
    // CJK Unified Ideographs: single-token labels in Qwen-family tokenizers
    // widen the readout past the ~208 Latin/Greek/Cyrillic letters.
    for cp in 0x4E00u32..0x4E80 {
        if let Some(c) = char::from_u32(cp) {
            v.push(c);
        }
    }
    v
}

fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => {
            let mut buf = Vec::new();
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, PyFormatter);
            if other.serialize(&mut ser).is_err() {
                return serde_json::to_string(other).unwrap_or_default();
            }
            String::from_utf8(buf).unwrap_or_default()
        }
    }
}

/// Render an f64 the way Python's `repr`/`json.dumps` does, so a state round
/// tripped through Python and Rust produces byte-identical prompts.
fn py_float(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".to_string() } else { "0.0".to_string() };
    }
    let sci = format!("{:e}", f);
    let (mant, exp) = match sci.split_once('e') {
        Some(parts) => parts,
        None => return sci,
    };
    let exp: i32 = exp.parse().unwrap_or(0);
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| *c != '-' && *c != '.').collect();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let e = exp as usize;
            if digits.len() > e + 1 {
                out.push_str(&digits[..e + 1]);
                out.push('.');
                out.push_str(&digits[e + 1..]);
            } else {
                out.push_str(&digits);
                for _ in digits.len()..=e {
                    out.push('0');
                }
                out.push_str(".0");
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-exp - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.abs()));
    }
    out
}

struct PyFormatter;

impl serde_json::ser::Formatter for PyFormatter {
    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(py_float(value).as_bytes())
    }
}

fn is_empty_state(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

fn letter_of(token: &str, allowed: &HashSet<String>) -> Option<String> {
    let t = token.trim();
    // Exact offered label first: a descriptor may offer labels that differ only by
    // case ("a" beside "B"), and lowercasing both would fold them into one and
    // discard the label the read actually returned.
    if t.chars().count() == 1 && allowed.contains(t) {
        return Some(t.to_string());
    }
    let lowered = t.to_lowercase();
    if lowered.chars().count() == 1 && allowed.contains(&lowered) {
        Some(lowered)
    } else {
        None
    }
}

async fn label_id(ctx: &Ctx, label: &str, required: bool) -> Result<Option<u32>, EngineError> {
    if let Some(id) = ctx.label_ids.lock().await.get(label) {
        return Ok(Some(*id));
    }
    if !ctx.engine.capabilities().tokenize {
        return if required {
            Err(EngineError::Unsupported(
                "engine has no tokenize endpoint".to_string(),
            ))
        } else {
            Ok(None)
        };
    }
    let tokens = ctx.engine.tokenize(label).await?;
    let id = if tokens.len() == 1 { Some(tokens[0]) } else { None };
    match id {
        Some(i) => {
            ctx.label_ids.lock().await.insert(label.to_string(), i);
            Ok(Some(i))
        }
        None if required => Err(EngineError::Unsupported(format!(
            "option label {label:?} is not a single token"
        ))),
        None => Ok(None),
    }
}

async fn labels(ctx: &Ctx, count: usize) -> Result<Vec<String>, EngineError> {
    let letters: Vec<char> = ctx.spec.letters.chars().collect();
    if count <= letters.len() {
        return Ok(letters[..count].iter().map(|c| c.to_string()).collect());
    }
    let mut out = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    for c in ctx.extended.iter() {
        if out.len() == count {
            break;
        }
        let s = c.to_string();
        if let Some(id) = label_id(ctx, &s, false).await? {
            if seen.insert(id) {
                out.push(s);
            }
        }
    }
    if out.len() < count {
        return Err(EngineError::Unsupported(format!(
            "tokenizer has only {} single-token option labels, need {count}",
            out.len()
        )));
    }
    Ok(out)
}

fn render_lettered(state: &Value, question: &Value, keys: &[String], labels: &[String]) -> String {
    let mut lines = vec!["State:".to_string()];
    lines.push(if is_empty_state(state) {
        "(empty)".to_string()
    } else {
        text(state)
    });
    lines.push(String::new());
    lines.push("Question:".to_string());
    let instructions = question
        .get("instructions")
        .cloned()
        .unwrap_or(Value::String(String::new()));
    lines.push(text(&instructions));
    lines.push(String::new());
    lines.push("Options:".to_string());
    let criteria = question.get("criteria").and_then(|c| c.as_object());
    for (label, key) in labels.iter().zip(keys.iter()) {
        let description = criteria.and_then(|m| m.get(key));
        let rendered = match description {
            Some(Value::Null) | None => key.clone(),
            Some(v) => text(v),
        };
        lines.push(format!("{label}) {rendered}"));
    }
    lines.push(String::new());
    lines.push("Reply with exactly one option letter.".to_string());
    lines.join("\n")
}

fn render_prompt(state: &Value, question: &Value) -> String {
    let mut lines = vec!["State:".to_string()];
    lines.push(if is_empty_state(state) {
        "(empty)".to_string()
    } else {
        text(state)
    });
    lines.push(String::new());
    lines.push("Question:".to_string());
    let instructions = question
        .get("instructions")
        .cloned()
        .unwrap_or(Value::String(String::new()));
    lines.push(text(&instructions));
    lines.push(String::new());
    let qtype = question.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let criteria: Vec<(String, Value)> = if qtype == "choice" {
        question
            .get("criteria")
            .and_then(|c| c.as_object())
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default()
    } else {
        vec![
            ("false".to_string(), Value::String("False".to_string())),
            ("true".to_string(), Value::String("True".to_string())),
        ]
    };
    lines.push("Options:".to_string());
    for (key, description) in criteria {
        let rendered = if description.is_null() {
            key.clone()
        } else {
            text(&description)
        };
        lines.push(format!("{key}: {rendered}"));
    }
    lines.push(String::new());
    lines.push("Reply with exactly one option key.".to_string());
    lines.join("\n")
}

async fn letter_scores(
    ctx: &Ctx,
    state: &Value,
    question: &Value,
    keys: &[String],
) -> Result<(Vec<f64>, i64, Option<String>), EngineError> {
    let option_labels = labels(ctx, keys.len()).await?;
    let option_labels = match question_label_seed(ctx, question) {
        Some(seed) => labels::permuted(option_labels, seed),
        None => option_labels,
    };
    let body = if ctx.spec.fixed_choice.is_some() {
        format!("State:\n{}\n\nReply with exactly one option letter.", text(state))
    } else {
        render_lettered(state, question, keys, &option_labels)
    };
    let capabilities = ctx.engine.capabilities();
    let specific = ctx.spec.specific_token_scores && capabilities.exact_ids;

    let mut id_by_label: HashMap<String, u32> = HashMap::new();
    let mut label_by_id: HashMap<u32, String> = HashMap::new();
    if specific {
        for label in &option_labels {
            let id = label_id(ctx, label, true).await?.ok_or_else(|| {
                EngineError::Unsupported(format!("option label {label:?} is not a single token"))
            })?;
            id_by_label.insert(label.clone(), id);
            label_by_id.insert(id, label.clone());
        }
        let distinct: HashSet<u32> = id_by_label.values().copied().collect();
        if distinct.len() != option_labels.len() {
            return Err(EngineError::Unsupported(
                "option labels do not have distinct token IDs".to_string(),
            ));
        }
    }

    let chunks: Vec<Vec<String>> = if specific {
        option_labels
            .chunks(MAX_LOGPROB_IDS)
            .map(|c| c.to_vec())
            .collect()
    } else {
        vec![option_labels.clone()]
    };

    let mut by_label: HashMap<String, f64> = HashMap::new();
    let mut usage_tokens: i64 = 0;
    let mut top_token: Option<String> = None;
    // the smallest probability in the widest generic read: an upper bound for every
    // offered label the read did not return
    let mut read_floor: Option<f64> = None;
    for chunk in &chunks {
        if specific {
            let ids: Vec<u32> = chunk.iter().map(|label| id_by_label[label]).collect();
            let scores = ctx.engine.score_token_ids(&body, &ids).await?;
            if top_token.is_none() {
                if let Some((id, _)) = scores.first() {
                    top_token = label_by_id.get(id).cloned();
                }
            }
            for (id, logprob) in scores {
                if let Some(label) = label_by_id.get(&id) {
                    by_label.entry(label.clone()).or_insert(logprob);
                }
            }
        } else {
            let ladder =
                read_ladder(keys.len(), ctx.spec.top_k_floor, ctx.engine.capabilities().max_top_k);
            let last = *ladder.last().expect("the ladder is never empty");
            for width in ladder {
                let scores = ctx.engine.topk(&body, width).await?;
                if top_token.is_none() {
                    let mut best: Option<(f64, String)> = None;
                    for (token, logprob) in &scores {
                        if best.as_ref().map(|(b, _)| *logprob > *b).unwrap_or(true) {
                            best = Some((*logprob, token.clone()));
                        }
                    }
                    top_token = best.map(|(_, token)| token);
                }
                read_floor = scores.iter().map(|(_, lp)| *lp).fold(None, |acc: Option<f64>, lp| {
                    Some(acc.map(|a| a.min(lp)).unwrap_or(lp))
                });
                let mut found: HashMap<String, f64> = HashMap::new();
                let allowed: HashSet<String> = option_labels.iter().cloned().collect();
                for (token, logprob) in scores {
                    if let Some(label) = letter_of(&token, &allowed) {
                        if option_labels.contains(&label) {
                            found.entry(label).or_insert(logprob);
                        }
                    }
                }
                let complete = option_labels.iter().all(|l| found.contains_key(l));
                by_label = found;
                if complete {
                    break;
                }
                if width != last {
                    eprintln!(
                        "readout: width {width} saw {} of {} option labels, escalating to the next rung",
                        by_label.len(),
                        option_labels.len()
                    );
                }
            }
        }
        usage_tokens = ctx.engine.last_usage();
    }

    let missing: Vec<String> = option_labels
        .iter()
        .filter(|l| !by_label.contains_key(*l))
        .cloned()
        .collect();
    if !missing.is_empty() {
        // A partial read still determines the answer when the visible winner is
        // provably above every unread token: top-k is ordered by probability, so
        // each unread label's probability is at most the read's smallest entry.
        if ctx.spec.allow_partial_readout {
            if let (Some(floor), Some((winner, _))) = (
                read_floor,
                option_labels
                    .iter()
                    .filter_map(|l| by_label.get(l).map(|p| (l.clone(), *p)))
                    .max_by(|a, b| a.1.total_cmp(&b.1)),
            ) {
                let visible: f64 = by_label.values().map(|lp| lp.exp()).sum();
                let unread_mass = (1.0 - visible).max(0.0);
                if floor.exp() < by_label[&winner].exp() {
                    eprintln!(
                        "readout: partial read certified ({winner} beats the {:.3e} floor; \
                         {unread_mass:.3} of the mass unread, renormalised over {} of {} labels)",
                        floor.exp(),
                        by_label.len(),
                        option_labels.len()
                    );
                    // an unread label contributes no probability mass: a floor log-prob
                    // keeps the softmax finite instead of inventing an infinity
                    let scores: Vec<f64> = option_labels
                        .iter()
                        .map(|l| by_label.get(l).copied().unwrap_or(-1e30))
                        .collect();
                    return Ok((scores, usage_tokens, top_token));
                }
                return Err(EngineError::Unsupported(format!(
                    "partial read not certified: {} offered label(s) unread and the floor \
                     {:.3e} is not below the best visible label; widen the read or chunk the options",
                    missing.len(),
                    floor.exp()
                )));
            }
        }
        return Err(EngineError::Unsupported(format!(
            "answer-slot logprobs missing option labels: {} (generic top-k read at widths \
             {ladder}; raise the descriptor's top_k_floor, or use the chat surface via \
             lettered_surface for the lettered readout)",
            missing.join(", "),
            ladder = read_ladder(
                keys.len(),
                ctx.spec.top_k_floor,
                ctx.engine.capabilities().max_top_k,
            )
                .iter()
                .map(|w| w.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    let scores: Vec<f64> = option_labels.iter().map(|l| by_label[l]).collect();
    Ok((scores, usage_tokens, top_token))
}

async fn echo_scores(ctx: &Ctx, context: &str, keys: &[String]) -> Result<(Vec<f64>, i64), EngineError> {
    let mut ordered: Vec<String> = keys.to_vec();
    ordered.sort();
    for pair in ordered.windows(2) {
        if pair[1].starts_with(&pair[0]) {
            return Err(EngineError::Unsupported(
                "echo scoring cannot compare prefix-overlapping option keys".to_string(),
            ));
        }
    }
    if !ctx.engine.capabilities().prompt_logprobs {
        return Err(EngineError::Unsupported(
            "this engine does not expose prompt/continuation logprobs".to_string(),
        ));
    }
    let context_pairs = ctx.engine.prompt_logprobs(context).await?;
    let usable = |pairs: &engine::PromptLogprobs| {
        !pairs.is_empty() && pairs.iter().enumerate().all(|(index, (_, score))| {
            match score {
                Some(score) => score.is_finite(),
                None => index == 0,
            }
        })
    };
    if !usable(&context_pairs) {
        return Err(EngineError::Other("echo response has unusable context scores".to_string()));
    }
    let ctx_tokens: Vec<String> = context_pairs.into_iter().map(|(token, _)| token).collect();
    let mut scores = Vec::new();
    let mut usage_tokens = 0i64;
    for chunk in keys.chunks(ctx.batch) {
        let prompts: Vec<String> = chunk.iter().map(|k| format!("{context}{k}")).collect();
        let batch = ctx.engine.prompt_logprobs_batch(&prompts).await?;
        if batch.len() != chunk.len() {
            return Err(EngineError::Other(format!(
                "echo response has {} scores, expected {}", batch.len(), chunk.len()
            )));
        }
        usage_tokens = ctx.engine.last_usage();
        for pairs in batch {
            if !usable(&pairs) {
                return Err(EngineError::Other("echo response has unusable token scores".to_string()));
            }
            let tokens: Vec<String> = pairs.iter().map(|(token, _)| token.clone()).collect();
            let mut shared = 0;
            while shared < ctx_tokens.len()
                && shared < tokens.len()
                && tokens[shared] == ctx_tokens[shared]
            {
                shared += 1;
            }
            let start = shared.min(pairs.len());
            if start == pairs.len() {
                return Err(EngineError::Other("echo response has no continuation scores".to_string()));
            }
            let score: f64 = pairs[start..].iter().map(|(_, score)| {
                score.ok_or_else(|| EngineError::Other("echo continuation has an unscored token".to_string()))
            }).sum::<Result<_, _>>()?;
            if !score.is_finite() {
                return Err(EngineError::Other("echo continuation score is non-finite".to_string()));
            }
            scores.push(score);
        }
    }
    Ok((scores, usage_tokens))
}

fn echo_context(ctx: &Ctx, state: &Value, question: &Value) -> Result<String, EngineError> {
    let template = ctx.spec.chat_template.as_ref().ok_or_else(|| {
        EngineError::Unsupported(
            "this question needs the echo readout but the model has no chat_template".to_string(),
        )
    })?;
    Ok(template
        .replace("{system}", &ctx.spec.system_prompt)
        .replace("{body}", &render_prompt(state, question)))
}

fn require_template(ctx: &Ctx) -> Result<(), EngineError> {
    if ctx.spec.chat_template.is_none() {
        Err(EngineError::Unsupported(format!(
            "the echo readout for {:?} requires a chat_template",
            ctx.model
        )))
    } else {
        Ok(())
    }
}

async fn probe(ctx: &Ctx) -> Result<Mode, EngineError> {
    let _permit = ctx.sem.acquire().await
        .map_err(|e| EngineError::Other(format!("worker admission failed: {e}")))?;
    let probe_question = json!({
        "type": "choice",
        "instructions": "Which colour is named?",
        "criteria": {"red": "red", "blue": "blue", "green": "green"},
    });
    let keys: Vec<String> = vec!["red".to_string(), "blue".to_string(), "green".to_string()];
    let lettered = match letter_scores(ctx, &Value::String(PROBE_STATE.to_string()), &probe_question, &keys).await {
        Ok((_, _, Some(top))) => {
            let allowed: HashSet<String> =
                ctx.spec.letters.chars().map(|c| c.to_string()).collect();
            letter_of(&top, &allowed).is_some()
        }
        Ok((_, _, None)) => false,
        Err(e @ EngineError::Unsupported(_)) => {
            if ctx.spec.specific_token_scores {
                return Err(e);
            }
            false
        }
        Err(EngineError::Other(_)) => false,
    };
    if lettered {
        Ok(Mode::Lettered)
    } else {
        require_template(ctx)?;
        Ok(Mode::Echo)
    }
}

async fn ensure_mode(ctx: &Ctx) -> Result<Mode, EngineError> {
    let mut current = ctx.mode.lock().await;
    if let Some(mode) = *current {
        return Ok(mode);
    }
    let mode = match ctx.spec.readout.as_str() {
        "lettered" => Mode::Lettered,
        "echo" => {
            require_template(ctx)?;
            Mode::Echo
        }
        "auto" => probe(ctx).await?,
        other => return Err(EngineError::Unsupported(format!("unknown readout {other:?}"))),
    };
    *current = Some(mode);
    Ok(mode)
}

fn validate_question_input(key: &str, question: &Value) -> Result<(), EngineError> {
    if !question.is_object() || question.get("instructions").is_none() {
        return Err(EngineError::Unsupported(format!(
            "{key}: question requires instructions"
        )));
    }
    match question.get("type").and_then(Value::as_str) {
        Some("choice") => {
            let criteria = question.get("criteria").and_then(Value::as_object).ok_or_else(|| {
                EngineError::Unsupported(format!("{key}: choice requires a criteria object"))
            })?;
            if !(2..=255).contains(&criteria.len()) {
                return Err(EngineError::Unsupported(format!(
                    "{key}: a choice takes 2 to 255 options"
                )));
            }
        }
        Some("noul") => {}
        other => {
            return Err(EngineError::Unsupported(format!(
                "{key}: unsupported question type {other:?}"
            )));
        }
    }
    Ok(())
}

async fn score_question(
    ctx: Arc<Ctx>,
    state: Value,
    key: String,
    question: Value,
) -> Result<(String, Value, i64), EngineError> {
    validate_question_input(&key, &question)?;
    let mode = ensure_mode(&ctx).await?;
    let _permit = ctx.sem.acquire().await
        .map_err(|e| EngineError::Other(format!("worker admission failed: {e}")))?;
    let qtype = question
        .get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let keys: Vec<String> = if qtype == "choice" {
        question
            .get("criteria")
            .and_then(|c| c.as_object())
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default()
    } else if qtype == "noul" {
        vec!["false".to_string(), "true".to_string()]
    } else {
        return Err(EngineError::Unsupported(format!(
            "{key}: unsupported question type {qtype:?}"
        )));
    };
    let letter_count = ctx.spec.letters.chars().count();
    let (scores, usage_tokens, _top) = if mode == Mode::Lettered
        && (keys.len() <= letter_count || ctx.spec.specific_token_scores)
    {
        letter_scores(&ctx, &state, &question, &keys).await?
    } else {
        let context = echo_context(&ctx, &state, &question)?;
        let (s, u) = echo_scores(&ctx, &context, &keys).await?;
        (s, u, None)
    };
    let peak = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores
        .iter()
        .map(|s| ((s - peak) / ctx.temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let probs: Vec<f64> = weights.iter().map(|w| w / total).collect();

    let answer = if qtype == "choice" {
        let mut best = 0usize;
        for (i, p) in probs.iter().enumerate() {
            if *p > probs[best] {
                best = i;
            }
        }
        let mut probabilities = Map::new();
        for (k, p) in keys.iter().zip(probs.iter()) {
            probabilities.insert(k.clone(), json!(p));
        }
        json!({
            "type": "choice",
            "choice": keys[best],
            "probabilities": Value::Object(probabilities),
        })
    } else {
        let idx = keys.iter().position(|k| k == "true").unwrap_or(1);
        json!({"type": "noul", "noul": probs[idx]})
    };
    Ok((key, answer, usage_tokens))
}

fn validate(questions: &Map<String, Value>, response: &Value) -> Result<(), String> {
    let answers = response
        .get("answers")
        .and_then(|a| a.as_object())
        .ok_or("no answers object")?;
    if answers.len() != questions.len() || !questions.keys().all(|k| answers.contains_key(k)) {
        return Err("answer keys do not match question keys".to_string());
    }
    for (key, question) in questions {
        let answer = &answers[key];
        let qtype = question.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if answer.get("type").and_then(|t| t.as_str()) != Some(qtype) {
            return Err(format!("{key}: type mismatch"));
        }
        if qtype == "choice" {
            let criteria = question
                .get("criteria")
                .and_then(|c| c.as_object())
                .ok_or("choice question has no criteria")?;
            let choice = answer.get("choice").and_then(|c| c.as_str()).unwrap_or("");
            if !criteria.contains_key(choice) {
                return Err(format!("{key}: choice outside criteria"));
            }
            let probs = answer
                .get("probabilities")
                .and_then(|p| p.as_object())
                .ok_or("choice answer has no probabilities")?;
            if probs.len() != criteria.len() || !criteria.keys().all(|k| probs.contains_key(k)) {
                return Err(format!("{key}: probability keys do not match criteria"));
            }
            let mut sum = 0.0f64;
            for value in probs.values() {
                match value.as_f64() {
                    Some(p) if p.is_finite() && (0.0..=1.0).contains(&p) => sum += p,
                    _ => return Err(format!("{key}: probability out of range")),
                }
            }
            if (sum - 1.0).abs() > 0.01 {
                return Err(format!("{key}: probabilities do not sum to 1"));
            }
        } else if qtype == "noul" {
            match answer.get("noul").and_then(|v| v.as_f64()) {
                Some(v) if v.is_finite() && (0.0..=1.0).contains(&v) => {}
                _ => return Err(format!("{key}: noul out of range")),
            }
        } else {
            return Err(format!("{key}: unsupported question type"));
        }
    }
    Ok(())
}

fn cache_key(ctx: &Ctx, mode: Mode, state: &Value, questions: &Map<String, Value>) -> String {
    let spec = serde_json::to_value(&*ctx.spec).unwrap_or(Value::Null);
    let readout = match mode {
        Mode::Lettered => "lettered",
        Mode::Echo => "echo",
    };
    serde_json::to_string(&json!({
        "model": ctx.model,
        "readout": readout,
        "spec": spec,
        "temperature": ctx.temperature,
        "state": state,
        "questions": questions,
    }))
    .unwrap_or_default()
}

// A dedicated descriptor owns the complete system prompt and ordered labels.
// No request text becomes a system instruction or enters the answer LRU.
async fn fixed_readout(
    ctx: &Arc<Ctx>,
    profile: &FixedChoice,
    state: &Value,
    questions: &Map<String, Value>,
) -> Result<Value, EngineError> {
    let invalid = || EngineError::Unsupported("invalid fixed choice profile or request".into());
    let caps = ctx.engine.capabilities();
    if profile.id.is_empty()
        || ctx.label_seed.is_some()
        || !(2..=26).contains(&profile.keys.len())
        || profile.keys.iter().any(|key| key.trim().is_empty())
        || profile.keys.iter().collect::<HashSet<_>>().len() != profile.keys.len()
        || !ctx.spec.letters.starts_with(&LETTERS[..profile.keys.len()])
        || ctx.spec.letter_system_prompt.trim().is_empty()
        || ctx.spec.letter_system_prompt == LETTER_SYSTEM_PROMPT
        || ctx.spec.readout != "lettered"
        || !ctx.spec.specific_token_scores
        || !caps.exact_ids
        || caps.surface != engine::Surface::ChatCompletions
        || !state.as_str().is_some_and(|s| !s.trim().is_empty())
        || questions.len() != 1
    {
        return Err(invalid());
    }
    let (name, question) = questions.iter().next().ok_or_else(invalid)?;
    if question != &json!({"type":"fixed_choice","profile":profile.id}) {
        return Err(invalid());
    }
    let criteria: Map<String, Value> = profile.keys.iter().cloned()
        .map(|key| (key, Value::Null)).collect();
    let bound = json!({"type":"choice","instructions":"","criteria":criteria});
    let (_, answer, tokens) =
        score_question(ctx.clone(), state.clone(), name.clone(), bound.clone()).await?;
    let response = json!({
        "model": ctx.model, "profile": profile.id,
        "answers": { (name): answer }, "usage": {"input_tokens":tokens}
    });
    validate(&Map::from_iter([(name.clone(), bound)]), &response).map_err(EngineError::Other)?;
    Ok(response)
}

async fn readout_call(
    ctx: Arc<Ctx>,
    state: &Value,
    questions: &Map<String, Value>,
) -> Result<Value, EngineError> {
    if let Some(profile) = &ctx.spec.fixed_choice {
        return fixed_readout(&ctx, profile, state, questions).await;
    }
    if questions.is_empty() {
        return Err(EngineError::Unsupported("questions must be non-empty".to_string()));
    }
    for (key, question) in questions {
        validate_question_input(key, question)?;
    }
    let mode = ensure_mode(&ctx).await?;
    let key = cache_key(&ctx, mode, state, questions);
    if let Some(hit) = ctx.cache.lock().unwrap().get(&key) {
        return Ok(hit);
    }
    let items: Vec<(String, Value)> = questions
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut answers = Map::new();
    let mut input_tokens = 0i64;
    if ctx.workers == 1 {
        for (question_key, question) in items {
            let (question_key, answer, tokens) =
                score_question(ctx.clone(), state.clone(), question_key, question).await?;
            answers.insert(question_key, answer);
            input_tokens += tokens;
        }
    } else {
        let mut handles = tokio::task::JoinSet::new();
        for (question_key, question) in items {
            let ctx = ctx.clone();
            let state = state.clone();
            handles.spawn(async move {
                score_question(ctx.clone(), state, question_key, question).await
            });
        }
        while let Some(result) = handles.join_next().await {
            let error = match result {
                Ok(Ok((question_key, answer, tokens))) => {
                    answers.insert(question_key, answer);
                    input_tokens += tokens;
                    continue;
                }
                Ok(Err(error)) => error,
                Err(e) => EngineError::Other(format!("readout task failed: {e}")),
            };
            handles.abort_all();
            while handles.join_next().await.is_some() {}
            return Err(error);
        }
    }
    // Preserve stored answer order even when concurrent questions finish out of order.
    let answers: Map<String, Value> = questions.keys().filter_map(|key| {
        answers.remove(key).map(|answer| (key.clone(), answer))
    }).collect();
    let response = json!({
        "model": ctx.model,
        "answers": answers,
        "usage": {"input_tokens": input_tokens},
    });
    if let Err(e) = validate(questions, &response) {
        return Err(EngineError::Other(format!("readout self-check failed: {e}")));
    }
    ctx.cache.lock().unwrap().put(key, response.clone());
    Ok(response)
}

fn decision_from_messages(messages: &Value) -> Option<(Value, Map<String, Value>)> {
    let arr = messages.as_array()?;
    let content = arr
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))?
        .get("content")?
        .as_str()?;
    let payload: Value = serde_json::from_str(content).ok()?;
    let questions = payload.get("questions")?.as_object()?.clone();
    let state = payload
        .get("state")
        .cloned()
        .unwrap_or(Value::String(String::new()));
    Some((state, questions))
}

fn json_response(code: u16, value: Value) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(&value).unwrap_or_default();
    Response::builder()
        .status(StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body)))
        .expect("valid response")
}

fn error_response(code: u16, message: String) -> Response<Full<Bytes>> {
    json_response(code, json!({ "error": message }))
}

fn engine_error_response(error: EngineError) -> Response<Full<Bytes>> {
    match error {
        EngineError::Unsupported(message) => error_response(422, message),
        EngineError::Other(message) => error_response(500, message),
    }
}

fn now_epoch() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

async fn handle_decide(ctx: Arc<Ctx>, body: Bytes) -> Response<Full<Bytes>> {
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return error_response(400, format!("bad request: {e}")),
    };
    let state = payload
        .get("state")
        .cloned()
        .unwrap_or(Value::String(String::new()));
    let questions = match payload.get("questions").and_then(|q| q.as_object()) {
        Some(map) => map.clone(),
        None => return error_response(400, "bad request: missing questions".to_string()),
    };
    let mut response = match readout_call(ctx.clone(), &state, &questions).await {
        Ok(response) => response,
        Err(error) => return engine_error_response(error),
    };
    let model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(&ctx.model);
    response["model"] = Value::String(model.to_string());
    json_response(200, response)
}

async fn handle_chat(ctx: Arc<Ctx>, body: Bytes) -> Response<Full<Bytes>> {
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return error_response(400, format!("bad request: {e}")),
    };
    let messages = match payload.get("messages") {
        Some(messages) => messages.clone(),
        None => return error_response(400, "bad request: missing messages".to_string()),
    };
    let (content, tokens) = match decision_from_messages(&messages) {
        None => (CHAT_NOTICE.to_string(), 0i64),
        Some((state, questions)) => match readout_call(ctx.clone(), &state, &questions).await {
            Ok(response) => {
                let toks = response
                    .get("usage")
                    .and_then(|u| u.get("input_tokens"))
                    .and_then(|t| t.as_i64())
                    .unwrap_or(0);
                (serde_json::to_string(&response).unwrap_or_default(), toks)
            }
            Err(error) => return engine_error_response(error),
        },
    };
    let model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(&ctx.model)
        .to_string();
    let completion = json!({
        "id": "chatcmpl-decision",
        "object": "chat.completion",
        "created": now_epoch(),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens},
    });
    if payload.get("stream").and_then(|s| s.as_bool()).unwrap_or(false) {
        return stream_response(&completion);
    }
    json_response(200, completion)
}

fn stream_response(completion: &Value) -> Response<Full<Bytes>> {
    let choice = &completion["choices"][0];
    let chunks = vec![
        json!({
            "id": completion["id"],
            "object": "chat.completion.chunk",
            "created": completion["created"],
            "model": completion["model"],
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": choice["message"]["content"]}, "finish_reason": null}],
        }),
        json!({
            "id": completion["id"],
            "object": "chat.completion.chunk",
            "created": completion["created"],
            "model": completion["model"],
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": completion["usage"],
        }),
    ];
    let mut body = String::new();
    for chunk in chunks {
        body.push_str(&format!(
            "data: {}\n\n",
            serde_json::to_string(&chunk).unwrap_or_default()
        ));
    }
    body.push_str("data: [DONE]\n\n");
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(Full::new(Bytes::from(body)))
        .expect("valid response")
}

async fn route(req: Request<Incoming>, ctx: Arc<Ctx>) -> Response<Full<Bytes>> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    match (method.as_str(), path.as_str()) {
        ("GET", "/healthz") => json_response(200, json!({"status": "ok"})),
        ("GET", "/v1/capabilities") => json_response(200, capabilities_report(&ctx)),
        ("POST", "/v1/systemone") | ("POST", "/v1/decide") => match req.into_body().collect().await {
            Ok(body) => handle_decide(ctx, body.to_bytes()).await,
            Err(e) => error_response(400, format!("bad request: {e}")),
        },
        ("POST", "/v1/chat/completions") => match req.into_body().collect().await {
            Ok(body) => handle_chat(ctx, body.to_bytes()).await,
            Err(e) => error_response(400, format!("bad request: {e}")),
        },
        _ => error_response(404, "not found".to_string()),
    }
}

async fn serve_connection<I>(io: I, ctx: Arc<Ctx>)
where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let service = service_fn(move |req| {
        let ctx = ctx.clone();
        async move { Ok::<_, Infallible>(route(req, ctx).await) }
    });
    let _ = hyper::server::conn::http1::Builder::new()
        .serve_connection(TokioIo::new(io), service)
        .await;
}

async fn accept_tcp(listener: TcpListener, ctx: Arc<Ctx>) {
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let ctx = ctx.clone();
                tokio::spawn(async move { serve_connection(stream, ctx).await });
            }
            Err(e) => eprintln!("tcp accept error: {e}"),
        }
    }
}

async fn accept_uds(listener: UnixListener, ctx: Arc<Ctx>) {
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let ctx = ctx.clone();
                tokio::spawn(async move { serve_connection(stream, ctx).await });
            }
            Err(e) => eprintln!("uds accept error: {e}"),
        }
    }
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn env_first(primary: &str, legacy: &str) -> Option<String> {
    std::env::var(primary)
        .ok()
        .or_else(|| std::env::var(legacy).ok())
}

fn load_spec(models_dir: &str, name: &str) -> ModelSpec {
    let path = format!("{models_dir}/{name}.json");
    let expected = std::env::var_os("PQNLD_DESCRIPTOR_SHA256");
    let data = std::fs::read_to_string(&path);
    if let Some(pin) = expected {
        use sha2::{Digest, Sha256};
        let data = data.expect("missing pinned descriptor");
        let digest = format!("{:x}", Sha256::digest(data.as_bytes()));
        assert!(pin.to_str() == Some(&digest), "descriptor checksum mismatch");
        return serde_json::from_str(&data).unwrap_or_else(|_| panic!("invalid pinned descriptor"));
    }
    let spec: ModelSpec = data.ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    assert!(spec.fixed_choice.is_none(), "fixed_choice requires PQNLD_DESCRIPTOR_SHA256");
    spec
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let engine_url = arg_value(&args, "--vllm-url")
        .or_else(|| env_first("PQNLD_VLLM_URL", "DECISION_VLLM_URL"))
        .unwrap_or_else(|| "http://127.0.0.1:11542".to_string());
    let engine_url = engine_url.trim_end_matches('/').to_string();
    let model = arg_value(&args, "--model")
        .or_else(|| env_first("PQNLD_MODEL", "DECISION_MODEL"))
        .unwrap_or_else(|| "qwen38-27b".to_string());
    let descriptor = arg_value(&args, "--descriptor")
        .or_else(|| env_first("PQNLD_DESCRIPTOR", "DECISION_DESCRIPTOR"));
    let models_dir = arg_value(&args, "--models-dir")
        .or_else(|| env_first("PQNLD_MODELS_DIR", "DECISION_MODELS_DIR"))
        .unwrap_or_else(|| "models".to_string());
    let host = arg_value(&args, "--host")
        .or_else(|| env_first("PQNLD_HOST", "DECISION_HOST"))
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let port: u16 = arg_value(&args, "--port")
        .or_else(|| env_first("PQNLD_PORT", "DECISION_PORT"))
        .and_then(|p| p.parse().ok())
        .unwrap_or(11560);
    let uds = arg_value(&args, "--uds");
    let timeout: u64 = arg_value(&args, "--timeout")
        .and_then(|t| t.parse().ok())
        .unwrap_or(600);
    let workers: usize = arg_value(&args, "--workers")
        .and_then(|w| w.parse().ok())
        .unwrap_or(MAX_QUESTION_WORKERS)
        .max(1);
    let label_seed: Option<u64> = arg_value(&args, "--label-permute-seed")
        .or_else(|| env_first("PQNLD_LABEL_PERMUTE_SEED", "DECISION_LABEL_PERMUTE_SEED"))
        .and_then(|s| s.parse().ok());

    let spec = load_spec(&models_dir, descriptor.as_deref().unwrap_or(&model));
    let temperature = arg_value(&args, "--temperature")
        .and_then(|t| t.parse().ok())
        .or_else(|| {
            env_first("PQNLD_TEMPERATURE", "DECISION_TEMPERATURE").and_then(|t| t.parse().ok())
        })
        .or(Some(spec.temperature))
        .unwrap_or(1.0);
    if !temperature.is_finite() || temperature <= 0.0 {
        panic!("temperature must be finite and > 0");
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(timeout))
        .build()
        .expect("http client");
    let engine_kind = arg_value(&args, "--engine-kind")
        .or_else(|| env_first("PQNLD_ENGINE_KIND", "DECISION_ENGINE_KIND"))
        .unwrap_or_else(|| "vllm".to_string());
    let kind = if engine_kind == "auto" {
        engine::detect_kind(&client, &engine_url).await
    } else {
        match engine::parse_kind(&engine_kind) {
            Some(kind) => kind,
            None => {
                eprintln!("unknown engine kind {engine_kind:?} (vllm|llamacpp|sglang|openai|auto)");
                std::process::exit(1);
            }
        }
    };
    let engine = engine::build(
        kind,
        client,
        engine_url.clone(),
        model.clone(),
        spec.letter_system_prompt.clone(),
        spec.enable_thinking,
        spec.max_top_k,
        lettered_chat_surface(spec.lettered_surface.as_deref()),
    );
    let ctx = Arc::new(Ctx {
        engine,
        model: model.clone(),
        spec: Arc::new(spec),
        temperature,
        batch: DEFAULT_BATCH,
        extended: Arc::new(extended_labels()),
        mode: Arc::new(Mutex::new(None)),
        cache: Arc::new(StdMutex::new(Lru::new(DEFAULT_CACHE_SIZE))),
        label_ids: Arc::new(Mutex::new(HashMap::new())),
        sem: Arc::new(Semaphore::new(workers)),
        workers,
        label_seed,
    });

    let mode = match ensure_mode(&ctx).await {
        Ok(mode) => mode,
        Err(EngineError::Unsupported(message)) | Err(EngineError::Other(message)) => {
            eprintln!("startup failed: {message}");
            std::process::exit(1);
        }
    };
    let mode_name = match mode {
        Mode::Lettered => "lettered",
        Mode::Echo => "echo",
    };

    if args.iter().any(|a| a == "--mcp") {
        eprintln!("pqnld-rs MCP stdio server -> {engine_url} (readout={mode_name})");
        mcp::serve(ctx.clone()).await;
        return;
    }

    if let Some(uds_path) = uds.clone() {
        let _ = std::fs::remove_file(&uds_path);
        let listener = UnixListener::bind(&uds_path).expect("bind unix socket");
        eprintln!("pqnld-rs listening on unix:{uds_path} -> {engine_url} (readout={mode_name})");
        let ctx = ctx.clone();
        tokio::spawn(async move { accept_uds(listener, ctx).await });
    }

    let bind = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind).await.expect("bind tcp");
    eprintln!(
        "decision readout on http://{bind}/v1/decide -> {engine_url} \
         (readout={mode_name}, capabilities={})",
        capabilities_report(&ctx)
    );
    let ctx = ctx.clone();
    tokio::spawn(async move { accept_tcp(listener, ctx).await });

    std::future::pending::<()>().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_float_matches_python_repr() {
        for (value, expected) in [
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (7.249627201966407e-05, "7.249627201966407e-05"),
            (0.00020145927898402295, "0.00020145927898402295"),
            (2.0, "2.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (123.456, "123.456"),
            (-0.0, "-0.0"),
        ] {
            assert_eq!(py_float(value), expected, "value {value}");
        }
    }

    #[test]
    fn text_serializes_json_like_python() {
        assert_eq!(text(&json!({"a": 0.0001})), r#"{"a":0.0001}"#);
        assert_eq!(text(&json!({"a": 7.249627201966407e-05})), r#"{"a":7.249627201966407e-05}"#);
        assert_eq!(text(&json!("plain")), "plain");
    }
}
