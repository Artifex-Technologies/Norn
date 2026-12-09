//! Norn: quick decisions about a text, with probabilities, from jevos (a small decision model), on the CPU. Three kinds of
//! question, in jev's wire format:
//! - `noul`: yes or no, answered with P(yes);
//! - `choice`: one option among several, asked as one yes/no question per option against the others;
//! - `score`: a level on a scale, asked as one "this level or higher?" question per level above the lowest.
//!
//! This file is the part that knows no engine: the request and answer shapes, the limits, the prompt layout, and the way
//! yes/no probabilities become a choice or a score. A request is read in the order it was written ([`Json`]): jev asks
//! a choice's options in that order and shows a JSON text in it, and both are part of the prompt. The model sits behind
//! [`Engine`]: llama.cpp's server ([`llama_server`]) for real answers, [`Scripted`] for tests. All the questions about
//! one text share the start of their prompts (the text), so an engine reads the text once.
//!
//! Norn gives probabilities and never decides or allows anything: thresholds and what follows from an answer are the
//! caller's code (docs/CONTRACTS.md). Nothing here may trust a request: every size is checked before the model sees it,
//! and an error is a value ([`Error`]), never a panic.
//!
//! The prompt layout, the answer tokens and the way yes/no answers become a choice or a score are jev's (MIT, Federico Elia and
//! Loris Salsi; github.com/feder-cr/jev: src/prompt.hpp, choice.hpp, score.hpp, wire.cpp), ported; the model jevos is MIT,
//! made from MiniCPM5-1B (openbmb, Apache-2.0).
use serde_json::{json, Value};

pub mod bench;
pub mod client;
mod engine;
mod http;
pub mod llama_server;
mod ordered;
pub mod paths;
pub mod serve;

pub use engine::{Code, Engine, Error, Scripted};
pub use ordered::Json;

/// The longest request line, in bytes.
pub const MAX_REQUEST_BYTES: usize = 262_144;
/// The model's context, in tokens: the text and its longest question must fit.
pub const CONTEXT_TOKENS: usize = 8_192;
/// The longest text as the model reads it (a JSON state written out, with its evidence marks), in bytes: more than
/// fits the context in any language, so a text over it is refused without asking the model server to count it.
pub const MAX_TEXT_BYTES: usize = 65_536;
/// The most questions in one request.
pub const MAX_QUESTIONS: usize = 64;
/// The most options of a choice, and the most levels of a score.
pub const MAX_OPTIONS: usize = 16;
/// The most yes/no prompts one request may become (a choice is one per option, a score one per level above the lowest).
pub const MAX_PROMPTS: usize = 128;
/// The longest question as the model reads it (its instructions with its options or levels), in bytes.
pub const MAX_QUESTION_BYTES: usize = 4_096;
/// The longest question name, in bytes.
pub const MAX_NAME_BYTES: usize = 128;
/// Tokens kept free beside the text and the question: the start token, the answer, and a few for where the two join.
const TOKEN_MARGIN: usize = 8;

/// The question asked when a yes/no question has no instructions (jev's DEFAULT_NOUL).
pub const DEFAULT_NOUL: &str = "Does the evidence support a yes?";
/// The phrasing asked for each option of a choice (jev's CHOICE_PHRASINGS, the one it asks).
pub const CHOICE_PHRASING: &str = "Among the candidates, is it this one?";
/// The phrasing asked for each level of a score (jev's SCORE_PHRASINGS).
pub const SCORE_PHRASING: &str = "Is the answer at the following level or higher?";

/// The evidence block: a plain text as it is (trimmed), anything else as JSON (indent 1 and the keys in the order
/// written, as Python's json.dumps writes it).
pub fn render_state(state: &Json) -> String {
    let body = match state {
        Json::String(s) if !s.to_lowercase().contains("</evidence>") => s.trim().to_string(),
        v => py_json_indent1(v),
    };
    format!("<evidence>\n{body}\n</evidence>")
}

/// Python's json.dumps(v, ensure_ascii=False, indent=1).
fn py_json_indent1(v: &Json) -> String {
    fn go(v: &Json, depth: usize, out: &mut String) {
        let pad = |d: usize| " ".repeat(d);
        match v {
            Json::Object(m) if !m.is_empty() => {
                out.push_str("{\n");
                for (i, (k, x)) in m.iter().enumerate() {
                    out.push_str(&pad(depth + 1));
                    out.push_str(&ordered::quoted(k));
                    out.push_str(": ");
                    go(x, depth + 1, out);
                    if i + 1 < m.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&pad(depth));
                out.push('}');
            }
            Json::Array(a) if !a.is_empty() => {
                out.push_str("[\n");
                for (i, x) in a.iter().enumerate() {
                    out.push_str(&pad(depth + 1));
                    go(x, depth + 1, out);
                    if i + 1 < a.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&pad(depth));
                out.push(']');
            }
            x => out.push_str(&x.to_string()),
        }
    }
    let mut s = String::new();
    go(v, 0, &mut s);
    s
}

/// A value inside a question (an option's description, a level) as the model reads it: a text as it is (trimmed),
/// anything else as JSON on one line with sorted keys (jev's text_of).
fn text_of(v: &Json) -> String {
    match v {
        Json::String(s) => s.trim().to_string(),
        other => other.canonical(),
    }
}

/// A yes/no question's prompt (jev's binary_prompt), without the model's start token: the engine puts that first.
pub fn binary_prompt(state_text: &str, instruction: &str) -> String {
    format!("{state_text}\n\nQuestion: {instruction}\nAnswer:")
}

/// One option of a choice asked against the others (jev's choice_instructions).
pub fn choice_instructions(instructions: &str, options: &[String], i: usize) -> String {
    let mut out = format!("{instructions}\nCandidates:");
    for o in options {
        out.push_str("\n- ");
        out.push_str(o);
    }
    format!("{out}\n{CHOICE_PHRASING}\nCandidate: {}", options[i])
}

/// One level of a score asked as "this level or higher?" (jev's score_instructions).
pub fn score_instructions(instructions: &str, levels: &[String], k: usize) -> String {
    format!("{instructions}\nScale from lowest to highest: {}\n{SCORE_PHRASING}\nLevel: {}", levels.join(" < "), levels[k])
}

/// A choice from each option's P(yes): normalized to sum 1; the first best; confidence (p_max - 1/n) / (1 - 1/n) (jev's
/// choose). At least two options.
pub fn choose(ps: &[f64]) -> (usize, Vec<f64>, f64) {
    let n = ps.len().max(1);
    let sum: f64 = ps.iter().sum();
    let p: Vec<f64> = ps.iter().map(|x| if sum > 0.0 { x / sum } else { 1.0 / n as f64 }).collect();
    let best = (1..p.len()).fold(0, |b, i| if p[i] > p[b] { i } else { b });
    let u = 1.0 / n as f64;
    let conf = ((p.get(best).copied().unwrap_or(u) - u) / (1.0 - u)).clamp(0.0, 1.0);
    (best, p, conf)
}

/// A score from P(level >= k) for k = 1..n-1: made non-increasing (pool adjacent violators), then a distribution over the
/// levels, the expected level, and confidence 1 - E|i - mode| / the same for a uniform distribution (jev's rate). At
/// least two levels, and one probability per level above the lowest.
pub fn rate(ge: &[f64], n: usize) -> (f64, Vec<f64>, f64) {
    let t = n - 1;
    let mut pools: Vec<(f64, usize)> = vec![];
    for &v in ge {
        pools.push((v, 1));
        while pools.len() > 1 {
            let (a, b) = (pools[pools.len() - 2], pools[pools.len() - 1]);
            if a.0 * (b.1 as f64) < b.0 * (a.1 as f64) {
                pools.pop();
                let last = pools.len() - 1;
                pools[last] = (a.0 + b.0, a.1 + b.1);
            } else {
                break;
            }
        }
    }
    let mut g: Vec<f64> = vec![];
    for (sum, count) in pools {
        g.extend(std::iter::repeat_n((sum / count as f64).clamp(0.0, 1.0), count));
    }
    let p: Vec<f64> = (0..n).map(|i| ((if i == 0 { 1.0 } else { g[i - 1] }) - (if i == t { 0.0 } else { g[i] })).max(0.0)).collect();
    let score: f64 = p.iter().enumerate().map(|(i, x)| i as f64 * x).sum();
    let mode = (1..n).fold(0, |m, i| if p[i] > p[m] { i } else { m });
    let middle = t as f64 / 2.0;
    let spread: f64 = p.iter().enumerate().map(|(i, x)| x * (i as f64 - mode as f64).abs()).sum();
    let uniform: f64 = (0..n).map(|i| (i as f64 - middle).abs() / n as f64).sum();
    (score, p, (1.0 - spread / uniform).clamp(0.0, 1.0))
}

/// What a question is, with what its answer is made from.
enum Kind {
    Noul,
    /// The options' keys, in the order asked: the order the request wrote them in.
    Choice(Vec<String>),
    /// The levels as the request gave them, from lowest to highest.
    Score(Vec<Value>),
}

/// One question of a request: its name, its kind, and where its yes/no prompts start among the request's.
struct Planned {
    name: String,
    kind: Kind,
    at: usize,
}

fn bad(message: impl Into<String>) -> Error {
    Error::new(Code::BadRequest, message)
}

fn large(message: impl Into<String>) -> Error {
    Error::new(Code::TooLarge, message)
}

/// A question's instructions, or the default when it has none.
fn instructions<'a>(question: &'a Json, default: &'a str) -> &'a str {
    question.get("instructions").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()).unwrap_or(default)
}

/// The yes/no questions a request becomes (each as the model reads it, after "Question: "), and the plan to put their
/// answers back together. Every limit that needs no model is checked here.
fn plan(request: &Json) -> Result<(Vec<String>, Vec<Planned>), Error> {
    let questions = request.get("questions").and_then(Json::as_object).ok_or_else(|| bad("no \"questions\" object"))?;
    if questions.is_empty() {
        return Err(bad("no questions"));
    }
    if questions.len() > MAX_QUESTIONS {
        return Err(large(format!("{} questions: at most {MAX_QUESTIONS} in one request", questions.len())));
    }
    let mut asked: Vec<String> = vec![];
    let mut planned: Vec<Planned> = vec![];
    for (name, q) in questions {
        if name.len() > MAX_NAME_BYTES {
            return Err(large(format!("a question's name is {} bytes: at most {MAX_NAME_BYTES}", name.len())));
        }
        if q.as_object().is_none() {
            return Err(bad(format!("{name}: a question is an object")));
        }
        let at = asked.len();
        let kind = match q.get("type").map(|t| t.as_str().unwrap_or("")).unwrap_or("noul") {
            "noul" => {
                asked.push(instructions(q, DEFAULT_NOUL).to_string());
                Kind::Noul
            }
            "choice" => {
                let criteria = q.get("criteria").and_then(Json::as_object);
                let criteria = criteria.ok_or_else(|| bad(format!("{name}: a choice needs \"criteria\", an object of options")))?;
                count_options(name, "options", criteria.len())?;
                let options: Vec<String> = criteria
                    .iter()
                    .map(|(key, described)| match described {
                        Json::Null => key.clone(),
                        Json::String(s) if s.is_empty() => key.clone(),
                        other => format!("{key}: {}", text_of(other)),
                    })
                    .collect();
                let asks = instructions(q, "Which option fits the evidence best?");
                asked.extend((0..options.len()).map(|i| choice_instructions(asks, &options, i)));
                Kind::Choice(criteria.iter().map(|(key, _)| key.clone()).collect())
            }
            "score" => {
                let criteria = q.get("criteria").and_then(Json::as_array);
                let criteria = criteria.ok_or_else(|| bad(format!("{name}: a score needs \"criteria\", a list of levels")))?;
                count_options(name, "levels", criteria.len())?;
                let levels: Vec<String> = criteria.iter().map(text_of).collect();
                let asks = instructions(q, "Which level fits the evidence best?");
                asked.extend((1..levels.len()).map(|k| score_instructions(asks, &levels, k)));
                Kind::Score(criteria.iter().map(Json::to_value).collect())
            }
            _ => return Err(bad(format!("{name}: the type is \"noul\", \"choice\" or \"score\""))),
        };
        if let Some(longest) = asked[at..].iter().map(String::len).max().filter(|n| *n > MAX_QUESTION_BYTES) {
            return Err(large(format!("{name}: the question is {longest} bytes as asked: at most {MAX_QUESTION_BYTES}")));
        }
        if asked.len() > MAX_PROMPTS {
            return Err(large(format!("the questions become more than {MAX_PROMPTS} yes/no questions")));
        }
        planned.push(Planned { name: name.clone(), kind, at });
    }
    Ok((asked, planned))
}

fn count_options(name: &str, what: &str, n: usize) -> Result<(), Error> {
    match n {
        0 | 1 => Err(bad(format!("{name}: at least two {what}"))),
        n if n > MAX_OPTIONS => Err(large(format!("{name}: {n} {what}: at most {MAX_OPTIONS}"))),
        _ => Ok(()),
    }
}

/// A request in jev's wire format answered: `{"model": .., "answers": {name: {..}}, "usage": {"input_tokens": n, ..}}`.
pub fn answer<E: Engine + ?Sized>(engine: &mut E, request: &Json) -> Result<Value, Error> {
    if request.as_object().is_none() {
        return Err(bad("a request is a JSON object"));
    }
    let state = render_state(request.get("state").ok_or_else(|| bad("no \"state\""))?);
    if state.len() > MAX_TEXT_BYTES {
        return Err(large(format!("the text is {} bytes as the model reads it: at most {MAX_TEXT_BYTES}", state.len())));
    }
    let (asked, planned) = plan(request)?;
    let input_tokens = engine.count(&state)?;
    let longest = asked.iter().map(String::len).max().unwrap_or(0) + "\n\nQuestion: \nAnswer:".len();
    if input_tokens + longest + TOKEN_MARGIN > CONTEXT_TOKENS {
        return Err(large(format!(
            "the text is {input_tokens} tokens: with its longest question ({longest} bytes) it does not fit the model's \
             {CONTEXT_TOKENS} tokens"
        )));
    }
    let prompts: Vec<String> = asked.iter().map(|a| binary_prompt(&state, a)).collect();
    let ps = engine.yes_probabilities(&prompts)?;
    if ps.len() != prompts.len() || ps.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(Error::new(Code::Engine, "the engine did not give one probability per question"));
    }
    let mut answers = serde_json::Map::new();
    for Planned { name, kind, at } in planned {
        let a = match kind {
            Kind::Noul => json!({"type": "noul", "noul": ps[at]}),
            Kind::Choice(keys) => {
                let (best, p, confidence) = choose(&ps[at..at + keys.len()]);
                let probabilities: serde_json::Map<String, Value> = keys.iter().zip(&p).map(|(k, x)| (k.clone(), json!(x))).collect();
                json!({"type": "choice", "choice": keys[best], "probabilities": probabilities, "confidence": confidence})
            }
            Kind::Score(levels) => {
                let n = levels.len();
                let (score, p, confidence) = rate(&ps[at..at + n - 1], n);
                // jev's shape: the levels and their probabilities by the level's number, "0" for the lowest
                let numbered = |values: Vec<Value>| -> serde_json::Map<String, Value> {
                    values.into_iter().enumerate().map(|(i, value)| (i.to_string(), value)).collect()
                };
                let (legend, probabilities) = (numbered(levels), numbered(p.iter().map(|x| json!(x)).collect()));
                json!({"type": "score", "score": score, "legend": legend, "probabilities": probabilities, "confidence": confidence})
            }
        };
        answers.insert(name, a);
    }
    Ok(json!({"model": "jevos-v4", "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0}}))
}

/// One request line answered with one line (no line end): the answer, or `{"error": {"code": .., "message": ..}}`.
pub fn answer_line<E: Engine + ?Sized>(engine: &mut E, line: &[u8]) -> String {
    let answered = if line.len() > MAX_REQUEST_BYTES {
        Err(large(format!("a request is at most {MAX_REQUEST_BYTES} bytes")))
    } else {
        match Json::parse(line) {
            Some(request) => answer(engine, &request),
            None => Err(bad("the request is not JSON")),
        }
    };
    answered.unwrap_or_else(|e| e.to_json()).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    /// A value made in a test as the request it would be on the wire. `json!` sorts keys: a test about order writes
    /// its request as text and uses [`written`].
    fn q(value: Value) -> Json {
        written(&value.to_string())
    }

    fn written(text: &str) -> Json {
        Json::parse(text.as_bytes()).expect("JSON")
    }

    #[test]
    fn choices_and_scores_are_made_from_yes_no_answers_as_jev_makes_them() {
        let (best, p, conf) = choose(&[0.9, 0.3, 0.3]);
        assert_eq!(best, 0);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((conf - ((0.6 - 1.0 / 3.0) / (2.0 / 3.0))).abs() < 1e-9);
        // P(>= k) out of order is pooled: 0.4 then 0.6 become 0.5 and 0.5
        let (_, p, _) = rate(&[0.4, 0.6], 3);
        assert!((p[0] - 0.5).abs() < 1e-12 && p[1].abs() < 1e-12 && (p[2] - 0.5).abs() < 1e-12, "{p:?}");
        let (score, _, _) = rate(&[1.0, 1.0, 0.0], 4);
        assert!((score - 2.0).abs() < 1e-12);
        assert_eq!(render_state(&q(json!("  plain text "))), "<evidence>\nplain text\n</evidence>");
        assert_eq!(render_state(&q(json!({"a": 1}))), "<evidence>\n{\n \"a\": 1\n}\n</evidence>");
    }

    #[test]
    fn the_edges_of_the_maths_stay_probabilities() {
        // every option refused: an even choice, the first one, no confidence
        let (best, p, conf) = choose(&[0.0, 0.0]);
        assert_eq!((best, p, conf), (0, vec![0.5, 0.5], 0.0));
        // a tie goes to the first
        assert_eq!(choose(&[0.4, 0.4, 0.1]).0, 0);
        // a certain choice
        let (best, p, conf) = choose(&[0.0, 1.0, 0.0, 0.0]);
        assert_eq!(best, 1);
        assert!(close(p[1], 1.0) && close(conf, 1.0));
        // two levels: one probability is the whole answer
        let (score, p, conf) = rate(&[0.25], 2);
        assert!(close(score, 0.25) && close(p[0], 0.75) && close(p[1], 0.25), "{score} {p:?}");
        assert!((0.0..=1.0).contains(&conf));
        // certain of the lowest and of the highest level
        let (score, _, conf) = rate(&[0.0, 0.0, 0.0], 4);
        assert!(close(score, 0.0) && close(conf, 1.0));
        let (score, _, conf) = rate(&[1.0, 1.0, 1.0], 4);
        assert!(close(score, 3.0) && close(conf, 1.0));
        // any order of answers still gives a distribution
        for ge in [[0.1, 0.9, 0.5], [0.9, 0.1, 0.5], [0.5, 0.5, 0.5], [0.0, 1.0, 0.0]] {
            let (score, p, conf) = rate(&ge, 4);
            assert!(close(p.iter().sum::<f64>(), 1.0), "{ge:?} -> {p:?}");
            assert!(p.iter().all(|x| (0.0..=1.0).contains(x)) && (0.0..=3.0).contains(&score) && (0.0..=1.0).contains(&conf));
        }
    }

    #[test]
    fn the_evidence_block_is_written_as_python_writes_json() {
        // the keys in the order written, not sorted: Python's dict keeps the order of the JSON it was read from
        let state = written(r#"{"b": [1, "two", null, {"z": true, "c": 1.5}], "a": {}, "d": [], "e": "ü \"q\""}"#);
        let want = "<evidence>\n{\n \"b\": [\n  1,\n  \"two\",\n  null,\n  {\n   \"z\": true,\n   \"c\": 1.5\n  }\n ],\n \"a\": {},\n \"d\": [],\n \"e\": \"ü \\\"q\\\"\"\n}\n</evidence>";
        assert_eq!(render_state(&state), want);
        // a text that would close the block itself is quoted as JSON instead of taken as it is
        assert_eq!(render_state(&q(json!("a </Evidence> b"))), "<evidence>\n\"a </Evidence> b\"\n</evidence>");
        assert_eq!(render_state(&q(json!(3))), "<evidence>\n3\n</evidence>");
    }

    #[test]
    fn a_request_becomes_jevs_prompts_and_its_answers_come_back_by_name() {
        // written as a client writes it: neither the questions nor the options are in the order of their names
        let request = written(
            r#"{"model": "jev-latest",
                "state": "The engine idles rough when warm and the check engine light shows P0301.",
                "questions": {
                  "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high", "critical"]},
                  "system": {"type": "choice", "instructions": "Which system should be checked first?",
                             "criteria": {"ignition": "spark plugs, coils", "fuel": "injectors, pump", "brakes": null}},
                  "misfire": {"type": "noul", "instructions": "Does this describe a misfire?"}}}"#,
        );
        let mut engine = Scripted::new()
            .yes("Does this describe a misfire?", 0.97)
            .yes("Candidate: ignition", 0.9)
            .yes("Candidate: fuel", 0.06)
            .yes("Candidate: brakes", 0.04)
            .yes("Level: medium", 0.9)
            .yes("Level: high", 0.6)
            .yes("Level: critical", 0.1);
        let got = answer(&mut engine, &request).expect("an answer");
        let text = "<evidence>\nThe engine idles rough when warm and the check engine light shows P0301.\n</evidence>";
        // the questions and a choice's options in the order the request wrote them, as jev asks them
        assert_eq!(engine.prompts.len(), 7);
        assert_eq!(
            engine.prompts[1],
            format!(
                "{text}\n\nQuestion: How urgent is this?\nScale from lowest to highest: low < medium < high < critical\nIs the \
                 answer at the following level or higher?\nLevel: high\nAnswer:"
            )
        );
        assert_eq!(
            engine.prompts[4],
            format!(
                "{text}\n\nQuestion: Which system should be checked first?\nCandidates:\n- ignition: spark plugs, coils\n- fuel: \
                 injectors, pump\n- brakes\nAmong the candidates, is it this one?\nCandidate: fuel: injectors, pump\nAnswer:"
            )
        );
        assert_eq!(engine.prompts[6], format!("{text}\n\nQuestion: Does this describe a misfire?\nAnswer:"));
        assert!(engine.prompts.iter().all(|p| p.starts_with(text) && !p.starts_with("<s>")));
        assert_eq!(got["model"], "jevos-v4");
        assert_eq!(got["usage"], json!({"input_tokens": engine.count(text).unwrap(), "output_tokens": 0}));
        assert_eq!(got["answers"]["misfire"], json!({"type": "noul", "noul": 0.97}));
        let system = &got["answers"]["system"];
        assert_eq!(system["choice"], "ignition");
        assert!(close(system["probabilities"]["ignition"].as_f64().unwrap(), 0.9));
        assert!(close(system["probabilities"]["brakes"].as_f64().unwrap(), 0.04));
        assert!(close(system["confidence"].as_f64().unwrap(), (0.9 - 1.0 / 3.0) / (2.0 / 3.0)));
        // a score in jev's shape: the levels as sent and their probabilities, both by the level's number
        let urgency = &got["answers"]["urgency"];
        assert_eq!(urgency["legend"], json!({"0": "low", "1": "medium", "2": "high", "3": "critical"}));
        let p: Vec<f64> = (0..4).map(|i| urgency["probabilities"][i.to_string()].as_f64().unwrap()).collect();
        assert!(close(p[0], 0.1) && close(p[1], 0.3) && close(p[2], 0.5) && close(p[3], 0.1), "{p:?}");
        assert!(close(urgency["score"].as_f64().unwrap(), 1.6));
        let mut keys: Vec<&String> = urgency.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["confidence", "legend", "probabilities", "score", "type"]);
    }

    #[test]
    fn the_order_a_request_was_written_in_decides_the_prompts_and_a_tie() {
        // the same choice written in two orders is two different lists of candidates
        let asked = |criteria: &str| {
            let mut engine = Scripted::new();
            let line = format!(r#"{{"state": "x", "questions": {{"q": {{"type": "choice", "criteria": {criteria}}}}}}}"#);
            let got: Value = serde_json::from_str(&answer_line(&mut engine, line.as_bytes())).expect("JSON");
            (engine.prompts, got["answers"]["q"]["choice"].clone())
        };
        let (prompts, choice) = asked(r#"{"zebra": "striped", "apple": null, "Mango": ""}"#);
        assert!(prompts[0].contains("\nCandidates:\n- zebra: striped\n- apple\n- Mango\n"), "{}", prompts[0]);
        assert!(prompts[0].ends_with("\nCandidate: zebra: striped\nAnswer:") && prompts[2].ends_with("\nCandidate: Mango\nAnswer:"));
        // every option at 0.5: the first as written is the choice
        assert_eq!(choice, "zebra");
        let (prompts, choice) = asked(r#"{"Mango": "", "apple": null, "zebra": "striped"}"#);
        assert!(prompts[0].contains("\nCandidates:\n- Mango\n- apple\n- zebra: striped\n"), "{}", prompts[0]);
        assert_eq!(choice, "Mango");
        // a text that is a JSON object is shown with its keys as written, at every depth
        let mut engine = Scripted::new();
        answer_line(&mut engine, br#"{"state": {"when": "now", "alert": {"rule": 7, "host": "a"}}, "questions": {"q": {}}}"#);
        assert!(
            engine.prompts[0].starts_with(
                "<evidence>\n{\n \"when\": \"now\",\n \"alert\": {\n  \"rule\": 7,\n  \"host\": \"a\"\n }\n}\n</evidence>\n\n"
            ),
            "{}",
            engine.prompts[0]
        );
    }

    #[test]
    fn a_question_without_a_type_or_instructions_gets_jevs_defaults() {
        let mut engine = Scripted::new().yes("Does the evidence support a yes?", 0.2);
        let got = answer(&mut engine, &q(json!({"state": {"k": "v"}, "questions": {"q": {}}}))).expect("an answer");
        assert_eq!(got["answers"]["q"], json!({"type": "noul", "noul": 0.2}));
        assert_eq!(engine.prompts, ["<evidence>\n{\n \"k\": \"v\"\n}\n</evidence>\n\nQuestion: Does the evidence support a yes?\nAnswer:"]);
        let request = q(json!({"state": "x", "questions": {
            "c": {"type": "choice", "instructions": "  ", "criteria": {"a": "", "b": 2}},
            "s": {"type": "score", "criteria": [1, " two "]}}}));
        let got = answer(&mut engine, &request).expect("an answer");
        assert!(engine.prompts[1].contains("Question: Which option fits the evidence best?\nCandidates:\n- a\n- b: 2\n"));
        assert!(engine.prompts[3].contains("Question: Which level fits the evidence best?\nScale from lowest to highest: 1 < two\n"));
        // the legend holds the levels as they were sent
        assert_eq!(got["answers"]["s"]["legend"], json!({"0": 1, "1": " two "}));
    }

    #[test]
    fn an_option_or_level_that_is_not_a_text_is_asked_as_json_with_sorted_keys() {
        let mut engine = Scripted::new();
        let line = r#"{"state": "x", "questions": {
            "c": {"type": "choice", "criteria": {"first": {"b": [1, {"z": null, "y": "\u00fc"}], "a": true}, "second": "  padded  ", "third": " "}},
            "s": {"type": "score", "criteria": [{"n": 1, "m": 0.5}, false]}}}"#;
        let got: Value = serde_json::from_str(&answer_line(&mut engine, line.as_bytes())).expect("JSON");
        assert!(got["error"].is_null(), "{got}");
        let candidates = "\nCandidates:\n- first: {\"a\":true,\"b\":[1,{\"y\":\"\u{fc}\",\"z\":null}]}\n- second: padded\n- third: \n";
        assert!(engine.prompts[0].contains(candidates), "{}", engine.prompts[0]);
        assert!(engine.prompts[3].contains("\nScale from lowest to highest: {\"m\":0.5,\"n\":1} < false\n"), "{}", engine.prompts[3]);
    }

    fn refused(request: Value) -> Error {
        let mut engine = Scripted::new();
        let e = answer(&mut engine, &q(request)).expect_err("refused");
        assert!(engine.prompts.is_empty(), "a refused request reached the model");
        e
    }

    #[test]
    fn a_request_of_the_wrong_shape_is_refused_before_the_model_sees_it() {
        for request in [
            json!([]),
            json!("text"),
            json!({"questions": {"q": {}}}),
            json!({"state": "x"}),
            json!({"state": "x", "questions": []}),
            json!({"state": "x", "questions": {}}),
            json!({"state": "x", "questions": {"q": "yes?"}}),
            json!({"state": "x", "questions": {"q": {"type": "essay"}}}),
            json!({"state": "x", "questions": {"q": {"type": 3}}}),
            json!({"state": "x", "questions": {"q": {"type": "choice"}}}),
            json!({"state": "x", "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}}}),
            json!({"state": "x", "questions": {"q": {"type": "choice", "criteria": {"only": "one"}}}}),
            json!({"state": "x", "questions": {"q": {"type": "score", "criteria": {"a": 1, "b": 2}}}}),
            json!({"state": "x", "questions": {"q": {"type": "score", "criteria": ["one"]}}}),
            json!({"state": "x", "questions": {"q": {"type": "score", "criteria": []}}}),
        ] {
            assert_eq!(refused(request.clone()).code, Code::BadRequest, "{request}");
        }
    }

    #[test]
    fn every_limit_is_an_error_that_names_it() {
        let many = |n: usize| -> Value { (0..n).map(|i| (format!("q{i}"), json!({}))).collect::<serde_json::Map<_, _>>().into() };
        assert!(answer(&mut Scripted::new(), &q(json!({"state": "x", "questions": many(MAX_QUESTIONS)}))).is_ok());
        let e = refused(json!({"state": "x", "questions": many(MAX_QUESTIONS + 1)}));
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "65 questions: at most 64 in one request"));

        let options = |n: usize| -> Value { (0..n).map(|i| (format!("o{i:02}"), Value::Null)).collect::<serde_json::Map<_, _>>().into() };
        let sixteen = q(json!({"state": "x", "questions": {"q": {"type": "choice", "criteria": options(16)}}}));
        assert!(answer(&mut Scripted::new(), &sixteen).is_ok());
        let e = refused(json!({"state": "x", "questions": {"q": {"type": "choice", "criteria": options(17)}}}));
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "q: 17 options: at most 16"));
        let levels: Vec<String> = (0..17).map(|i| format!("l{i}")).collect();
        let e = refused(json!({"state": "x", "questions": {"q": {"type": "score", "criteria": levels}}}));
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "q: 17 levels: at most 16"));

        // nine choices of sixteen are 144 yes/no questions
        let nine: Value =
            (0..9).map(|i| (format!("q{i}"), json!({"type": "choice", "criteria": options(16)}))).collect::<serde_json::Map<_, _>>().into();
        let e = refused(json!({"state": "x", "questions": nine}));
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "the questions become more than 128 yes/no questions"));

        let e = refused(json!({"state": "x", "questions": {"q": {"instructions": "a".repeat(MAX_QUESTION_BYTES + 1)}}}));
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "q: the question is 4097 bytes as asked: at most 4096"));
        let e = refused(json!({"state": "x", "questions": {"n".repeat(MAX_NAME_BYTES + 1): {}}}));
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "a question's name is 129 bytes: at most 128"));
    }

    #[test]
    fn a_text_that_does_not_fit_the_context_is_refused_with_its_size() {
        // the stand-in counts words: 8,150 words and a short question fit, 8,170 do not
        let text = |words: usize| vec!["word"; words].join(" ");
        let question = json!({"q": {"instructions": "Fits?"}});
        let mut engine = Scripted::new();
        assert!(answer(&mut engine, &q(json!({"state": text(8_150), "questions": question}))).is_ok());
        let mut engine = Scripted::new();
        let e = answer(&mut engine, &q(json!({"state": text(8_170), "questions": question}))).expect_err("too long");
        assert_eq!(e.code, Code::TooLarge);
        assert!(e.message.starts_with("the text is 8173 tokens: with its longest question (25 bytes) it does not fit"), "{}", e.message);
        assert!(engine.prompts.is_empty());
    }

    #[test]
    fn a_text_too_long_in_bytes_is_refused_before_anything_counts_its_tokens() {
        /// An engine that must not be asked anything.
        struct Untouched;
        impl Engine for Untouched {
            fn count(&mut self, _: &str) -> Result<usize, Error> {
                panic!("the text was counted")
            }
            fn yes_probabilities(&mut self, _: &[String]) -> Result<Vec<f64>, Error> {
                panic!("the model was asked")
            }
        }
        let question = json!({"q": {}});
        let e = answer(&mut Untouched, &q(json!({"state": "a".repeat(MAX_TEXT_BYTES), "questions": question}))).expect_err("too long");
        assert_eq!((e.code, e.message.as_str()), (Code::TooLarge, "the text is 65559 bytes as the model reads it: at most 65536"));
        // a small request whose state grows when it is written out as JSON: 120 levels deep, each indented
        let mut nested = json!([1, 2, 3, 4, 5, 6, 7, 8]);
        for _ in 0..119 {
            nested = json!([nested.clone(), nested]);
            if nested.to_string().len() > 4_000 {
                nested = json!([nested[0].clone()]);
            }
        }
        let wide: Vec<Value> = vec![nested; 40];
        let request = json!({"state": wide, "questions": question});
        assert!(request.to_string().len() < MAX_REQUEST_BYTES && render_state(&q(request["state"].clone())).len() > MAX_TEXT_BYTES);
        assert_eq!(answer(&mut Untouched, &q(request)).expect_err("too long").code, Code::TooLarge);
        // just under the limit in bytes, it is the tokens that decide
        let fits = "a".repeat(MAX_TEXT_BYTES - 23);
        assert!(answer(&mut Scripted::new(), &q(json!({"state": fits, "questions": question}))).is_ok());
    }

    #[test]
    fn what_an_engine_returns_is_checked_and_its_errors_are_passed_on() {
        let request = q(json!({"state": "x", "questions": {"a": {}, "b": {}}}));
        for wrong in [vec![], vec![0.5], vec![0.5, f64::NAN], vec![0.5, 1.5], vec![-0.1, 0.5], vec![0.5, 0.5, 0.5]] {
            let e = answer(&mut Scripted::new().returning(wrong.clone()), &request).expect_err("refused");
            assert_eq!(e.code, Code::Engine, "{wrong:?}");
        }
        let e = answer(&mut Scripted::new().failing(Error::new(Code::Timeout, "slow")), &request).expect_err("passed on");
        assert_eq!(e, Error::new(Code::Timeout, "slow"));
    }

    #[test]
    fn a_line_is_answered_with_one_line_whatever_it_holds() {
        let mut engine = Scripted::new().yes("Is the sky blue?", 0.99);
        let line = br#"{"state": "The sky is clear and blue today.", "questions": {"blue": {"type": "noul", "instructions": "Is the sky blue?"}}}"#;
        let got = answer_line(&mut engine, line);
        assert_eq!(
            got,
            r#"{"answers":{"blue":{"noul":0.99,"type":"noul"}},"model":"jevos-v4","usage":{"input_tokens":10,"output_tokens":0}}"#
        );
        for (line, code) in [
            (&b"not json"[..], "bad_request"),
            (b"", "bad_request"),
            (b"\xff\xfe{}", "bad_request"),
            (b"{\"state\": \"x\"", "bad_request"),
            (b"[1, 2]", "bad_request"),
        ] {
            let got: Value = serde_json::from_str(&answer_line(&mut engine, line)).expect("JSON");
            assert_eq!(got["error"]["code"], code, "{got}");
            assert!(got["error"]["message"].is_string() && got.as_object().unwrap().len() == 1);
        }
        // nesting deeper than the JSON reader allows is a bad request, not a crash
        let deep = format!("{{\"state\": {}1{}, \"questions\": {{\"q\": {{}}}}}}", "[".repeat(5_000), "]".repeat(5_000));
        assert!(answer_line(&mut engine, deep.as_bytes()).contains("\"bad_request\""));
        let long = format!("{{\"state\": \"{}\", \"questions\": {{\"q\": {{}}}}}}", "a".repeat(MAX_REQUEST_BYTES));
        let got = answer_line(&mut engine, long.as_bytes());
        assert_eq!(got, r#"{"error":{"code":"too_large","message":"a request is at most 262144 bytes"}}"#);
        assert!(!got.contains('\n'));
    }
}
