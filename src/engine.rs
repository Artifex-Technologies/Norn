//! What Norn asks of a model, and what can go wrong: the [`Engine`] trait, the error an answer line carries, and
//! [`Scripted`], the stand-in engine the tests use (no model, no process).
use serde_json::{json, Value};

/// The kind of an error, as `error.code` in an answer line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    /// The request is not JSON, or not a request.
    BadRequest,
    /// The request passes one of the limits.
    TooLarge,
    /// The model file is not there.
    NoModel,
    /// The model server is missing, did not start, ended, or answered something Norn cannot read.
    Engine,
    /// The model server did not answer in time.
    Timeout,
}

impl Code {
    /// The code as it is written in an answer line.
    pub fn as_str(self) -> &'static str {
        match self {
            Code::BadRequest => "bad_request",
            Code::TooLarge => "too_large",
            Code::NoModel => "no_model",
            Code::Engine => "engine",
            Code::Timeout => "timeout",
        }
    }
}

/// Why a request was not answered.
#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub code: Code,
    pub message: String,
}

impl Error {
    pub fn new(code: Code, message: impl Into<String>) -> Error {
        Error { code, message: message.into() }
    }

    /// The error as an answer line's object: `{"error": {"code": .., "message": ..}}`.
    pub fn to_json(&self) -> Value {
        json!({"error": {"code": self.code.as_str(), "message": self.message}})
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.code.as_str())
    }
}

/// A model that answers yes/no prompts. Prompts and texts come without the model's start token: the engine puts it first.
pub trait Engine {
    /// The number of tokens a text is, with the start token.
    fn count(&mut self, text: &str) -> Result<usize, Error>;

    /// P(yes) for each prompt, in their order: the probability of the answer "1" against "0". The prompts of one call
    /// share their start, which the engine reads once.
    fn yes_probabilities(&mut self, prompts: &[String]) -> Result<Vec<f64>, Error>;

    /// Lets go of whatever the engine holds between requests (a model server, memory): called when nothing was asked for
    /// a while. The next request brings it back.
    fn rest(&mut self) {}
}

/// The stand-in engine: answers each prompt from a table (the first entry whose text the prompt's question contains,
/// 0.5 when none does), counts words as tokens, and keeps what it was asked.
#[derive(Debug, Default)]
pub struct Scripted {
    table: Vec<(String, f64)>,
    fixed: Option<Vec<f64>>,
    failure: Option<Error>,
    /// Every prompt it was given, in order.
    pub prompts: Vec<String>,
    /// How many times it was told to rest.
    pub rests: usize,
}

impl Scripted {
    pub fn new() -> Scripted {
        Scripted::default()
    }

    /// A prompt whose question contains `text` is answered with `p`.
    pub fn yes(mut self, text: &str, p: f64) -> Scripted {
        self.table.push((text.to_string(), p));
        self
    }

    /// Every call returns exactly these probabilities, whatever was asked (to test what a caller makes of a wrong engine).
    pub fn returning(mut self, ps: Vec<f64>) -> Scripted {
        self.fixed = Some(ps);
        self
    }

    /// Every call fails with this error.
    pub fn failing(mut self, error: Error) -> Scripted {
        self.failure = Some(error);
        self
    }
}

impl Engine for Scripted {
    fn count(&mut self, text: &str) -> Result<usize, Error> {
        match &self.failure {
            Some(e) => Err(e.clone()),
            None => Ok(text.split_whitespace().count() + 1),
        }
    }

    fn yes_probabilities(&mut self, prompts: &[String]) -> Result<Vec<f64>, Error> {
        if let Some(e) = &self.failure {
            return Err(e.clone());
        }
        self.prompts.extend(prompts.iter().cloned());
        if let Some(ps) = &self.fixed {
            return Ok(ps.clone());
        }
        let answer = |prompt: &String| {
            let question = prompt.rfind("\n\nQuestion: ").map(|at| &prompt[at..]).unwrap_or(prompt);
            self.table.iter().find(|(text, _)| question.contains(text.as_str())).map(|(_, p)| *p).unwrap_or(0.5)
        };
        Ok(prompts.iter().map(answer).collect())
    }

    fn rest(&mut self) {
        self.rests += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_is_one_object_with_a_code_and_a_message() {
        let e = Error::new(Code::NoModel, "the model is not there");
        assert_eq!(e.to_json().to_string(), r#"{"error":{"code":"no_model","message":"the model is not there"}}"#);
        assert_eq!(e.to_string(), "the model is not there (no_model)");
        let codes = [Code::BadRequest, Code::TooLarge, Code::NoModel, Code::Engine, Code::Timeout].map(Code::as_str);
        assert_eq!(codes, ["bad_request", "too_large", "no_model", "engine", "timeout"]);
    }

    #[test]
    fn the_stand_in_answers_from_its_table_by_the_question_not_the_text() {
        let mut engine = Scripted::new().yes("raining", 0.03).yes("blue", 0.99);
        let prompts = [
            "It is raining on a blue car.\n\nQuestion: Is the sky blue?\nAnswer:".to_string(),
            "It is raining on a blue car.\n\nQuestion: Is it raining?\nAnswer:".to_string(),
            "It is raining on a blue car.\n\nQuestion: Is it cold?\nAnswer:".to_string(),
        ];
        assert_eq!(engine.yes_probabilities(&prompts).unwrap(), [0.99, 0.03, 0.5]);
        assert_eq!(engine.prompts, prompts);
        assert_eq!(engine.count("three words here").unwrap(), 4);
        engine.rest();
        assert_eq!(engine.rests, 1);
    }
}
