//! A JSON value that keeps the keys of its objects in the order they were written. serde_json's own `Value` sorts
//! them, and jev reads a request in the order it was written: a choice's options are asked in that order, and a text
//! that is a JSON object is shown to the model in it. Both are part of the prompt, so another order gives other
//! answers.
//!
//! Reading goes through serde_json's parser (its depth limit included): this file is the value that parser fills, and
//! the ways Norn writes one out again. Nothing new is compiled for it: `serde_core` is the crate serde_json is built on.
use std::collections::HashMap;
use std::fmt;

use serde_core::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Number, Value};

/// A JSON value as it was written.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Json>),
    /// The pairs in the order written. A key written twice keeps its first place and its last value, as jev's reader
    /// (and Python's) has it.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// The value a text is; none when the text is not JSON (or is nested deeper than serde_json reads).
    pub fn parse(text: &[u8]) -> Option<Json> {
        serde_json::from_slice(text).ok()
    }

    /// An object's value for `key`.
    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_object()?.iter().find(|(k, _)| k == key).map(|(_, value)| value)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    /// An object's pairs, in the order written.
    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(pairs) => Some(pairs),
            _ => None,
        }
    }

    /// The value on one line without spaces, its keys sorted (byte order): Python's
    /// `json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
    pub fn canonical(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, true);
        out
    }

    /// The same value as serde_json's own (which sorts the keys), for an answer.
    pub fn to_value(&self) -> Value {
        match self {
            Json::Null => Value::Null,
            Json::Bool(b) => Value::Bool(*b),
            Json::Number(n) => Value::Number(n.clone()),
            Json::String(text) => Value::String(text.clone()),
            Json::Array(items) => Value::Array(items.iter().map(Json::to_value).collect()),
            Json::Object(pairs) => Value::Object(pairs.iter().map(|(key, value)| (key.clone(), value.to_value())).collect()),
        }
    }

    /// Writes the value on one line without spaces; the keys as written, or sorted.
    fn write(&self, out: &mut String, sorted: bool) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Number(n) => out.push_str(&n.to_string()),
            Json::String(text) => out.push_str(&quoted(text)),
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out, sorted);
                }
                out.push(']');
            }
            Json::Object(pairs) => {
                let mut pairs: Vec<&(String, Json)> = pairs.iter().collect();
                if sorted {
                    pairs.sort_by(|a, b| a.0.cmp(&b.0));
                }
                out.push('{');
                for (i, (key, value)) in pairs.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&quoted(key));
                    out.push(':');
                    value.write(out, sorted);
                }
                out.push('}');
            }
        }
    }
}

/// A text as a JSON string.
pub(crate) fn quoted(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

/// The value on one line without spaces, its keys in the order written: what goes over the socket.
impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = String::new();
        self.write(&mut out, false);
        f.write_str(&out)
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(Reader)
    }
}

/// Fills a [`Json`] from what the parser reads.
struct Reader;

impl<'de> Visitor<'de> for Reader {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_bool<E>(self, b: bool) -> Result<Json, E> {
        Ok(Json::Bool(b))
    }

    fn visit_u64<E>(self, n: u64) -> Result<Json, E> {
        Ok(Json::Number(n.into()))
    }

    fn visit_i64<E>(self, n: i64) -> Result<Json, E> {
        Ok(Json::Number(n.into()))
    }

    fn visit_f64<E: serde_core::de::Error>(self, n: f64) -> Result<Json, E> {
        Number::from_f64(n).map(Json::Number).ok_or_else(|| E::custom("a number that is not finite"))
    }

    fn visit_str<E>(self, text: &str) -> Result<Json, E> {
        Ok(Json::String(text.to_string()))
    }

    fn visit_string<E>(self, text: String) -> Result<Json, E> {
        Ok(Json::String(text))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut items = vec![];
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Json::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut pairs: Vec<(String, Json)> = vec![];
        // where each key is, so a request of very many keys is still read in one pass
        let mut places: HashMap<String, usize> = HashMap::new();
        while let Some((key, value)) = map.next_entry::<String, Json>()? {
            match places.get(&key) {
                Some(place) => pairs[*place].1 = value,
                None => {
                    places.insert(key.clone(), pairs.len());
                    pairs.push((key, value));
                }
            }
        }
        Ok(Json::Object(pairs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_stay_in_the_order_they_were_written() {
        let text = br#"{"zeta": 1, "alpha": {"m": [true, null, "x"], "b": -2.5}, "": "empty key"}"#;
        let value = Json::parse(text).expect("JSON");
        let keys: Vec<&str> = value.as_object().unwrap().iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(keys, ["zeta", "alpha", ""]);
        // written out again: as it was, or sorted
        assert_eq!(value.to_string(), r#"{"zeta":1,"alpha":{"m":[true,null,"x"],"b":-2.5},"":"empty key"}"#);
        assert_eq!(value.canonical(), r#"{"":"empty key","alpha":{"b":-2.5,"m":[true,null,"x"]},"zeta":1}"#);
        assert_eq!(value.get("zeta"), Some(&Json::Number(1.into())));
        assert_eq!(value.get("alpha").and_then(|a| a.get("m")).and_then(Json::as_array).map(<[Json]>::len), Some(3));
        assert_eq!((value.get("missing"), value.get("zeta").and_then(|z| z.get("deeper"))), (None, None));
        // serde_json's own value holds the same, sorted
        assert_eq!(value.to_value(), serde_json::from_slice::<Value>(text).unwrap());
    }

    #[test]
    fn a_key_written_twice_keeps_its_first_place_and_its_last_value() {
        let value = Json::parse(br#"{"b": 1, "a": 2, "b": 3}"#).expect("JSON");
        assert_eq!(value.to_string(), r#"{"b":3,"a":2}"#);
    }

    #[test]
    fn text_is_written_as_json_writes_it() {
        let value = Json::parse("[\"a \\\"q\\\" \\\\ \\n \\u0001 \u{fc} \\ud83d\\ude00\", 1e3, 12345678901234567890, 0.1]".as_bytes())
            .expect("JSON");
        assert_eq!(value.to_string(), "[\"a \\\"q\\\" \\\\ \\n \\u0001 \u{fc} \u{1f600}\",1000.0,12345678901234567890,0.1]");
        assert_eq!(value.as_array().unwrap()[0].as_str(), Some("a \"q\" \\ \n \u{1} \u{fc} \u{1f600}"));
        assert!(!value.to_string().contains('\n'), "one line");
    }

    #[test]
    fn what_is_not_json_is_no_value_and_no_crash() {
        for wrong in
            [&b""[..], b"{", b"{\"a\": }", b"[1,]", b"nul", b"{\"a\": 1} trailing", b"\xff\xfe", b"\"\\ud800\"", b"1e999", b"{1: 2}"]
        {
            assert_eq!(Json::parse(wrong), None, "{:?}", String::from_utf8_lossy(wrong));
        }
        // nested deeper than the parser reads: refused, not a stack overflow
        let deep = format!("{}1{}", "[".repeat(5_000), "]".repeat(5_000));
        assert_eq!(Json::parse(deep.as_bytes()), None);
        let deep = format!("{}1{}", "{\"a\":".repeat(5_000), "}".repeat(5_000));
        assert_eq!(Json::parse(deep.as_bytes()), None);
        // very many keys, most of them written twice, are read in one pass
        let many: String = (0..40_000).map(|i| format!("\"k{}\":{i},", i % 20_000)).collect();
        let value = Json::parse(format!("{{{many}\"last\":0}}").as_bytes()).expect("JSON");
        let pairs = value.as_object().unwrap();
        assert_eq!(pairs.len(), 20_001);
        assert_eq!((pairs[0].0.as_str(), &pairs[0].1), ("k0", &Json::Number(20_000.into())));
    }
}
