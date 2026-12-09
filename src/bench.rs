//! What `norn bench` measures with: the latency case (one text, three questions), the largest difference between two
//! answers' probabilities, and the middle of a list of numbers.
use serde_json::Value;

use crate::Json;

/// The request of the latency case: a text of 177 tokens with a yes/no question, a choice of three and a score of four,
/// which become seven yes/no prompts (one, three, and one per level above the lowest).
pub fn latency_case() -> Json {
    let text = "Customer message, received Tuesday morning. I ordered a wireless keyboard and a matching mouse three weeks ago, \
        order number 4471. The keyboard arrived on time and works well, but the mouse never came. The tracking page has said \
        'label created' for nineteen days now. I wrote to your support address twice, on the 3rd and again on the 9th, and \
        nobody has answered either message. I was charged for both items on the day I ordered. I am not asking for anything \
        unreasonable: either send the mouse this week or refund what I paid for it. If I do not hear back by Friday I will \
        dispute the charge with my bank and leave a review describing how this was handled. I have bought from you for \
        years and this is the first time anything like this has happened, which is why I am so disappointed.";
    let text_of = |text: &str| Json::String(text.to_string());
    let object = |pairs: &[(&str, Json)]| Json::Object(pairs.iter().map(|(key, value)| (key.to_string(), value.clone())).collect());
    let question = |kind: &str, instructions: &str, criteria: Option<Json>| {
        let mut pairs = vec![("type", text_of(kind)), ("instructions", text_of(instructions))];
        pairs.extend(criteria.map(|criteria| ("criteria", criteria)));
        object(&pairs)
    };
    let refund = "Our policy refunds items not delivered within 14 days. Should this customer get a refund for the mouse?";
    let teams = object(&[
        ("billing", text_of("payments, refunds, charges")),
        ("shipping", text_of("deliveries, missing parcels, tracking")),
        ("tech", text_of("a product that does not work")),
    ]);
    let levels = Json::Array(["calm", "annoyed", "angry", "furious"].map(text_of).to_vec());
    let questions = object(&[
        ("refund", question("noul", refund, None)),
        ("team", question("choice", "Which team should handle this message?", Some(teams))),
        ("anger", question("score", "How angry is the customer?", Some(levels))),
    ]);
    object(&[("state", text_of(text)), ("questions", questions)])
}

/// The largest difference between the probabilities of two answers to the same request (a yes/no's P(yes), each
/// option of a choice, each level of a score); none when the two do not answer the same questions in the same shape.
/// An answer may be bare or inside `{"response": ..}`, as the earlier benchmark program wrote its lines.
pub fn largest_difference(got: &Value, recorded: &Value) -> Option<f64> {
    let answers = |v: &'_ Value| v.get("response").unwrap_or(v).get("answers").and_then(Value::as_object).cloned();
    let (got, recorded) = (answers(got)?, answers(recorded)?);
    if got.len() != recorded.len() {
        return None;
    }
    let mut largest = 0.0f64;
    for (name, a) in &got {
        let b = recorded.get(name)?;
        let kind = a.get("type")?.as_str()?;
        if b.get("type")?.as_str()? != kind {
            return None;
        }
        let pairs: Vec<(f64, f64)> = match kind {
            "noul" => vec![(a.get("noul")?.as_f64()?, b.get("noul")?.as_f64()?)],
            "choice" => {
                let (pa, pb) = (a.get("probabilities")?.as_object()?, b.get("probabilities")?.as_object()?);
                if pa.len() != pb.len() {
                    return None;
                }
                pa.iter().map(|(key, x)| Some((x.as_f64()?, pb.get(key)?.as_f64()?))).collect::<Option<_>>()?
            }
            "score" => {
                let (pa, pb) = (levels(a.get("probabilities")?)?, levels(b.get("probabilities")?)?);
                if pa.len() != pb.len() {
                    return None;
                }
                pa.into_iter().zip(pb).collect()
            }
            _ => return None,
        };
        largest = pairs.iter().fold(largest, |m, (x, y)| m.max((x - y).abs()));
    }
    Some(largest)
}

/// A score's probabilities from the lowest level up: jev's shape, an object with each level's number as its key ("0",
/// "1", ..), or a list, as the earlier benchmark program wrote them.
fn levels(probabilities: &Value) -> Option<Vec<f64>> {
    match probabilities {
        Value::Array(list) => list.iter().map(Value::as_f64).collect(),
        Value::Object(numbered) => (0..numbered.len()).map(|level| numbered.get(&level.to_string())?.as_f64()).collect(),
        _ => None,
    }
}

/// The value at a share of the way through the numbers in order (0.5 is the median: the upper middle of an even
/// count); 0 for none.
pub fn at_share(values: &[f64], share: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let place = ((sorted.len() as f64 * share) as usize).min(sorted.len().saturating_sub(1));
    sorted.get(place).copied().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{answer, Scripted};
    use serde_json::json;

    #[test]
    fn the_latency_case_is_seven_yes_no_prompts() {
        let mut engine = Scripted::new();
        let got = answer(&mut engine, &latency_case()).expect("an answer");
        assert_eq!(engine.prompts.len(), 7);
        assert_eq!(got["answers"].as_object().unwrap().len(), 3);
        // asked in the order written: the yes/no question, the three teams, the three levels above the lowest
        let ends: Vec<&str> = engine.prompts.iter().map(|p| p.rsplit('\n').nth(1).unwrap()).collect();
        assert!(ends[0].ends_with("get a refund for the mouse?"), "{ends:?}");
        assert_eq!(
            ends[1..4],
            [
                "Candidate: billing: payments, refunds, charges",
                "Candidate: shipping: deliveries, missing parcels, tracking",
                "Candidate: tech: a product that does not work"
            ]
        );
        assert_eq!(ends[4..], ["Level: annoyed", "Level: angry", "Level: furious"]);
        assert!(latency_case().to_string().starts_with("{\"state\":\"Customer message, received Tuesday morning."));
    }

    #[test]
    fn the_largest_difference_is_taken_over_every_probability() {
        let a = json!({"answers": {
            "y": {"type": "noul", "noul": 0.90},
            "c": {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}, "confidence": 0.4},
            "s": {"type": "score", "score": 1.0, "legend": {"0": "low", "1": "mid", "2": "high"},
                  "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2}, "confidence": 0.5}}});
        assert_eq!(largest_difference(&a, &a), Some(0.0));
        let mut b = a.clone();
        b["answers"]["y"]["noul"] = json!(0.91);
        b["answers"]["c"]["probabilities"] = json!({"a": 0.65, "b": 0.35});
        b["answers"]["s"]["probabilities"] = json!({"0": 0.2, "2": 0.28, "1": 0.52});
        assert!((largest_difference(&a, &b).unwrap() - 0.08).abs() < 1e-12);
        // a score's probabilities as a list, as the earlier program wrote them, are the same levels
        b["answers"]["s"]["probabilities"] = json!([0.2, 0.52, 0.28]);
        assert!((largest_difference(&a, &b).unwrap() - 0.08).abs() < 1e-12);
        assert!((largest_difference(&b, &a).unwrap() - 0.08).abs() < 1e-12);
        // the earlier program's lines carried the answer under "response"
        assert!((largest_difference(&json!({"ms": 3.0, "response": a}), &b).unwrap() - 0.08).abs() < 1e-12);
    }

    #[test]
    fn answers_of_different_shapes_are_not_compared() {
        let a = json!({"answers": {"y": {"type": "noul", "noul": 0.9}, "c": {"type": "choice", "probabilities": {"a": 0.7, "b": 0.3}}}});
        let scored = json!({"answers": {"s": {"type": "score", "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2}}}});
        assert_eq!(largest_difference(&scored, &scored), Some(0.0));
        let score = |probabilities: Value| json!({"answers": {"s": {"type": "score", "probabilities": probabilities}}});
        let change = |path: &[&str], to: Value| {
            let mut b = a.clone();
            let mut at = &mut b;
            for key in path {
                at = &mut at[*key];
            }
            *at = to;
            b
        };
        for b in [
            json!({"error": {"code": "engine", "message": "gone"}}),
            json!({"answers": {"y": {"type": "noul", "noul": 0.9}}}),
            change(&["answers", "y"], json!({"type": "score", "probabilities": [1.0]})),
            change(&["answers", "y", "noul"], json!("high")),
            change(&["answers", "c", "probabilities"], json!({"a": 0.7, "z": 0.3})),
            change(&["answers", "c", "probabilities"], json!({"a": 1.0})),
            change(&["answers", "c", "type"], json!("ranking")),
        ] {
            assert_eq!(largest_difference(&a, &b), None, "{b}");
        }
        // a score with a level missing, one too many, one that is not a number, or keys that are not the levels' numbers
        for probabilities in [
            json!([0.5, 0.5]),
            json!({"0": 0.2, "1": 0.3, "2": 0.3, "3": 0.2}),
            json!({"0": 0.2, "1": "most", "2": 0.2}),
            json!({"0": 0.2, "1": 0.6, "3": 0.2}),
            json!({"low": 0.2, "mid": 0.6, "high": 0.2}),
            json!("high"),
        ] {
            assert_eq!(largest_difference(&scored, &score(probabilities.clone())), None, "{probabilities}");
            assert_eq!(largest_difference(&score(probabilities.clone()), &scored), None, "{probabilities}");
        }
    }

    #[test]
    fn the_middle_and_the_ninetieth_of_a_list() {
        assert_eq!(at_share(&[], 0.5), 0.0);
        assert_eq!(at_share(&[3.0], 0.5), 3.0);
        assert_eq!(at_share(&[5.0, 1.0, 3.0], 0.5), 3.0);
        let twenty: Vec<f64> = (1..=20).rev().map(f64::from).collect();
        assert_eq!((at_share(&twenty, 0.5), at_share(&twenty, 0.9), at_share(&twenty, 1.0)), (11.0, 19.0, 20.0));
    }
}
