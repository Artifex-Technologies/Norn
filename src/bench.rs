//! What `norn bench` measures with: the latency case (one text, three questions), the largest difference between two
//! answers' probabilities, and the middle of a list of numbers.
use serde_json::{json, Value};

/// The request of the latency case: a text of 177 tokens with a yes/no question, a choice of three and a score of four,
/// which become seven yes/no prompts (one, three, and one per level above the lowest).
pub fn latency_case() -> Value {
    let text = "Customer message, received Tuesday morning. I ordered a wireless keyboard and a matching mouse three weeks ago, \
        order number 4471. The keyboard arrived on time and works well, but the mouse never came. The tracking page has said \
        'label created' for nineteen days now. I wrote to your support address twice, on the 3rd and again on the 9th, and \
        nobody has answered either message. I was charged for both items on the day I ordered. I am not asking for anything \
        unreasonable: either send the mouse this week or refund what I paid for it. If I do not hear back by Friday I will \
        dispute the charge with my bank and leave a review describing how this was handled. I have bought from you for \
        years and this is the first time anything like this has happened, which is why I am so disappointed.";
    json!({
        "state": text,
        "questions": {
            "refund": {"type": "noul", "instructions": "Our policy refunds items not delivered within 14 days. Should this customer get a refund for the mouse?"},
            "team": {"type": "choice", "instructions": "Which team should handle this message?",
                     "criteria": {"billing": "payments, refunds, charges", "shipping": "deliveries, missing parcels, tracking", "tech": "a product that does not work"}},
            "anger": {"type": "score", "instructions": "How angry is the customer?", "criteria": ["calm", "annoyed", "angry", "furious"]}
        }
    })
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
                let (pa, pb) = (a.get("probabilities")?.as_array()?, b.get("probabilities")?.as_array()?);
                if pa.len() != pb.len() {
                    return None;
                }
                pa.iter().zip(pb).map(|(x, y)| Some((x.as_f64()?, y.as_f64()?))).collect::<Option<_>>()?
            }
            _ => return None,
        };
        largest = pairs.iter().fold(largest, |m, (x, y)| m.max((x - y).abs()));
    }
    Some(largest)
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

    #[test]
    fn the_latency_case_is_seven_yes_no_prompts() {
        let mut engine = Scripted::new();
        let got = answer(&mut engine, &latency_case()).expect("an answer");
        assert_eq!(engine.prompts.len(), 7);
        assert_eq!(got["answers"].as_object().unwrap().len(), 3);
    }

    #[test]
    fn the_largest_difference_is_taken_over_every_probability() {
        let a = json!({"answers": {
            "y": {"type": "noul", "noul": 0.90},
            "c": {"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}, "confidence": 0.4},
            "s": {"type": "score", "score": 1.0, "probabilities": [0.2, 0.6, 0.2], "confidence": 0.5}}});
        assert_eq!(largest_difference(&a, &a), Some(0.0));
        let mut b = a.clone();
        b["answers"]["y"]["noul"] = json!(0.91);
        b["answers"]["c"]["probabilities"] = json!({"a": 0.65, "b": 0.35});
        b["answers"]["s"]["probabilities"] = json!([0.2, 0.52, 0.28]);
        assert!((largest_difference(&a, &b).unwrap() - 0.08).abs() < 1e-12);
        // the earlier program's lines carried the answer under "response"
        assert!((largest_difference(&json!({"ms": 3.0, "response": a}), &b).unwrap() - 0.08).abs() < 1e-12);
    }

    #[test]
    fn answers_of_different_shapes_are_not_compared() {
        let a = json!({"answers": {"y": {"type": "noul", "noul": 0.9}, "c": {"type": "choice", "probabilities": {"a": 0.7, "b": 0.3}}}});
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
