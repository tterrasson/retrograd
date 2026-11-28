use super::super::*;
use retrograd_spec::judge::{Aggregation, JudgeContext};

#[test]
fn strategies_and_context_round_trip_through_serde() {
    let config: RulerConfig = serde_json::from_str(
        r#"{"base_url":"http://x/v1","model":"m","strategy":{"mode":"pairwise","max_pairs":12},
            "context":{"max_request_chars":1000,"max_trajectory_chars":500,"max_message_chars":100,"head_ratio":0.5}}"#,
    )
    .unwrap();
    assert_eq!(
        config.strategy,
        JudgeStrategy::Pairwise {
            max_pairs: Some(12),
            both_orders: true,
            aggregation: Aggregation::WinRate,
        }
    );
    assert_eq!(config.context.max_request_chars, 1000);
    config.validate().unwrap();

    // Defaults stay listwise-with-fallback and a sane budget.
    let minimal: RulerConfig =
        serde_json::from_str(r#"{"base_url":"http://x/v1","model":"m"}"#).unwrap();
    assert_eq!(minimal.strategy, JudgeStrategy::Auto);
    assert_eq!(minimal.context, JudgeContext::default());
    minimal.validate().unwrap();

    let invalid: RulerConfig = serde_json::from_str(
        r#"{"base_url":"http://x/v1","model":"m","strategy":{"mode":"pairwise","max_pairs":0}}"#,
    )
    .unwrap();
    assert!(invalid.validate().is_err());
}
