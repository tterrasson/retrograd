use super::super::*;
use super::{FakeTransport, group, local_config, reply, scores_json};

#[test]
fn a_cached_verdict_is_reused_without_touching_the_transport() {
    let judge = RulerJudge::new(local_config()).unwrap();
    let mut transport = FakeTransport::new(vec![reply(&scores_json(&[
        (0, "ok", 0.75),
        (1, "ok", 0.25),
    ]))]);
    let first = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    // The transport is empty now: a second scoring can only come from the cache.
    let second = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    assert_eq!(first[0].value, second[0].value);
    assert_eq!(judge.stats().requests, 1);
    assert_eq!(judge.stats().cache_hits, 1);
}

#[test]
fn a_disabled_cache_never_reads_nor_writes() {
    let judge = RulerJudge::with_cache(
        local_config(),
        JudgeCacheMode::Disabled,
        "local:policy".into(),
    )
    .unwrap();
    let mut transport = FakeTransport::new(vec![
        reply(&scores_json(&[(0, "ok", 0.75), (1, "ok", 0.25)])),
        reply(&scores_json(&[(0, "ok", 0.75), (1, "ok", 0.25)])),
    ]);
    judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    // Both scorings hit the transport: nothing was cached.
    assert_eq!(transport.prompts.len(), 2);
    assert_eq!(judge.stats().cache_hits, 0);
}

#[test]
fn the_cache_identity_separates_judges_that_share_a_prompt() {
    // Two judges, two identities, same prompt: the second must not read the
    // first's verdict. This is what a weights fingerprint buys an
    // in-process judge.
    let first =
        RulerJudge::with_cache(local_config(), JudgeCacheMode::Memory, "v1".into()).unwrap();
    let second =
        RulerJudge::with_cache(local_config(), JudgeCacheMode::Memory, "v2".into()).unwrap();
    let mut transport = FakeTransport::new(vec![
        reply(&scores_json(&[(0, "ok", 0.75), (1, "ok", 0.25)])),
        reply(&scores_json(&[(0, "ok", 0.1), (1, "ok", 0.9)])),
    ]);
    let a = first
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    let b = second
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    assert_eq!(a[0].value, 0.75);
    assert_eq!(b[0].value, 0.1);
    // And the same judge under a new identity does not read the old one.
    let third =
        RulerJudge::with_cache(local_config(), JudgeCacheMode::Memory, "v3".into()).unwrap();
    let mut transport =
        FakeTransport::new(vec![reply(&scores_json(&[(0, "ok", 0.5), (1, "ok", 0.5)]))]);
    let c = third
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    assert_eq!(c[0].value, 0.5);
}

/// A cache failure reaches the agent stack as a reward failure, with the
/// operation that hit it still in the message.
#[test]
fn a_cache_failure_is_a_reward_error_that_names_the_operation() {
    let error: Error = JudgeCacheError::Io {
        op: "open judge cache",
        source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
    }
    .into();
    assert!(matches!(error, Error::Reward(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        "reward backend error: open judge cache: permission denied"
    );
    let empty: Error = JudgeCacheError::EmptyRow { key: "k".into() }.into();
    assert_eq!(
        empty.to_string(),
        "reward backend error: judge cache row 'k' carries neither scores nor a summary"
    );
}

#[test]
fn the_cache_round_trips_through_its_jsonl_file() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let path = tmp.path().join("cache.jsonl");
    let scores = vec![Score {
        value: 0.5,
        valid: true,
        explanation: Some("why".into()),
        error: None,
    }];
    let row = |key: &str| CacheRow {
        key: key.to_owned(),
        scores: Some(scores.clone()),
        text: None,
    };
    append_cache(Some(&path), row("k1")).unwrap();
    append_cache(Some(&path), row("k2")).unwrap();
    // Verdicts and summaries share the file and are read back into their own
    // maps: a summary must never be handed out as a score.
    append_cache(
        Some(&path),
        CacheRow {
            key: "k3".into(),
            scores: None,
            text: Some("a summary".into()),
        },
    )
    .unwrap();
    let (cache, texts) = load_cache(Some(&path)).unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(texts.get("k3").map(String::as_str), Some("a summary"));
    assert_eq!(cache.get("k1"), Some(&scores));
}

#[test]
fn nonpersistent_modes_ignore_an_existing_invalid_disk_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("cache.jsonl");
    std::fs::write(&path, "not JSON").unwrap();
    for mode in [JudgeCacheMode::Memory, JudgeCacheMode::Disabled] {
        let config = RulerConfig {
            cache_path: Some(path.clone()),
            ..local_config()
        };
        let judge = RulerJudge::with_cache(config, mode, "local".into()).unwrap();
        assert!(judge.core.cache.lock().unwrap().is_empty());
        assert!(judge.core.text_cache.lock().unwrap().is_empty());
    }
}

#[test]
fn a_failed_disk_write_is_not_reused_as_a_successful_verdict() {
    let tmp = tempfile::tempdir().unwrap();
    let config = RulerConfig {
        cache_path: Some(tmp.path().join("missing/cache.jsonl")),
        ..local_config()
    };
    let judge = RulerJudge::new(config).unwrap();
    let content = scores_json(&[(0, "ok", 0.75), (1, "ok", 0.25)]);
    let mut transport = FakeTransport::new(vec![reply(&content), reply(&content)]);
    for _ in 0..2 {
        assert!(
            judge
                .score_group_via(&mut transport, &group(&["a", "b"]))
                .is_err()
        );
    }
    assert_eq!(transport.prompts.len(), 2);
    assert!(judge.core.cache.lock().unwrap().is_empty());
    assert!(judge.core.store_text("summary".into(), "text").is_err());
    assert!(judge.core.cached_text("summary").is_none());
}

#[test]
fn changing_the_identity_evicts_previous_in_memory_verdicts() {
    let judge =
        RulerJudge::with_cache(local_config(), JudgeCacheMode::Memory, "v1".into()).unwrap();
    judge.core.store("key".into(), &[]).unwrap();
    judge.core.store_text("summary".into(), "text").unwrap();
    judge.set_cache_identity("v1".into());
    assert!(judge.core.cached("key").is_some());
    judge.set_cache_identity("v2".into());
    assert!(judge.core.cached("key").is_none());
    assert!(judge.core.cached_text("summary").is_none());
}

#[test]
fn a_memory_only_cache_still_shares_nothing_with_the_disk() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let path = tmp.path().join("cache.jsonl");
    let mut config = local_config();
    config.cache_path = Some(path.clone());
    let judge = RulerJudge::with_cache(config, JudgeCacheMode::Memory, "local".into()).unwrap();
    let mut transport = FakeTransport::new(vec![
        reply(&scores_json(&[(0, "ok", 0.75), (1, "ok", 0.25)])),
        reply(&scores_json(&[(0, "ok", 0.75), (1, "ok", 0.25)])),
    ]);
    judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    // Served from memory on the second call...
    judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    assert_eq!(judge.stats().cache_hits, 1);
    // ...but nothing was written to disk.
    assert!(!path.exists());
}
