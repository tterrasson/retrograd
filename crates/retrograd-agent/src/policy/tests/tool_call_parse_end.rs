use super::super::tool_call_parse_end;

#[test]
fn a_turn_that_stopped_on_the_closer_excludes_only_that_last_token() {
    assert_eq!(tool_call_parse_end(5, true), 4);
}

#[test]
fn a_turn_cut_by_the_token_budget_keeps_every_token() {
    assert_eq!(tool_call_parse_end(5, false), 5);
}

#[test]
fn an_empty_generation_never_underflows() {
    assert_eq!(tool_call_parse_end(0, false), 0);
    assert_eq!(tool_call_parse_end(0, true), 0);
}
