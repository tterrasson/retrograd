use super::super::*;

/// A wave answers several groups out of one queue, so a request that fails
/// mid-slice must still consume the slice it owns. The next group must not
/// receive rows left by the failed request.
#[test]
fn a_request_consumes_its_whole_slice_of_the_wave() {
    let mut rows = VecDeque::from(vec![vec![1], vec![2], vec![3], vec![4]]);
    assert_eq!(take_rows(2, &mut rows).unwrap(), [vec![1], vec![2]]);
    assert_eq!(take_rows(2, &mut rows).unwrap(), [vec![3], vec![4]]);
    assert!(take_rows(1, &mut rows).is_err());
}

/// A short wave cannot leave rows behind either: whoever comes next would
/// read them as its own.
#[test]
fn a_wave_too_short_for_a_request_answers_nobody_with_stale_rows() {
    let mut rows = VecDeque::from(vec![vec![1], vec![2]]);
    assert!(take_rows(3, &mut rows).is_err());
    assert!(rows.is_empty());
}
