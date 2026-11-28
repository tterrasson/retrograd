use super::valid_sampling;
use crate::common::sampling;

#[test]
fn sampling_validates_every_numeric_boundary() {
    let parsed = sampling(valid_sampling()).unwrap();
    assert_eq!(parsed.temperature, 1.0);
    assert_eq!(parsed.top_p, 1.0);
    assert_eq!(parsed.max_new_tokens, 8);
    assert_eq!(parsed.seed, 7);

    for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut value = valid_sampling();
        value.temperature = invalid;
        assert!(sampling(value).is_err(), "temperature={invalid}");
    }
    for invalid in [0.0, -0.1, 1.1, f32::NAN, f32::INFINITY] {
        let mut value = valid_sampling();
        value.top_p = invalid;
        assert!(sampling(value).is_err(), "top_p={invalid}");
    }
    let mut value = valid_sampling();
    value.max_new_tokens = 0;
    assert!(sampling(value).is_err());
}
