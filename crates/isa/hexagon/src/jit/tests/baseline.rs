//! Tests of the code for an x86-64 host without AVX, whose HVX operations and fused
//! scalars are instructions up to SSE4.2.
use super::{census, encodings, floats};
use rax_core::extensions::x86_64::{Extensions, without};

fn on_host_without_avx(run: impl FnOnce()) {
    without(Extensions::NEWER_THAN_WESTMERE, run);
}

#[test]
fn no_encoding_needs_a_host_with_avx() {
    on_host_without_avx(census::every_encoding_has_a_place_in_regions);
}

#[test]
fn code_without_avx_equals_the_interpreter() {
    on_host_without_avx(|| {
        encodings::vector_encodings_equal_the_interpreter();
        encodings::vector_numbers_at_the_limits_of_their_formats_equal_the_interpreter();
        floats::floating_point_stays_in_regions_with_every_number_and_mode();
    });
}
