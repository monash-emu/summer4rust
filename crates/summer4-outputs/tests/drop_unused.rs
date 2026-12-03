//! `ProblemBuilder::drop_unused`: a free entry nothing reads is an error by default and is
//! removed when the option is on.

mod common;

use common::load_p7;
use summer4_expr::ParamPath;
use summer4_outputs::ProblemBuilder;

#[test]
fn unread_free_entry_errors_by_default_and_is_dropped_on_request() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let build = |drop: bool| {
        ProblemBuilder::new(&p7.cm, p7.spec.clone())
            .outputs(&p7.set)
            .targets(&t)
            .free(vec![
                ParamPath::from_name("contact_rate"),
                ParamPath::from_name("never_read"),
            ])
            .drop_unused(drop)
            .build()
    };
    let msg = build(false)
        .err()
        .expect("errors without the option")
        .to_string();
    assert!(
        msg.contains("unknown parameter names") && msg.contains("never_read"),
        "{msg}"
    );
    let p = build(true).unwrap();
    assert_eq!(p.n_free(), 1);
    let names: Vec<_> = p.free_names().into_iter().map(|(n, _, _)| n).collect();
    assert_eq!(names, vec![ParamPath::from_name("contact_rate")]);
}
