//! `Output` tests: the meta table of spec §4.4 row by row, errors, and ports of summer4's
//! `test_sum_by.py`, `test_cumulative_integral.py`, `test_output_algebra.py`,
//! `test_flow_outputs.py` and `test_time_free_outputs.py` (value parts).

use std::sync::Arc;

use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{BinaryOp, UnaryOp};
use summer4_outputs::typed::{Compartments, Edges, Groups, Timed, Typed, Untimed};
use summer4_outputs::{AxisName, Labels, OutMeta, Output, OutputError, Strata, TimeAxis};
use summer4_taxonomy::{
    EdgeMap, EdgeRoles, EdgeSelector, PropRef, Property, PropertyMap, PyExc, Selector, Side,
    TaxonomyError,
};

fn close(a: f64, b: f64, rtol: f64) {
    assert!(
        (a - b).abs() <= rtol * a.abs().max(b.abs()).max(1.0),
        "{a} vs {b}"
    );
}

fn close_all(a: &[f64], b: &[f64], rtol: f64) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        close(*x, *y, rtol);
    }
}

fn prop(name: &str, traits: &[&str]) -> Property {
    Property::new(name, traits.iter().copied()).unwrap()
}

fn err<T: std::fmt::Debug>(r: Result<T, OutputError>) -> OutputError {
    r.unwrap_err()
}

fn comp_output(pmap: &PropertyMap, times: &[f64], values: Vec<f64>) -> Output {
    Output::new(
        OutMeta {
            times: TimeAxis::new(times),
            timed: true,
            strata: Some(Strata {
                name: AxisName::Compartment,
                width: pmap.size(),
                labels: Some(Labels::Map(Arc::new(pmap.clone()))),
            }),
        },
        values,
    )
    .unwrap()
}

fn raw_group(times: &[f64], timed: bool, width: usize, values: Vec<f64>) -> Output {
    Output::new(
        OutMeta {
            times: TimeAxis::new(times),
            timed,
            strata: Some(Strata {
                name: AxisName::Group,
                width,
                labels: None,
            }),
        },
        values,
    )
    .unwrap()
}

// --- test_sum_by.py ------------------------------------------------------------------------

struct SumByFixture {
    state: Property,
    age: Property,
    strain: Property,
    pmap: PropertyMap,
    y: Vec<f64>,
}

fn sum_by_fixture() -> SumByFixture {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["child", "adult"]);
    let strain = prop("strain", &["a", "b", "c"]);
    let pmap = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap()
        .stratify(&strain, Some(&state.sel("I").unwrap()))
        .unwrap();
    let y: Vec<f64> = (1..=pmap.size()).map(|i| i as f64).collect();
    SumByFixture {
        state,
        age,
        strain,
        pmap,
        y,
    }
}

fn by_hand(f: &SumByFixture, keep: &[(&str, &str)]) -> f64 {
    let mut total = 0.0;
    for (label, v) in f.pmap.labels().iter().zip(&f.y) {
        let parts: Vec<&str> = label.split('_').collect();
        if keep
            .iter()
            .all(|(p, t)| parts.contains(&format!("{p}={t}").as_str()))
        {
            total += v;
        }
    }
    total
}

#[test]
fn property_data_sum_by_none_one_and_two() {
    let f = sum_by_fixture();
    let o = comp_output(&f.pmap, &[0.0], f.y.clone());
    let all = o.sum_by(&[], None).unwrap();
    close(all.values[0], f.y.iter().sum(), 1e-14);
    let by_age = o.sum_by(&[PropRef::Prop(&f.age)], None).unwrap();
    assert_eq!(by_age.labels(), vec!["age=child", "age=adult"]);
    close_all(
        &by_age.values,
        &[
            by_hand(&f, &[("age", "child")]),
            by_hand(&f, &[("age", "adult")]),
        ],
        1e-14,
    );
    let by_both = o
        .sum_by(&[PropRef::Prop(&f.age), PropRef::Prop(&f.strain)], None)
        .unwrap();
    let want_labels: Vec<String> = ["child", "adult"]
        .iter()
        .flat_map(|a| ["a", "b", "c"].map(|s| format!("age={a}_strain={s}")))
        .collect();
    assert_eq!(by_both.labels(), want_labels);
    let want: Vec<f64> = ["child", "adult"]
        .iter()
        .flat_map(|a| ["a", "b", "c"].map(|s| by_hand(&f, &[("age", a), ("strain", s)])))
        .collect();
    close_all(&by_both.values, &want, 1e-14);
    assert_eq!(by_both.dims(), vec!["time", "group"]);
    let _ = &f.state;
}

#[test]
fn sum_by_repeated_property_raises() {
    let f = sum_by_fixture();
    let o = comp_output(&f.pmap, &[0.0], f.y.clone());
    let e = err(o.sum_by(&[PropRef::Prop(&f.age), PropRef::Name("age")], None));
    assert_eq!(
        e.to_string(),
        "sum_by() repeats a property: ['age', 'age']."
    );
    assert_eq!(e.py_exc(), PyExc::ValueError);
}

#[test]
fn output_sum_by_keeps_time_and_series_raises() {
    let f = sum_by_fixture();
    let n = f.pmap.size();
    let vals: Vec<f64> = (0..3 * n).map(|i| i as f64 * 0.5).collect();
    let o = comp_output(&f.pmap, &[0.0, 1.0, 2.0], vals.clone());
    let total = o.sum_by(&[], None).unwrap();
    assert_eq!(total.dims(), vec!["time"]);
    for r in 0..3 {
        close(
            total.values[r],
            vals[r * n..(r + 1) * n].iter().sum(),
            1e-14,
        );
    }
    let e = err(total.sum_by(&[], None));
    assert_eq!(
        e.to_string(),
        "sum_by() keeps time, and this output has nothing else to sum. Reduce over time with \
         integrate(), cumulative_integral() or rolling()."
    );
    // the two-property case on the first time row
    let by_two = o
        .sum_by(&[PropRef::Prop(&f.age), PropRef::Prop(&f.strain)], None)
        .unwrap();
    assert_eq!(by_two.shape(), vec![3, 6]);
}

/// Ageing chain: three states times three ages, edges `age i -> age i+1`, mass 0.2 each.
fn ageing() -> (Property, PropertyMap, Arc<EdgeMap>, Output) {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["0-4", "5-9", "10+"]);
    let pmap = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let labels = pmap.labels();
    let find = |l: &str| labels.iter().position(|x| x == l).unwrap() as u32;
    let (mut src, mut dest) = (vec![], vec![]);
    for s in ["S", "I", "R"] {
        for (a, b) in [("0-4", "5-9"), ("5-9", "10+")] {
            src.push(find(&format!("state={s}_age={a}")));
            dest.push(find(&format!("state={s}_age={b}")));
        }
    }
    let em = Arc::new(
        EdgeMap::from_indices(
            Arc::new(pmap.clone()),
            Some(src),
            Some(dest),
            EdgeRoles::default(),
        )
        .unwrap(),
    );
    let flow = Output::new(
        OutMeta {
            times: TimeAxis::new(vec![0.0, 1.0]),
            timed: true,
            strata: Some(Strata {
                name: AxisName::Edge,
                width: 6,
                labels: Some(Labels::Edges {
                    map: em.clone(),
                    rows: None,
                }),
            }),
        },
        vec![0.2; 12],
    )
    .unwrap();
    (age, pmap, em, flow)
}

#[test]
fn sum_over_source_vs_dest_ageing() {
    let (age, _, _, flow) = ageing();
    let by_src = flow
        .sum_by(&[PropRef::Prop(&age)], Some(Side::Source))
        .unwrap();
    let by_dest = flow
        .sum_by(&[PropRef::Prop(&age)], Some(Side::Dest))
        .unwrap();
    assert_eq!(by_src.shape(), vec![2, 3]);
    close_all(&by_src.values[..3], &[0.6, 0.6, 0.0], 1e-14);
    close_all(&by_dest.values[..3], &[0.0, 0.6, 0.6], 1e-14);
    assert_eq!(by_src.labels(), vec!["age=0-4", "age=5-9", "age=10+"]);
}

#[test]
fn sum_over_requires_side_on_edge_and_side_rules() {
    let (age, pmap, _, flow) = ageing();
    let e = err(flow.sum_by(&[PropRef::Prop(&age)], None));
    assert_eq!(
        e.to_string(),
        "sum_by() on a flow (edge) output requires side='source' or side='dest'; neither is \
         a safe default."
    );
    let comps = comp_output(&pmap, &[0.0], vec![1.0; pmap.size()]);
    assert_eq!(
        err(comps.sum_by(&[PropRef::Prop(&age)], Some(Side::Source))).to_string(),
        "side= is only valid on edge outputs."
    );
    assert_eq!(
        err(comps.sum_by(&[], Some(Side::Source))).to_string(),
        "side= is only valid with properties to keep."
    );
    // unlabelled values
    let raw = raw_group(&[0.0], true, 2, vec![1.0, 2.0]);
    let e = err(raw.sum_by(&[PropRef::Prop(&age)], None));
    assert_eq!(
        e.to_string(),
        "sum_by(prop, ...) requires PropertyData values."
    );
    assert_eq!(e.py_exc(), PyExc::TypeError);
}

#[test]
fn edge_selection_then_sum_by_gathers_ids_at_the_kept_rows() {
    let (age, pmap, _, flow) = ageing();
    let a0 = age.sel("0-4").unwrap();
    let sel = flow.select_edges(&EdgeSelector::Source(a0)).unwrap();
    assert_eq!(sel.shape(), vec![2, 3]);
    let all = flow.labels();
    let kept = sel.labels();
    assert_eq!(kept.len(), 3);
    for l in &kept {
        assert!(all.contains(l) && l.contains("age=0-4 ->"), "{l}");
    }
    let src = sel
        .sum_by(&[PropRef::Prop(&age)], Some(Side::Source))
        .unwrap();
    close_all(&src.values[..3], &[0.6, 0.0, 0.0], 1e-14);
    let dest = sel
        .sum_by(&[PropRef::Prop(&age)], Some(Side::Dest))
        .unwrap();
    close_all(&dest.values[..3], &[0.0, 0.6, 0.0], 1e-14);
    // select again on the already selected edges, by mask over its own width
    let again = sel.select_mask(&[true, false, true]).unwrap();
    assert_eq!(again.shape(), vec![2, 2]);
    assert_eq!(again.labels(), vec![kept[0].clone(), kept[2].clone()]);
    // a compartment selector on edges
    let s = pmap.properties()[0].sel("S").unwrap();
    let e = err(flow.select(&s));
    assert!(matches!(
        e,
        OutputError::Taxonomy(TaxonomyError::CompartmentSelectorOnEdges { .. })
    ));
    assert_eq!(e.py_exc(), PyExc::TypeError);
    // an edge selector on compartments
    let comps = comp_output(&pmap, &[0.0], vec![1.0; pmap.size()]);
    let e = err(comps.select_edges(&EdgeSelector::Everything));
    assert!(matches!(
        e,
        OutputError::Taxonomy(TaxonomyError::EdgeSelectorOnCompartments)
    ));
}

#[test]
fn select_compartments_mask_and_errors() {
    let f = sum_by_fixture();
    let n = f.pmap.size();
    let o = comp_output(&f.pmap, &[0.0, 1.0], (0..2 * n).map(|i| i as f64).collect());
    let inf = o.select(&f.state.sel("I").unwrap()).unwrap();
    assert_eq!(inf.shape(), vec![2, 6]);
    assert!(inf.labels().iter().all(|l| l.starts_with("state=I")));
    assert_eq!(inf.dims(), vec!["time", "compartment"]);
    // same values as gathering by hand
    let idx: Vec<usize> = f
        .pmap
        .labels()
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("state=I"))
        .map(|(i, _)| i)
        .collect();
    for r in 0..2 {
        for (j, &i) in idx.iter().enumerate() {
            assert_eq!(inf.values[r * 6 + j], o.values[r * n + i]);
        }
    }
    // chained select keeps working on the sub-map
    let child = inf.select(&f.age.sel("child").unwrap()).unwrap();
    assert_eq!(child.shape(), vec![2, 3]);
    // mask
    let mask: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let m = o.select_mask(&mask).unwrap();
    assert_eq!(m.shape(), vec![2, mask.iter().filter(|b| **b).count()]);
    let e = err(o.select_mask(&[true]));
    assert_eq!(
        e.to_string(),
        format!("Boolean mask shape (1,) does not match aligned size {n}.")
    );
    // unlabelled values cannot be selected
    let raw = raw_group(&[0.0], true, 2, vec![1.0, 2.0]);
    let e = err(raw.select(&Selector::Everything));
    assert_eq!(e.to_string(), "select() requires PropertyData values.");
    assert_eq!(e.py_exc(), PyExc::TypeError);
}

// --- test_cumulative_integral.py -----------------------------------------------------------

const TIMES: [f64; 6] = [0.0, 0.5, 2.0, 2.5, 6.0, 10.0];
const RATE: [f64; 6] = [1.0, 3.0, 2.0, 5.0, 4.0, 0.5];

fn rate() -> Output {
    Output::series(&TIMES, &RATE).unwrap()
}

fn hand_trapezoid(i0: usize, i1: usize) -> Vec<f64> {
    let mut out = vec![0.0; 6];
    for i in i0 + 1..=i1 {
        out[i] = out[i - 1] + 0.5 * (RATE[i - 1] + RATE[i]) * (TIMES[i] - TIMES[i - 1]);
    }
    out
}

#[test]
fn cumulative_integral_matches_hand_trapezoid_on_a_non_uniform_grid() {
    let got = rate().cumulative_integral(None, None).unwrap();
    assert_eq!(got.dims(), vec!["time"]);
    assert_eq!(&*got.meta.times.values, &TIMES);
    close_all(&got.values, &hand_trapezoid(0, 5), 1e-6);
    assert_eq!(got.values[0], 0.0);
}

#[test]
fn cumulative_integral_window_zero_outside_and_errors() {
    let got = rate().cumulative_integral(Some(0.5), Some(6.0)).unwrap();
    close_all(&got.values, &hand_trapezoid(1, 4), 1e-6);
    assert_eq!(got.values[1], 0.0);
    assert_eq!(got.values[5], 0.0);
    let from_two = rate().cumulative_integral(Some(2.0), None).unwrap();
    close_all(&from_two.values, &hand_trapezoid(2, 5), 1e-6);
    let e = err(rate().cumulative_integral(Some(1.0), None));
    assert!(
        e.to_string()
            .starts_with("cumulative_integral start=1.0 (model time 1.0) is not a save time."),
        "{e}"
    );
    assert_eq!(
        err(rate().cumulative_integral(Some(6.0), Some(2.0))).to_string(),
        "cumulative_integral end is before start (save indexes 4 and 2)."
    );
    assert_eq!(
        err(rate().cumulative_integral_rule(None, None, IntegrateRule::Simpson)).to_string(),
        "cumulative_integral supports method='trapezoid' only, got 'simpson'."
    );
}

#[test]
fn cumulative_integral_equals_integrate_intervals_cumsum_shifted_by_one_point() {
    let series = rate();
    let running = series
        .integrate_intervals(IntegrateRule::Trapezoid)
        .unwrap()
        .cumsum(None, None)
        .unwrap();
    let mut want = vec![0.0];
    want.extend_from_slice(&running.values);
    close_all(
        &series.cumulative_integral(None, None).unwrap().values,
        &want,
        1e-6,
    );
    let last = *series
        .cumulative_integral(None, None)
        .unwrap()
        .values
        .last()
        .unwrap();
    let total = series
        .integrate(IntegrateRule::Trapezoid)
        .unwrap()
        .scalar()
        .unwrap();
    close(last, total, 1e-6);
}

#[test]
fn cumulative_integral_keeps_the_map_and_integrates_each_column() {
    let state = prop("state", &["S", "I", "R"]);
    let pmap = PropertyMap::from_property(&state);
    let mut data = vec![];
    for r in RATE {
        data.extend_from_slice(&[r, 2.0 * r, 0.0]);
    }
    let series = comp_output(&pmap, &TIMES, data);
    let got = series.cumulative_integral(None, None).unwrap();
    assert_eq!(got.labels(), pmap.labels());
    let want = hand_trapezoid(0, 5);
    for k in 0..6 {
        close(got.values[k * 3], want[k], 1e-6);
        close(got.values[k * 3 + 1], 2.0 * want[k], 1e-6);
        assert_eq!(got.values[k * 3 + 2], 0.0);
    }
}

#[test]
fn single_save_time_is_zero_and_cumsum_is_a_running_sum() {
    let one = Output::series(&[3.0], &[7.0]).unwrap();
    assert_eq!(
        one.cumulative_integral(None, None).unwrap().values.to_vec(),
        vec![0.0]
    );
    let got = rate().cumsum(None, None).unwrap();
    let mut acc = 0.0;
    let want: Vec<f64> = RATE
        .iter()
        .map(|r| {
            acc += r;
            acc
        })
        .collect();
    close_all(&got.values, &want, 1e-14);
}

// --- test_output_algebra.py ----------------------------------------------------------------

#[test]
fn per_age_over_total_keeps_the_map() {
    let age = prop("age", &["0", "5"]);
    let pmap = PropertyMap::from_property(&age);
    let times = [0.0, 1.0, 2.0];
    let per = Output::new(
        OutMeta {
            times: TimeAxis::new(times.as_slice()),
            timed: true,
            strata: Some(Strata {
                name: AxisName::Group,
                width: 2,
                labels: Some(Labels::Map(Arc::new(pmap.clone()))),
            }),
        },
        vec![2.0, 6.0, 4.0, 8.0, 1.0, 3.0],
    )
    .unwrap();
    let total = Output::series(&times, &[8.0, 12.0, 4.0]).unwrap();
    let ratio = per.binary(BinaryOp::Div, &total).unwrap();
    assert_eq!(ratio.dims(), vec!["time", "group"]);
    assert_eq!(ratio.labels(), pmap.labels());
    close_all(
        &ratio.values,
        &[0.25, 0.75, 1.0 / 3.0, 2.0 / 3.0, 0.25, 0.75],
        1e-12,
    );
    // the reverse order: total / per has the richer dims too, with the map kept
    let flipped = total.binary(BinaryOp::Div, &per).unwrap();
    assert_eq!(flipped.dims(), vec!["time", "group"]);
    assert_eq!(flipped.labels(), pmap.labels());
}

#[test]
fn same_map_addition_and_reflected_scalar() {
    let times = [0.0, 1.0];
    let left = raw_group(&times, true, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let right = raw_group(&times, true, 2, vec![10.0, 20.0, 30.0, 40.0]);
    let added = left.binary(BinaryOp::Add, &right).unwrap();
    assert_eq!(added.values.to_vec(), vec![11.0, 22.0, 33.0, 44.0]);
    let scaled = left.binary_array(BinaryOp::Div, &[2.0], true).unwrap();
    close_all(&scaled.values, &[2.0, 1.0, 2.0 / 3.0, 0.5], 1e-12);
    // row broadcast of an array of the output's width
    let rowed = left
        .binary_array(BinaryOp::Mul, &[10.0, 100.0], false)
        .unwrap();
    assert_eq!(rowed.values.to_vec(), vec![10.0, 200.0, 30.0, 400.0]);
    // an array of another length cannot broadcast (N9)
    let e = err(left.binary_array(BinaryOp::Add, &[1.0, 2.0, 3.0], false));
    assert_eq!(
        e.to_string(),
        "cannot broadcast an output of shape (2, 2) with an array of shape (3,)."
    );
}

#[test]
fn time_and_dim_mismatches_name_both_sides() {
    let left = Output::series(&[0.0, 1.0], &[1.0, 2.0]).unwrap();
    let other = Output::series(&[0.0, 5.0], &[1.0, 2.0]).unwrap();
    let e = err(left.binary(BinaryOp::Add, &other));
    assert_eq!(
        e.to_string(),
        "Output time axes differ: [0.0, 1.0] epoch=None vs [0.0, 5.0] epoch=None."
    );
    let mk = |name: &str| {
        Output::new(
            OutMeta {
                times: TimeAxis::new(vec![0.0, 1.0]),
                timed: true,
                strata: Some(Strata {
                    name: AxisName::Prop(name.into()),
                    width: 2,
                    labels: None,
                }),
            },
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap()
    };
    let e = err(mk("strain").binary(BinaryOp::Add, &mk("age")));
    assert_eq!(
        e.to_string(),
        "Output dims ('time', 'strain') and ('time', 'age') are not broadcastable. One side's \
         names must equal the other's, or be a subset (for example a per-age output divided \
         by a total)."
    );
}

#[test]
fn operands_with_different_maps_raise() {
    let a = PropertyMap::from_property(&prop("age", &["0", "5"]));
    let b = PropertyMap::from_property(&prop("sex", &["f", "m"]));
    let mk = |m: &PropertyMap| comp_output(m, &[0.0], vec![1.0, 2.0]);
    let e = err(mk(&a).binary(BinaryOp::Add, &mk(&b)));
    assert_eq!(
        e.to_string(),
        "Output operands do not share a PropertyMap (dims ('time', 'compartment') and \
         ('time', 'compartment'))."
    );
}

#[test]
fn cumsum_window_zeros_outside_and_requires_a_save_time() {
    let times = [0.0, 1.0, 2.0, 3.0];
    let series = Output::series(&times, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(
        series.cumsum(Some(1.0), Some(2.0)).unwrap().values.to_vec(),
        vec![0.0, 2.0, 5.0, 0.0]
    );
    assert_eq!(
        series.cumsum(Some(2.0), None).unwrap().values.to_vec(),
        vec![0.0, 0.0, 3.0, 7.0]
    );
    assert_eq!(
        series.cumsum(None, None).unwrap().values.to_vec(),
        vec![1.0, 3.0, 6.0, 10.0]
    );
    assert!(
        err(series.cumsum(Some(1.5), None))
            .to_string()
            .contains("is not a save time")
    );
    assert!(
        err(series.cumsum(Some(3.0), Some(1.0)))
            .to_string()
            .contains("end is before start")
    );
}

#[test]
fn midpoint_matches_summer2_convention_and_rolling_value_part() {
    let series = Output::series(&[0.0, 1.0, 2.0, 3.0], &[1.0, 3.0, 7.0, 8.0]).unwrap();
    assert_eq!(
        series.midpoint().unwrap().values.to_vec(),
        vec![1.0, 2.0, 5.0, 7.5]
    );

    let raw: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let ts: Vec<f64> = raw.clone();
    let s = Output::series(&ts, &raw).unwrap();
    let rolled = s.rolling(4, RollingHow::Mean, true, Some(3)).unwrap();
    for i in 0..12i64 {
        let (lo, hi) = ((i - 2).max(0), (i - 2 + 4).min(12));
        let v = rolled.values[i as usize];
        if hi - lo < 3 {
            assert!(v.is_nan());
        } else {
            close(
                v,
                raw[lo as usize..hi as usize].iter().sum::<f64>() / (hi - lo) as f64,
                1e-12,
            );
        }
    }
    let sum = s.rolling(5, RollingHow::Sum, false, Some(1)).unwrap();
    assert_eq!(sum.values[0], 0.0);
    assert_eq!(sum.values[4], 10.0);
    assert_eq!(sum.values[11], 7.0 + 8.0 + 9.0 + 10.0 + 11.0);
    assert_eq!(
        err(s.rolling(0, RollingHow::Sum, false, None)).to_string(),
        "window must be >= 1, got 0."
    );
}

// --- test_flow_outputs.py ------------------------------------------------------------------

#[test]
fn integrate_trapezoid_is_second_order() {
    let integral = |n: usize| {
        let ts: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let v: Vec<f64> = ts.iter().map(|t| t * t).collect();
        Output::series(&ts, &v)
            .unwrap()
            .integrate(IntegrateRule::Trapezoid)
            .unwrap()
            .scalar()
            .unwrap()
    };
    let (c, f) = (
        (integral(5) - 1.0 / 3.0).abs(),
        (integral(9) - 1.0 / 3.0).abs(),
    );
    assert!(f < c);
    assert!((c / f - 4.0).abs() <= 0.15 * 4.0);
}

#[test]
fn simpson_beats_trapezoid_and_raises() {
    let ts: Vec<f64> = (0..5).map(|i| i as f64 / 4.0).collect();
    let v: Vec<f64> = ts.iter().map(|t| t * t).collect();
    let o = Output::series(&ts, &v).unwrap();
    let trap = o
        .integrate(IntegrateRule::Trapezoid)
        .unwrap()
        .scalar()
        .unwrap();
    let simp = o
        .integrate(IntegrateRule::Simpson)
        .unwrap()
        .scalar()
        .unwrap();
    assert!((simp - 1.0 / 3.0).abs() < (trap - 1.0 / 3.0).abs());
    // panels
    let panels = o.integrate_intervals(IntegrateRule::Simpson).unwrap();
    assert_eq!(&*panels.meta.times.values, &[0.5, 1.0]);
    close(panels.values.iter().sum(), 1.0 / 3.0, 1e-14);
    let tp = o.integrate_intervals(IntegrateRule::Trapezoid).unwrap();
    assert_eq!(&*tp.meta.times.values, &ts[1..]);
    assert_eq!(tp.values.len(), 4);

    let even_t: Vec<f64> = (0..4).map(|i| i as f64 / 3.0).collect();
    let even = Output::series(&even_t, &even_t.iter().map(|t| t * t).collect::<Vec<_>>()).unwrap();
    assert!(
        err(even.integrate(IntegrateRule::Simpson))
            .to_string()
            .contains("odd number")
    );
    let un_t = [0.0, 0.2, 0.5, 0.8, 1.0];
    let un = Output::series(&un_t, &[0.0, 0.04, 0.25, 0.64, 1.0]).unwrap();
    assert!(
        err(un.integrate(IntegrateRule::Simpson))
            .to_string()
            .contains("uniform")
    );
    let one = Output::series(&[0.0], &[1.0]).unwrap();
    assert_eq!(
        err(one.integrate(IntegrateRule::Trapezoid)).to_string(),
        "integrate() needs at least 2 time points."
    );
    assert_eq!(
        err(one.integrate_intervals(IntegrateRule::Trapezoid)).to_string(),
        "integrate_intervals() needs at least 2 time points."
    );
}

// --- test_time_free_outputs.py -------------------------------------------------------------

#[test]
fn eager_series_over_its_integral_matches_hand_values() {
    let ts: Vec<f64> = (0..6).map(|i| i as f64).collect();
    let y = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
    let rate = Output::series(&ts, &y).unwrap();
    let integral = rate.integrate(IntegrateRule::Trapezoid).unwrap();
    assert!(!integral.meta.timed);
    assert_eq!(&*integral.meta.times.values, &[5.0]);
    let share = rate.binary(BinaryOp::Div, &integral).unwrap();
    let total: f64 = (0..5).map(|k| (y[k] + y[k + 1]) * 0.5).sum();
    let want: Vec<f64> = y.iter().map(|v| v / total).collect();
    close_all(&share.values, &want, 1e-12);
    assert_eq!(share.dims(), vec!["time"]);
    assert_eq!(&*share.meta.times.values, ts.as_slice());
    // either order: the timed side's axis wins
    let flipped = integral.binary(BinaryOp::Div, &rate).unwrap();
    assert_eq!(&*flipped.meta.times.values, ts.as_slice());
    for k in 1..6 {
        close(flipped.values[k], total / y[k], 1e-12);
    }
}

#[test]
fn series_minus_value_at_a_time_and_time_free_combination() {
    let ts = [0.0, 1.0, 2.0, 3.0];
    let rate = Output::series(&ts, &[3.0, 5.0, 8.0, 13.0]).unwrap();
    let at = rate.at(2.0).unwrap();
    assert_eq!(at.dims(), Vec::<String>::new());
    assert_eq!(&*at.meta.times.values, &[2.0]);
    let d = rate.binary(BinaryOp::Sub, &at).unwrap();
    assert_eq!(d.values.to_vec(), vec![-5.0, -3.0, 0.0, 5.0]);
    // two time-free outputs combine whatever their anchors
    let r = Output::series(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0]).unwrap();
    let ratio = r
        .integrate(IntegrateRule::Trapezoid)
        .unwrap()
        .binary(BinaryOp::Div, &r.at(0.0).unwrap())
        .unwrap();
    assert_eq!(ratio.dims(), Vec::<String>::new());
    close(ratio.scalar().unwrap(), 4.0, 1e-12);
    // two series on different grids still raise
    let a = Output::series(&[0.0, 1.0, 2.0, 3.0], &[1.0; 4]).unwrap();
    let b = Output::series(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4]).unwrap();
    assert!(
        err(a.binary(BinaryOp::Add, &b))
            .to_string()
            .contains("time axes differ")
    );
}

#[test]
fn per_age_over_all_age_total_keeps_the_map() {
    let age = prop("age", &["child", "adult"]);
    let pmap = PropertyMap::from_property(&age);
    let ts = [0.0, 1.0, 2.0];
    let by_age = Output::new(
        OutMeta {
            times: TimeAxis::new(ts.as_slice()),
            timed: true,
            strata: Some(Strata {
                name: AxisName::Group,
                width: 2,
                labels: Some(Labels::Map(Arc::new(pmap.clone()))),
            }),
        },
        vec![1.0, 3.0, 2.0, 6.0, 3.0, 9.0],
    )
    .unwrap();
    let integral = by_age.integrate(IntegrateRule::Trapezoid).unwrap();
    assert_eq!(integral.dims(), vec!["group"]);
    let all = integral.sum_by(&[], None).unwrap();
    assert_eq!(all.dims(), Vec::<String>::new());
    let attack = integral.binary(BinaryOp::Div, &all).unwrap();
    assert_eq!(attack.dims(), vec!["group"]);
    assert_eq!(attack.labels(), pmap.labels());
    close(attack.values.iter().sum(), 1.0, 1e-12);
    let share = by_age.binary(BinaryOp::Div, &all).unwrap();
    assert_eq!(share.dims(), vec!["time", "group"]);
    assert_eq!(share.labels(), pmap.labels());
    let total = all.values[0];
    close_all(
        &share.values,
        &by_age.values.iter().map(|v| v / total).collect::<Vec<_>>(),
        1e-12,
    );
}

#[test]
fn at_times_on_a_time_free_output_raises() {
    let total = Output::series(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0])
        .unwrap()
        .integrate(IntegrateRule::Trapezoid)
        .unwrap();
    let e = err(total.at_times(&[1.0]));
    assert_eq!(
        e.to_string(),
        "at_times() needs a 'time' axis, but this output has dims (): it was reduced over \
         time (anchor [2.0] epoch=None). Combine it with a series first (series / total), \
         read a running total with cumsum(), or give an array times with with_values()."
    );
    let grouped = raw_group(&[10.0], false, 2, vec![1.0, 2.0]);
    assert!(
        err(grouped.at_times(&[1.0]))
            .to_string()
            .contains("has dims ('group',): it was reduced over time (anchor [10.0] epoch=None)")
    );
    assert_eq!(
        err(grouped.at(1.0)).to_string(),
        "Output dims ('group',) have no 'time' axis."
    );
    assert_eq!(
        err(grouped.cumsum(None, None)).to_string(),
        "Output dims ('group',) have no 'time' axis."
    );
}

#[test]
fn at_times_interpolates_and_keeps_axes() {
    let o = raw_group(
        &[0.0, 2.0, 4.0],
        true,
        2,
        vec![0.0, 10.0, 10.0, 20.0, 20.0, 40.0],
    );
    let r = o.at_times(&[1.0, 3.0, 4.0, 9.0, -1.0]).unwrap();
    assert_eq!(&*r.meta.times.values, &[1.0, 3.0, 4.0, 9.0, -1.0]);
    assert_eq!(
        r.values.to_vec(),
        vec![5.0, 15.0, 15.0, 30.0, 20.0, 40.0, 20.0, 40.0, 0.0, 10.0]
    );
    assert_eq!(r.dims(), vec!["time", "group"]);
}

#[test]
fn scalar_and_unary_and_new_checks() {
    let s = Output::series(&[0.0, 1.0], &[1.0, 2.0]).unwrap();
    assert_eq!(
        err(s.scalar()).to_string(),
        "scalar() needs a 0-d output, but dims ('time',) have shape (2,). Reduce it first \
         (sum_by(), integrate(), at()), or use array()."
    );
    let n = s.unary(UnaryOp::Neg);
    assert_eq!(n.values.to_vec(), vec![-1.0, -2.0]);
    assert_eq!(n.dims(), vec!["time"]);
    // construction checks
    let meta = OutMeta {
        times: TimeAxis::new(vec![0.0, 1.0]),
        timed: true,
        strata: None,
    };
    assert!(Output::new(meta, vec![1.0]).is_err());
}

// --- typed facade --------------------------------------------------------------------------

#[test]
fn typed_facade_checks_kinds_and_threads_them() {
    let f = sum_by_fixture();
    let n = f.pmap.size();
    let o = comp_output(&f.pmap, &[0.0, 1.0, 2.0], vec![1.0; 3 * n]);
    let typed: Typed<Timed, Compartments> = o.clone().try_into().unwrap();
    let by_age: Typed<Timed, Groups> = typed.sum_by(&[PropRef::Prop(&f.age)]).unwrap();
    let grown = by_age.cumulative_integral(None, None).unwrap();
    let int: Typed<Untimed, Groups> = grown.integrate(IntegrateRule::Trapezoid).unwrap();
    assert_eq!(int.as_output().dims(), vec!["group"]);
    // wrong kinds are rejected at the conversion
    assert!(Typed::<Untimed, Compartments>::try_from(o.clone()).is_err());
    assert!(Typed::<Timed, Edges>::try_from(o).is_err());
    // edges carry sum_by_side
    let (age, _, _, flow) = ageing();
    let tf: Typed<Timed, Edges> = flow.try_into().unwrap();
    let g = tf.sum_by_side(&[PropRef::Prop(&age)], Side::Dest).unwrap();
    assert_eq!(g.as_output().shape(), vec![2, 3]);
}
