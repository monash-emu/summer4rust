//! L0 parity: build each ladder model with the Rust builder API (transcribed from the summer4
//! notebook or test named in `parity/refs/models/<case>/meta.json["source"]`) and compare the
//! actualized structure with summer4's export, exactly: property-map codes, topological order,
//! per-flow src/dest indices, weights, scales, adjustment masks, pairing codes and
//! dynamic-split arrays.
//!
//! Skips (with a message) when `parity/refs/models/<case>` is absent. Keys used, from
//! `parity/README.md`: `meta.json` `flow_order`; `arrays.npz` `L0.pmap.codes` and
//! `L0.flow.<f>.{src_idx,dest_idx,weight,scale,adjust_mask.<k>,pair_src_codes,pair_dest_codes,
//! dynsplit.codes,dynsplit.group,dynsplit.singleton}`. The model builders are shared with the
//! L1-L2 tests (`summer4-parity`'s `models` module).
use ndarray::{Array2, OwnedRepr};
use summer4_model::{CompileOptions, FlowModel};
use summer4_parity::models::*;
use summer4_parity::npz::*;
use summer4_parity::p9::{BetaShape, KNOT_SPACING, N_KNOTS, contact_matrix, p9, population};

fn close(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        // L0 is exact; allow 1e-15 relative for the one division the platforms may round alike.
        let tol = 1e-15 * x.abs().max(y.abs());
        assert!((x - y).abs() <= tol, "{what}[{i}]: {x} vs {y}");
    }
}

fn check(case: &str, model: &FlowModel) {
    let Some((meta, mut npz)) = open_case(case) else {
        return;
    };
    let am = model
        .actualize(&CompileOptions::default())
        .unwrap_or_else(|e| panic!("{case}: {e}"));

    let codes_arr: Array2<i16> = npz.by_name::<OwnedRepr<i16>, _>("L0.pmap.codes").unwrap();
    let codes: Vec<i16> = codes_arr.iter().copied().collect();
    assert_eq!(am.pmap.codes(), &codes[..], "{case}: pmap codes");

    let order: Vec<String> = meta["flow_order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let got: Vec<String> = am.order.iter().map(|n| n.to_string()).collect();
    assert_eq!(got, order, "{case}: topological order");

    for f in &am.flows {
        let p = format!("L0.flow.{}.", f.name);
        let w = format!("{case}/{}", f.name);
        let idx = |v: &Option<Box<[u32]>>| -> Option<Vec<i32>> {
            v.as_ref().map(|b| b.iter().map(|&x| x as i32).collect())
        };
        assert_eq!(
            get1::<i32>(&mut npz, &format!("{p}src_idx")),
            idx(&f.src_idx),
            "{w}: src_idx"
        );
        assert_eq!(
            get1::<i32>(&mut npz, &format!("{p}dest_idx")),
            idx(&f.dest_idx),
            "{w}: dest_idx"
        );
        close(
            &get1::<f64>(&mut npz, &format!("{p}weight")).unwrap(),
            &f.weight,
            &format!("{w}: weight"),
        );
        close(
            &get1::<f64>(&mut npz, &format!("{p}scale")).unwrap(),
            &f.scale,
            &format!("{w}: scale"),
        );

        for (k, m) in f.adjust_masks.iter().enumerate() {
            let want = get1::<u8>(&mut npz, &format!("{p}adjust_mask.{k}"));
            let have: Option<Vec<u8>> = m.as_ref().map(|b| b.iter().map(|&x| x as u8).collect());
            assert_eq!(want, have, "{w}: adjust_mask.{k}");
        }
        assert!(
            !has(
                &mut npz,
                &format!("{p}adjust_mask.{}", f.adjust_masks.len())
            ),
            "{w}: extra adjust masks exported"
        );

        let want_ps = get1::<i32>(&mut npz, &format!("{p}pair_src_codes"));
        let have_ps: Option<Vec<i32>> = f
            .pair
            .as_ref()
            .map(|c| c.src.iter().map(|&x| x as i32).collect());
        assert_eq!(want_ps, have_ps, "{w}: pair_src_codes");
        let want_pd = get1::<i32>(&mut npz, &format!("{p}pair_dest_codes"));
        let have_pd: Option<Vec<i32>> = f
            .pair
            .as_ref()
            .map(|c| c.dest.iter().map(|&x| x as i32).collect());
        assert_eq!(want_pd, have_pd, "{w}: pair_dest_codes");

        let want_codes = get2::<i32>(&mut npz, &format!("{p}dynsplit.codes"));
        let want_group = get1::<i32>(&mut npz, &format!("{p}dynsplit.group"));
        let want_single = get1::<u8>(&mut npz, &format!("{p}dynsplit.singleton"));
        match &f.dynamic_split {
            None => {
                assert!(
                    want_codes.is_none() && want_group.is_none(),
                    "{w}: dynsplit exported"
                );
            }
            Some(d) => {
                let have: Vec<Vec<i32>> = d.codes.iter().map(|r| r.to_vec()).collect();
                assert_eq!(want_codes.unwrap(), have, "{w}: dynsplit.codes");
                let g: Vec<i32> = d.group.iter().map(|&x| x as i32).collect();
                assert_eq!(want_group.unwrap(), g, "{w}: dynsplit.group");
                let s: Vec<u8> = d.singleton.iter().map(|&x| x as u8).collect();
                assert_eq!(want_single.unwrap(), s, "{w}: dynsplit.singleton");
            }
        }
    }
}

#[test]
fn parity_l0_p1() {
    check("P1", &p1());
}

#[test]
fn parity_l0_p2() {
    check("P2", &p2());
}

#[test]
fn parity_l0_p7() {
    check("P7", &p7());
}

#[test]
fn parity_l0_p3() {
    check("P3", &p3());
}

#[test]
fn parity_l0_p5a() {
    check("P5a", &p5a());
}

#[test]
fn parity_l0_p5b() {
    check("P5b", &tb(false));
}

#[test]
fn parity_l0_p5b_adjust() {
    check("P5b_adjust", &tb(true));
}

#[test]
fn parity_l0_p6_proportionate() {
    check("P6_proportionate", &mixing_model(vec![1.0; 9]));
}

#[test]
fn parity_l0_p9_linear() {
    check("P9_linear", &p9(BetaShape::Linear, 16));
}

#[test]
fn parity_l0_p9_smooth() {
    check("P9_smooth", &p9(BetaShape::Smooth, 16));
}

/// The Rust generators against `P9.{mixing,population,knot_times}`: at most 4 ulp per entry
/// (`|a - b| <= 4 eps max(|a|, |b|)`), spec section 3.2.
#[test]
fn p9_generators_match_the_export() {
    for shape in [BetaShape::Linear, BetaShape::Smooth] {
        let case = shape.case();
        let Some((_, mut npz)) = open_case(case) else {
            continue;
        };
        let ulps = |a: &[f64], b: &[f64], what: &str| {
            assert_eq!(a.len(), b.len(), "{case}/{what}: length");
            let mut worst = 0.0_f64;
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                let u = if x == y {
                    0.0
                } else {
                    (x - y).abs() / (f64::EPSILON * x.abs().max(y.abs()))
                };
                assert!(u <= 4.0, "{case}/{what}[{i}]: {x:e} vs {y:e} ({u:.2} eps)");
                worst = worst.max(u);
            }
            println!("{case}/{what}: max {worst:.2} eps over {} entries", a.len());
        };
        let mixing = get1::<f64>(&mut npz, "P9.mixing").unwrap();
        ulps(&contact_matrix(16), &mixing, "mixing");
        let pop = get1::<f64>(&mut npz, "P9.population").unwrap();
        ulps(&population(16), &pop, "population");
        let kt = get1::<f64>(&mut npz, "P9.knot_times").unwrap();
        let ours: Vec<f64> = (0..N_KNOTS).map(|k| KNOT_SPACING * k as f64).collect();
        ulps(&ours, &kt, "knot_times");
    }
}

#[test]
fn parity_l0_p6_assortative() {
    check(
        "P6_assortative",
        &mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]),
    );
}
