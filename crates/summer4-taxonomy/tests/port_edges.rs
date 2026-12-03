//! Ports of the edge-map tests of summer4 `test_flows.py`, with hand-built edge maps.
mod common;

use common::{sel, sir_age};
use std::sync::Arc;
use summer4_taxonomy::{EdgeMap, EdgeRoles, EdgeSelector, Kleene, PropRef, Selector};

use EdgeSelector::{Dest, Source};

#[test]
fn test_edgemap_labels_demangle() {
    let (state, age, pm) = sir_age();
    let src = pm
        .select_one(&(sel(&state, "S") & sel(&age, "0-4")))
        .unwrap();
    let dest = pm
        .select_one(&(sel(&state, "I") & sel(&age, "0-4")))
        .unwrap();
    let em = EdgeMap::from_indices(
        Arc::new(pm),
        Some(vec![src]),
        Some(vec![dest]),
        EdgeRoles::default(),
    )
    .unwrap();
    assert_eq!(em.labels(), ["state=S_age=0-4 -> state=I_age=0-4"]);
}

#[test]
fn test_source_dest_kleene_table() {
    let (state, _age, pm) = sir_age();
    let s_rows = pm.select(&sel(&state, "S")).unwrap();
    let i_rows = pm.select(&sel(&state, "I")).unwrap();
    let all: Vec<u32> = (0..pm.size() as u32).collect();
    let pm = Arc::new(pm);
    let roles = EdgeRoles::default;
    let trans =
        EdgeMap::from_indices(pm.clone(), Some(s_rows.clone()), Some(i_rows), roles()).unwrap();
    let exit = EdgeMap::from_indices(pm.clone(), Some(all), None, roles()).unwrap();
    let entry = EdgeMap::from_indices(pm.clone(), None, Some(s_rows), roles()).unwrap();
    use Kleene::{False, True, Unknown};
    let every = || Selector::Everything;
    let all_eq = |v: Vec<Kleene>, k: Kleene| v.iter().all(|x| *x == k);

    assert!(all_eq(trans.kleene(&Dest(every())).unwrap(), True));
    assert!(all_eq(exit.kleene(&Dest(every())).unwrap(), Unknown));
    assert!(all_eq(entry.kleene(&Source(every())).unwrap(), Unknown));
    assert!(all_eq(entry.kleene(&Dest(every())).unwrap(), True));
    assert!(all_eq(exit.kleene(&Source(every())).unwrap(), True));
    assert!(all_eq(
        exit.kleene(&Dest(sel(&state, "I"))).unwrap(),
        Unknown
    ));
    // UNKNOWN & TRUE = UNKNOWN; UNKNOWN & FALSE = FALSE
    let combo = exit
        .kleene(&(Dest(every()) & Source(sel(&state, "S"))))
        .unwrap();
    for r in pm.select(&sel(&state, "S")).unwrap() {
        assert_eq!(combo[r as usize], Unknown);
    }
    for r in pm.select(&!sel(&state, "S")).unwrap() {
        assert_eq!(combo[r as usize], False);
    }
    let s_mask = exit.kleene(&Source(sel(&state, "S"))).unwrap();
    assert!(s_mask.iter().all(|k| matches!(k, True | False)));
    // A bare Everything is not gated.
    assert!(all_eq(
        exit.kleene(&EdgeSelector::Everything).unwrap(),
        True
    ));
}

#[test]
fn test_select_moves_mask() {
    let (state, age, pm) = sir_age();
    let s_rows = pm.select(&sel(&state, "S")).unwrap();
    let i_rows = pm.select(&sel(&state, "I")).unwrap();
    let em = EdgeMap::from_indices(
        Arc::new(pm),
        Some(s_rows),
        Some(i_rows),
        EdgeRoles::default(),
    )
    .unwrap();
    let moved = em.moves_mask(PropRef::Prop(&state)).unwrap();
    assert_eq!(moved.len(), em.n_edges());
    assert!(moved.iter().all(|m| *m));
    assert!(
        em.moves_mask(PropRef::Prop(&age))
            .unwrap()
            .iter()
            .all(|m| !m)
    );
    assert_eq!(em.select(&Source(sel(&age, "0-4"))).unwrap().len(), 1);
}
