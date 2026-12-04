//! Borrow helpers for the slice kernels: split one workspace into read-only operands and the
//! mutable output (or read-write) pieces an instruction needs (spec perf-phase-a.md section 4.5).
//!
//! The helpers rely on the layout invariant of `analysis.rs`: operands lie below outputs. They
//! panic (a bug in the caller) when a requested slot lies in a mutable piece.

use super::plan::Slot;

/// `(operands, out)`: everything below `out.off` read-only (indexed by absolute offset), and the
/// output slice.
pub(crate) fn split_out<S>(ws: &mut [S], out: Slot) -> (&[S], &mut [S]) {
    let (lo, hi) = ws.split_at_mut(out.off as usize);
    (&*lo, &mut hi[..out.n()])
}

/// Read-only access to every slot outside one read-write hole (and outside the output above it).
pub(crate) struct Ro<'a, S> {
    lo: &'a [S],
    hi: &'a [S],
    hi_off: usize,
}

impl<'a, S> Ro<'a, S> {
    /// The elements of `s` (which must lie wholly below the hole, or wholly in the readable part
    /// above it).
    pub(crate) fn get(&self, s: Slot) -> &'a [S] {
        if s.len == 0 {
            return &[];
        }
        let (a, b) = (s.off as usize, (s.off + s.len) as usize);
        if b <= self.lo.len() {
            &self.lo[a..b]
        } else {
            assert!(
                a >= self.hi_off && b <= self.hi_off + self.hi.len(),
                "slot {s:?} lies in a mutable piece"
            );
            &self.hi[a - self.hi_off..b - self.hi_off]
        }
    }
}

/// `(ro, rw, out)` for an instruction with a read-write slot and, optionally, an output slot
/// above it (`FlowAccum`: `rw = dy`, `out = mass`; `ScatterAdd`: `out = None`). With an output,
/// the read-only part above `rw` ends at `out.off`.
pub(crate) fn split_rw<S>(
    ws: &mut [S],
    rw: Slot,
    out: Option<Slot>,
) -> (Ro<'_, S>, &mut [S], &mut [S]) {
    let (lo, rest) = ws.split_at_mut(rw.off as usize);
    let (mid, rest) = rest.split_at_mut(rw.n());
    match out {
        None => (
            Ro {
                lo: &*lo,
                hi: &*rest,
                hi_off: (rw.off + rw.len) as usize,
            },
            mid,
            &mut [],
        ),
        Some(o) => {
            assert!(o.off >= rw.off + rw.len, "output below the rw slot");
            let (hi, orest) = rest.split_at_mut((o.off - rw.off - rw.len) as usize);
            (
                Ro {
                    lo: &*lo,
                    hi: &*hi,
                    hi_off: (rw.off + rw.len) as usize,
                },
                mid,
                &mut orest[..o.n()],
            )
        }
    }
}

/// An operand over `n` elements: the whole slot, or one broadcast value (a length-1 slot when
/// `n > 1`).
#[derive(Clone, Copy)]
pub(crate) enum Arg<'a, S> {
    /// One value per element.
    Full(&'a [S]),
    /// One value for every element.
    Splat(S),
}

/// The operand `s` of an `n`-element instruction, read from `src` (indexed by absolute offset).
pub(crate) fn arg<S: Copy>(src: &[S], s: Slot, n: usize) -> Arg<'_, S> {
    if s.len == 1 && n > 1 {
        Arg::Splat(src[s.off as usize])
    } else {
        Arg::Full(&src[s.range()])
    }
}

/// [`arg`] over a [`Ro`] view.
pub(crate) fn arg_ro<'a, S: Copy>(src: &Ro<'a, S>, s: Slot, n: usize) -> Arg<'a, S> {
    let v = src.get(s);
    if s.len == 1 && n > 1 {
        Arg::Splat(v[0])
    } else {
        Arg::Full(v)
    }
}

// Used by the fast reverse (card A3).
#[allow(dead_code)]
/// Whether two slots overlap without being equal (the fast reverse falls back then).
pub(crate) fn partial_overlap(a: Slot, b: Slot) -> bool {
    a != b && a.len > 0 && b.len > 0 && a.off < b.off + b.len && b.off < a.off + a.len
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(off: u32, len: u32) -> Slot {
        Slot { off, len }
    }

    #[test]
    fn split_out_separates_operands_and_output() {
        let mut ws: Vec<f64> = (0..10).map(f64::from).collect();
        let (ro, out) = split_out(&mut ws, slot(6, 3));
        assert_eq!(ro.len(), 6);
        assert_eq!(out, &[6.0, 7.0, 8.0]);
        out[0] = ro[5] + ro[0];
        assert_eq!(ws[6], 5.0);
    }

    #[test]
    fn split_rw_without_output_reads_both_sides() {
        let mut ws: Vec<f64> = (0..10).map(f64::from).collect();
        let (ro, rw, out) = split_rw(&mut ws, slot(4, 2), None);
        assert!(out.is_empty());
        assert_eq!(ro.get(slot(1, 2)), &[1.0, 2.0]);
        assert_eq!(ro.get(slot(7, 3)), &[7.0, 8.0, 9.0]);
        assert_eq!(ro.get(slot(6, 1)), &[6.0]);
        rw[0] += ro.get(slot(9, 1))[0];
        assert_eq!(ws[4], 13.0);
    }

    #[test]
    fn split_rw_with_output_stops_before_it() {
        let mut ws: Vec<f64> = (0..10).map(f64::from).collect();
        let (ro, rw, out) = split_rw(&mut ws, slot(2, 2), Some(slot(7, 3)));
        assert_eq!(ro.get(slot(0, 2)), &[0.0, 1.0]);
        assert_eq!(ro.get(slot(4, 3)), &[4.0, 5.0, 6.0]);
        assert_eq!(rw, &[2.0, 3.0]);
        assert_eq!(out, &[7.0, 8.0, 9.0]);
        out[1] = 0.5;
        assert_eq!(ws[8], 0.5);
    }

    #[test]
    #[should_panic(expected = "mutable piece")]
    fn ro_get_in_the_hole_panics() {
        let mut ws = vec![0.0; 10];
        let (ro, _, _) = split_rw(&mut ws, slot(2, 2), None);
        ro.get(slot(3, 2));
    }

    #[test]
    #[should_panic(expected = "mutable piece")]
    fn ro_get_in_the_output_panics() {
        let mut ws = vec![0.0; 10];
        let (ro, _, _) = split_rw(&mut ws, slot(2, 2), Some(slot(6, 2)));
        ro.get(slot(5, 2));
    }

    #[test]
    fn arg_broadcasts_length_one() {
        let ws = [1.0, 2.0, 3.0, 4.0];
        match arg(&ws, slot(2, 1), 3) {
            Arg::Splat(v) => assert_eq!(v, 3.0),
            Arg::Full(_) => panic!("expected splat"),
        }
        match arg(&ws, slot(2, 1), 1) {
            Arg::Full(v) => assert_eq!(v, &[3.0]),
            Arg::Splat(_) => panic!("expected full"),
        }
        match arg(&ws, slot(1, 3), 3) {
            Arg::Full(v) => assert_eq!(v, &[2.0, 3.0, 4.0]),
            Arg::Splat(_) => panic!("expected full"),
        }
    }

    #[test]
    fn arg_ro_matches_arg() {
        let mut ws: Vec<f64> = (0..8).map(f64::from).collect();
        let (ro, _, _) = split_rw(&mut ws, slot(3, 1), None);
        match arg_ro(&ro, slot(6, 1), 4) {
            Arg::Splat(v) => assert_eq!(v, 6.0),
            Arg::Full(_) => panic!("expected splat"),
        }
        match arg_ro(&ro, slot(0, 3), 3) {
            Arg::Full(v) => assert_eq!(v, &[0.0, 1.0, 2.0]),
            Arg::Splat(_) => panic!("expected full"),
        }
    }

    #[test]
    fn partial_overlap_cases() {
        assert!(!partial_overlap(slot(0, 4), slot(0, 4)));
        assert!(!partial_overlap(slot(0, 4), slot(4, 2)));
        assert!(partial_overlap(slot(0, 4), slot(3, 2)));
        assert!(partial_overlap(slot(0, 4), slot(1, 2)));
        assert!(!partial_overlap(slot(2, 0), slot(0, 4)));
    }
}
