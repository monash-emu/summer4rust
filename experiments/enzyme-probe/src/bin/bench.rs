//! P-d: ns per VJP for P-a, Enzyme versus hand-written (and the forward pass for scale).
//! Several repeats; reports median and min..max. Run under `devq bench` (see scripts/bench.sh).
use enzyme_probe::rng::Rng;
use enzyme_probe::sir::{self, Net, Ws};
use std::hint::black_box;
use std::time::Instant;

const POOL: usize = 64; // distinct random inputs, cycled, so nothing is constant-folded
const CALLS: usize = 200_000;
const REPEATS: usize = 9;

fn summarise(name: &str, mut ns: Vec<f64>) -> f64 {
    ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = ns[ns.len() / 2];
    println!(
        "{name:<28} median {med:8.1} ns   min {:8.1}  max {:8.1}   (spread {:.1}%)",
        ns[0],
        ns[ns.len() - 1],
        100.0 * (ns[ns.len() - 1] - ns[0]) / med
    );
    med
}

fn main() {
    let net = Net::new();
    let mut ws = Ws::new();
    let mut rng = Rng(1234);
    let mut ps = vec![vec![0.0; sir::NP]; POOL];
    let mut ys = vec![vec![0.0; sir::NS]; POOL];
    let mut cts = vec![vec![0.0; sir::NS]; POOL];
    let mut ts = vec![0.0; POOL];
    for k in 0..POOL {
        ts[k] = sir::random_inputs(&mut rng, &mut ps[k], &mut ys[k]);
        for v in cts[k].iter_mut() {
            *v = rng.range(-1.0, 1.0);
        }
    }
    let (mut cp, mut cy) = (vec![0.0; sir::NP], vec![0.0; sir::NS]);
    let mut out = vec![0.0; sir::NS];
    let mut sink = 0.0;

    let mut fwd = vec![];
    let mut hand = vec![];
    let mut enz = vec![];
    // warm-up (also takes first-run scanning outside the timing)
    for _ in 0..2 {
        for k in 0..POOL * 100 {
            let j = k % POOL;
            cp.fill(0.0);
            cy.fill(0.0);
            sir::vjp_hand(ts[j], &ps[j], &ys[j], &cts[j], &mut cp, &mut cy, &net);
            cp.fill(0.0);
            cy.fill(0.0);
            sir::vjp_enzyme(ts[j], &ps[j], &ys[j], &cts[j], &mut cp, &mut cy, &net, &mut ws);
            sir::rhs(ts[j], &ps[j], &ys[j], &mut out, &net.idx, &net.dat);
            sink += cp[0] + out[0];
        }
    }
    for _ in 0..REPEATS {
        let t0 = Instant::now();
        for k in 0..CALLS {
            let j = k % POOL;
            sir::rhs(black_box(ts[j]), &ps[j], &ys[j], &mut out, &net.idx, &net.dat);
            sink += black_box(out[0]);
        }
        fwd.push(t0.elapsed().as_nanos() as f64 / CALLS as f64);

        let t0 = Instant::now();
        for k in 0..CALLS {
            let j = k % POOL;
            cp.fill(0.0);
            cy.fill(0.0);
            sir::vjp_hand(black_box(ts[j]), &ps[j], &ys[j], &cts[j], &mut cp, &mut cy, &net);
            sink += black_box(cp[0] + cy[0]);
        }
        hand.push(t0.elapsed().as_nanos() as f64 / CALLS as f64);

        let t0 = Instant::now();
        for k in 0..CALLS {
            let j = k % POOL;
            cp.fill(0.0);
            cy.fill(0.0);
            sir::vjp_enzyme(black_box(ts[j]), &ps[j], &ys[j], &cts[j], &mut cp, &mut cy, &net, &mut ws);
            sink += black_box(cp[0] + cy[0]);
        }
        enz.push(t0.elapsed().as_nanos() as f64 / CALLS as f64);
    }
    println!("P-a SIR rhs: {} states, {} params, {} edges; {CALLS} calls x {REPEATS} repeats", sir::NS, sir::NP, sir::E);
    let f = summarise("forward rhs", fwd);
    let h = summarise("VJP hand-written", hand);
    let e = summarise("VJP Enzyme", enz);
    println!("ratios: hand/forward {:.2}, enzyme/forward {:.2}, enzyme/hand {:.2}", h / f, e / f, e / h);
    if sink.is_nan() {
        println!("(sink NaN)");
    }
}
