//! Tsitouras 5(4) tableau and dense output, copied value for value from diffrax 0.7.2
//! (`_solver/tsit5.py`). The numbers are the f64 values diffrax evaluates (Python repr of the
//! NumPy arrays), so `B_ERR` carries the same rounding as diffrax's `b_sol - b_hat` differences.
#![allow(clippy::excessive_precision)]

/// Number of stages (the last is the FSAL stage, evaluated at `(t1, y1)`).
pub(crate) const STAGES: usize = 7;

/// Stage nodes `c_i` (`c_0 = 0`).
pub(crate) const C: [f64; STAGES] = [0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0];

/// Lower-triangular `a_ij`: row `i` uses its first `i` entries.
pub(crate) const A: [[f64; 6]; STAGES] = [
    [0.0; 6],
    [0.161, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-0.008480655492356989, 0.335480655492357, 0.0, 0.0, 0.0, 0.0],
    [
        2.8971530571054935,
        -6.359448489975075,
        4.3622954328695815,
        0.0,
        0.0,
        0.0,
    ],
    [
        5.325864828439257,
        -11.748883564062828,
        7.4955393428898365,
        -0.09249506636175525,
        0.0,
        0.0,
    ],
    [
        5.86145544294642,
        -12.92096931784711,
        8.159367898576159,
        -0.071584973281401,
        -0.028269050394068383,
        0.0,
    ],
    [
        0.09646076681806523,
        0.01,
        0.4798896504144996,
        1.379008574103742,
        -3.290069515436081,
        2.324710524099774,
    ],
];

/// Error-estimate weights (`b_sol - b_hat`), applied to the stage increments `k_i = h f_i`.
pub(crate) const B_ERR: [f64; STAGES] = [
    0.0017800110522257773,
    0.0008164344596567463,
    -0.007880878010261994,
    0.1447110071732629,
    -0.5823571654525552,
    0.45808210592918686,
    -0.015151515151515152,
];

/// Dense-output weights `b_i(theta)`, `theta = (t - t0) / (t1 - t0)`; the expression order follows
/// diffrax's `_Tsit5Interpolation.evaluate` so the rounding matches.
pub(crate) fn dense_weights(t: f64) -> [f64; STAGES] {
    let t2 = t * t;
    let b1 = -1.0530884977290216
        * t
        * (t - 1.3299890189751412)
        * (t2 - 1.4364028541716351 * t + 0.7139816917074209);
    let b2 = 0.1017 * t2 * (t2 - 2.1966568338249754 * t + 1.2949852507374631);
    let b3 = 2.490627285651252793 * t2 * (t2 - 2.38535645472061657 * t + 1.57803468208092486);
    let b4 = -16.54810288924490272 * (t - 1.21712927295533244) * (t - 0.61620406037800089) * t2;
    let b5 = 47.37952196281928122 * (t - 1.203071208372362603) * (t - 0.658047292653547382) * t2;
    let b6 = -34.87065786149660974 * (t - 1.2) * (t - 0.666666666666666667) * t2;
    let b7 = 2.5 * (t - 1.0) * (t - 0.6) * t2;
    [b1, b2, b3, b4, b5, b6, b7]
}
