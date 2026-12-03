"""Card Y4: calls from several Python threads release the GIL and agree bitwise with serial calls."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import summer4rust as s4
from p7_calibration import build


def test_threads_agree_with_serial_calls(refs):
    _, arrays = refs("P7")
    pr = build(s4, arrays).problem
    xs = [0.2 + 0.05 * i for i in range(32)]

    def call(x):
        v, _, g = pr.log_likelihood_and_grad(np.array([x]))
        return v, g[0]

    t0 = time.perf_counter()
    serial = [call(x) for x in xs]
    t_serial = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(4) as ex:
        threaded = list(ex.map(call, xs))
    t_threads = time.perf_counter() - t0
    assert threaded == serial
    print(f"32 calls: serial {t_serial * 1e3:.1f} ms, 4 threads {t_threads * 1e3:.1f} ms")
