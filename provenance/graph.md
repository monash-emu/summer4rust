flowchart TD
  S_838f5492[["S-838f5492<br/>summer4rust kickoff: research and plan<br/>claude-opus-5-5 foreground"]]
  A_af8a99f8["A-af8a99f8<br/>Build provenance extraction tooling<br/>claude-sonnet-5-5 background"]
  A_a4f6f6bb["A-a4f6f6bb<br/>Opus spec: taxonomy, expr, tape<br/>claude-opus-5-5 background"]
  A_a627997a["A-a627997a<br/>Research: labelled arrays with AD<br/>claude-sonnet-5-5 background"]
  A_a0fd8194["A-a0fd8194<br/>Lane 1c: summer4-taxonomy crate<br/>claude-sonnet-5-5 worktree"]
  A_a50ed4bd["A-a50ed4bd<br/>Lane 1d: Enzyme probe<br/>claude-sonnet-5-5 worktree"]
  A_a5b53da3["A-a5b53da3<br/>Card E1: summer4-expr core<br/>claude-sonnet-5-5 worktree"]
  A_ad4d57f9["A-ad4d57f9<br/>Integrate E1+T1+M1: compile and fix<br/>claude-sonnet-5-5 worktree"]
  A_a4abf8cd["A-a4abf8cd<br/>Card E2: registry and conditions<br/>claude-sonnet-5-5 worktree"]
  A_a5c3f32f["A-a5c3f32f<br/>Card H1: Hermite interpolator<br/>claude-sonnet-5-5 worktree"]
  A_ac450736["A-ac450736<br/>Card M4: FOI, mixing, interp + M3 wiring<br/>claude-sonnet-5-5 worktree"]
  A_a91e0ae8["A-a91e0ae8<br/>Opus spec: outputs, likelihoods, Python<br/>claude-opus-5-5 background"]
  A_ab83a028["A-ab83a028<br/>Card C1: condition diagnostics<br/>claude-sonnet-5-5 worktree"]
  A_a0c1b5c5["A-a0c1b5c5<br/>Card X2: equivalence references<br/>claude-sonnet-5-5 worktree"]
  A_a305c652["A-a305c652<br/>Card Y1: Python bindings skeleton<br/>claude-sonnet-5-5 worktree"]
  A_a1beb96a["A-a1beb96a<br/>Card M5b: solve adapter and trajectories<br/>claude-sonnet-5-5 worktree"]
  A_acb838c4["A-acb838c4<br/>Card Y2: Python rates, flows, compile<br/>claude-sonnet-5-5 worktree"]
  A_a38766e7["A-a38766e7<br/>Card O4a: Expr<Post> and post tape<br/>claude-sonnet-5-5 worktree"]
  A_a272d058["A-a272d058<br/>Card O4b: Problem gradients, inference check<br/>claude-sonnet-5-5 worktree"]
  A_a3f16e75["A-a3f16e75<br/>Card Y3: Python run and outputs<br/>claude-sonnet-5-5 worktree"]
  A_a78c8acd["A-a78c8acd<br/>Opus spec: P9 age-16 random-walk case<br/>claude-opus-5-5 background"]
  A_a06aba61["A-a06aba61<br/>Card R9b: P9 L5, FD, inference<br/>claude-sonnet-5-5 worktree"]
  A_aa60c7a8["A-aa60c7a8<br/>Card X3c: diagnose P9 truth gradient<br/>claude-sonnet-5-5 worktree"]
  A_aa8c0d1f["A-aa8c0d1f<br/>Card P9P: tape profiling<br/>claude-sonnet-5-5 worktree"]
  A_a97c4b66["A-a97c4b66<br/>Card Y9: numpyro through summer4rust<br/>claude-sonnet-5-5 worktree"]
  A_afc306f8["A-afc306f8<br/>Card B9: P9 benchmarks<br/>claude-sonnet-5-5 worktree"]
  subgraph P_b0ee8aa9["parallel P-b0ee8aa9"]
    A_a56817b8["A-a56817b8<br/>summer4 architecture to Rust mapping<br/>claude-opus-5-5 background"]
    A_a8e23db7["A-a8e23db7<br/>Rust autodiff options research<br/>claude-sonnet-5-5 background"]
    A_a811d43c["A-a811d43c<br/>Rust ODE solvers and numerics research<br/>claude-sonnet-5-5 background"]
    A_a471ad51["A-a471ad51<br/>Python interop, pixi, calibration research<br/>claude-sonnet-5-5 background"]
  end
  subgraph P_eeb53446["parallel P-eeb53446"]
    A_a4a79714["A-a4a79714<br/>Lane 1a: summer4-solve crate<br/>claude-sonnet-5-5 worktree"]
    A_ac262443["A-ac262443<br/>Lane 1b: parity env and exporter<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_afc3c883["parallel P-afc3c883"]
    A_a3064cfa["A-a3064cfa<br/>Card M1: actualize flows<br/>claude-sonnet-5-5 worktree"]
    A_a7ded060["A-a7ded060<br/>Card T1: tape core<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_dc4849bc["parallel P-dc4849bc"]
    A_abb9f6bc["A-abb9f6bc<br/>Card M2: lowering and OdeSystem<br/>claude-sonnet-5-5 worktree"]
    A_af5ec295["A-af5ec295<br/>Card M3: initial population<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_8494d0c3["parallel P-8494d0c3"]
    A_ac16f25a["A-ac16f25a<br/>Card X1: exporter additions<br/>claude-sonnet-5-5 worktree"]
    A_a6e0cf3e["A-a6e0cf3e<br/>Card P0: summer4-parity crate<br/>claude-haiku-5-5 worktree"]
    A_aed5065f["A-aed5065f<br/>Card O1: Output type and post kernels<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_c647d8f5["parallel P-c647d8f5"]
    A_a63744b6["A-a63744b6<br/>Card M5a: save tape<br/>claude-sonnet-5-5 worktree"]
    A_ac71a894["A-ac71a894<br/>Card O2: likelihoods and special functions<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_5cb85b0a["parallel P-5cb85b0a"]
    A_ae756e15["A-ae756e15<br/>Card M6: end-to-end gradients<br/>claude-sonnet-5-5 worktree"]
    A_ad6954df["A-ad6954df<br/>Card O3: OutputSet, targets, Problem<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_780dd1e4["parallel P-780dd1e4"]
    A_a71567dc["A-a71567dc<br/>Card Y4: JAX/numpyro bridge<br/>claude-sonnet-5-5 worktree"]
    A_aa8d7a14["A-aa8d7a14<br/>Fix: grouped-capture output labels<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_917ab272["parallel P-917ab272"]
    A_ab046faf["A-ab046faf<br/>Card Y5: numpyro P7 end-to-end<br/>claude-sonnet-5-5 worktree"]
    A_aba20169["A-aba20169<br/>Card Y4b: Problem::vjp, numpyro path<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_f68bc06c["parallel P-f68bc06c"]
    A_a4fd8082["A-a4fd8082<br/>Card X3a: P9 summer4 references<br/>claude-sonnet-5-5 worktree"]
    A_af041e0e["A-af041e0e<br/>Card G1: Item node for array params<br/>claude-sonnet-5-5 worktree"]
    A_ae2e5a67["A-ae2e5a67<br/>Card G2: array sites and param mixing<br/>claude-sonnet-5-5 worktree"]
  end
  subgraph P_cc1f6118["parallel P-cc1f6118"]
    A_a8abf4a2["A-a8abf4a2<br/>Card X3b: P9 summer4 posteriors<br/>claude-sonnet-5-5 worktree"]
    A_a1695415["A-a1695415<br/>Card R9a: P9 Rust builders, L0-L4<br/>claude-sonnet-5-5 worktree"]
  end
  A_a945ef23["A-a945ef23<br/>placeholder<br/>claude-haiku-5-5 foreground"]
  C_87c5e48d95d9(("87c5e48 Card R9b: P9 likelihood, finite differences, inference and timing"))
  C_43fce714326f(("43fce71 Card X2: high-accuracy references for the decision-0005 equivalence measure"))
  C_eefbb28f260f(("eefbb28 Add the summer4-taxonomy crate (lane 1c)"))
  C_83aca681b999(("83aca68 Card R9a: P9 Rust builders and equivalence checks through L4"))
  C_c83a1584220b(("c83a158 Card M5b: solve adapter, run() and trajectory equivalence"))
  C_b31feb1563a8(("b31feb1 Card O4b: Problem log-likelihood gradients and the inference check"))
  C_9ea5cdbaa15b(("9ea5cdb Card Y1: summer4rust Python package skeleton and taxonomy bindings"))
  C_60d7d61eebe4(("60d7d61 WIP card M1: actualize (not yet compiled)"))
  C_082e9368e623(("082e936 Card O4a: post stage as Expr<Post>; OutputSet compiles to a post tape"))
  C_0cea508bf4c0(("0cea508 Card Y3: Python run, saves, outputs and frames"))
  C_b78c78b7b51c(("b78c78b Start summer4rust: research reports, plan and scaffold"))
  C_5631f666a0fb(("5631f66 Add the summer4-solve crate (lane 1a)"))
  C_65989a05c662(("65989a0 Card E2: registry of named Rust functions and smooth-first conditions"))
  C_187e00fd21b0(("187e00f Add specs for taxonomy, expressions and tapes; record D1-D3 decisions"))
  C_91a047fb9856(("91a047f List the phase-2 spec's break candidates in open decisions"))
  C_4fadd4bca01e(("4fadd4b Spec smooth-first conditions and the Hermite interpolator factory"))
  C_e5e3e77d0ff9(("e5e3e77 Card X3a: P9 summer4 references (linear and smooth random walk)"))
  C_9d32dde608b6(("9d32dde Record the summer4 rolling-output NaN gradient (N36)"))
  C_5b25da11dd44(("5b25da1 Exclude target.noindex at any depth when syncing to the laptop"))
  C_124f4bbe81a6(("124f4bb Add the Enzyme probe and an enzyme pixi environment (lane 1d)"))
  C_2e3a773e071b(("2e3a773 WIP card E1: summer4-expr core (not yet compiled)"))
  C_3e2dd206f262(("3e2dd20 Card E1: compile fixes, clippy and formatting"))
  C_600e55961546(("600e559 Card H1: Hermite interpolator factory, rules and tape instructions"))
  C_50dcb224cc09(("50dcb22 Card M5a: save plans and the save tape"))
  C_b9a0c1764519(("b9a0c17 Card P0: summer4-parity dev crate with the npz reader and ladder model builders"))
  C_2979243d0522(("2979243 Card Y4: BayesianModel and the JAX/numpyro bridge"))
  C_2551661d73b0(("2551661 Spec P9: SEIR x age(16), heterogeneous mixing, random-walk transmission"))
  C_ce6db0acfb9c(("ce6db0a Card T1: tape core (all instructions, forward and VJP)"))
  C_d60387bc6eea(("d60387b Card X3b: summer4 NUTS posteriors for P9 (linear and smooth)"))
  C_3114df752330(("3114df7 Card X3b: rerun the P9 posteriors at 600 warmup + 800 draws"))
  C_647ffc202aa1(("647ffc2 Spec phase 3: saves, outputs, likelihoods and Python bindings"))
  C_dae068322e09(("dae0683 Card Y9: NUTS through summer4rust for P9, and the calibration results"))
  C_12ed16a58548(("12ed16a Card X3c: correct the truth gradients (DirectAdjoint)"))
  C_e6b2022e2e0b(("e6b2022 Card P9P: tape-profile feature and the P9 instruction profile"))
  C_fcdfa6e77e00(("fcdfa6e Label grouped saves with their property's traits"))
  C_05e1efe63fc0(("05e1efe Card Y5: numpyro calibration of P7 through Rust matches summer4"))
  C_b9f2d7a73e02(("b9f2d7a Card C1: condition diagnostics, calibration gate and jump-time extraction"))
  C_4b5a902b7519(("4b5a902 Card Y4b: Problem::vjp, the numpyro-likelihood path and a one-solve bridge"))
  C_33103711fe82(("3310371 Card M2: lowering to run and step tapes; CompiledModel and Prepared"))
  C_38771d6f3ebf(("38771d6 Plan: step-time mismatch is XLA non-reproducibility; JAX betaln note for O2"))
  C_3029065367c6(("3029065 Card X1: gradient, special-function and posterior references"))
  C_a5acc4715fca(("a5acc47 Add the parity reference pipeline (lane 1b)"))
  C_c06759060f19(("c067590 Card M4: lower FOI, mixing, interpolation and Hermite; wire the initial population"))
  C_d7952b4a62b4(("d7952b4 Card O2: likelihood kernels and accurate special functions"))
  C_c7ec014eacbe(("c7ec014 Card Y2: Python rates, flows, initial population and compile"))
  C_4a0693d198a4(("4a0693d Integrate cards E1, T1 and M1: workspace compiles, L0 parity passes"))
  C_463f2964893c(("463f296 Card O3: OutputSet, targets and the forward Problem"))
  C_a2e99ea76677(("a2e99ea Card G2: tests for array-valued sites and parameter-valued mixing"))
  C_ba8054c0c0e0(("ba8054c Card M6: end-to-end gradients through the solver adjoint"))
  C_0b96ae291bae(("0b96ae2 Card O1: summer4-outputs Output type and post kernels (forward and VJP)"))
  C_1988c7cba3b0(("1988c7c Card G1: Item node for indexing array parameters"))
  C_9e7780d2dc89(("9e7780d Card M3: initial population (host plan, InitY0 program, y0 gradient)"))
  C_44ef78abc76f(("44ef78a B9: P9 benchmarks and state-count scaling (indicative)"))
  C_262dde168dff(("262dde1 Ignore agent worktrees under .claude/"))
  C_dfee26bfe646(("dfee26b Record D3: hard where_ included, smooth Hermite conditions by default"))
  C_f8bc66e1aeb8(("f8bc66e Add D14: jump times for C0 and step breakpoints in native models"))
  C_4fdce3ced25d(("4fdce3c Regenerate Cargo.lock for the merged workspace"))
  C_27ec5fb86404(("27ec5fb Update the provenance graph (lanes 1a-1d, specs, card E1)"))
  C_8b32e06853ce(("8b32e06 Record phase 1 results and drop the export-loader card"))
  C_dbe819925151(("dbe8199 Let test and build tasks narrow with -p"))
  C_ac669f08cb42(("ac669f0 Fall back to the local devq queue when the build laptop is offline"))
  C_4eb3852259f9(("4eb3852 Update provenance: graph, renders and session summary through card M4"))
  C_a2439e3839df(("a2439e3 Bindings spec: check the P7 truth within 4 posterior sds, not the 90% interval"))
  C_607ae52f4853(("607ae52 Replace exact parity with an equivalence measure (decision 0005)"))
  C_99903d22ab2c(("99903d2 Point the specs and plan at decision 0005 for acceptance"))
  C_3c1ca4802e49(("3c1ca48 Don't sync agent worktrees under .claude/ to the laptop"))
  C_0e71e5682f4d(("0e71e56 Give every checkout its own laptop build folder by default"))
  C_0f58f8077610(("0f58f80 Regenerate Cargo.lock after merging O1 and P0"))
  C_87f06723b8a2(("87f0672 Plan: list follow-ups found during implementation"))
  C_f7ce315515df(("f7ce315 Add polars, pandas and pyarrow to the py environment for frames"))
  C_8e5c9f9b6ace(("8e5c9f9 Lock polars, pandas and pyarrow in the py environments"))
  C_1ae50b5dce96(("1ae50b5 Plan: record the grouped-capture label bug found by the D18 check"))
  C_3d71a0f2c80d(("3d71a0f Plan: grouped-label bug fixed"))
  C_bb2a9e00539a(("bb2a9e0 Plan: follow-ups from Y4b and Y5"))
  C_bbf10722a039(("bbf1072 Provenance: graph, renders and session summary through the MVP"))
  C_352e8ce59a64(("352e8ce cargo fmt the Item tests"))
  C_5da5a1ddc5f6(("5da5a1d Decision 0005: gradient envelope for vector gradients"))
  C_d52194877e7e(("d521948 Parity checks: allow rolling-output warm-up rows; NaN-aware truth stats"))
  S_838f5492 --> A_af8a99f8
  S_838f5492 --> A_a4f6f6bb
  S_838f5492 --> A_a627997a
  S_838f5492 --> A_a0fd8194
  S_838f5492 --> A_a50ed4bd
  S_838f5492 --> A_a5b53da3
  S_838f5492 --> A_ad4d57f9
  S_838f5492 --> A_a4abf8cd
  S_838f5492 --> A_a5c3f32f
  S_838f5492 --> A_ac450736
  S_838f5492 --> A_a91e0ae8
  S_838f5492 --> A_ab83a028
  S_838f5492 --> A_a0c1b5c5
  A_a0c1b5c5 --> A_a945ef23
  S_838f5492 --> A_a305c652
  S_838f5492 --> A_a1beb96a
  S_838f5492 --> A_acb838c4
  S_838f5492 --> A_a38766e7
  S_838f5492 --> A_a272d058
  S_838f5492 --> A_a3f16e75
  S_838f5492 --> A_a78c8acd
  S_838f5492 --> A_a06aba61
  S_838f5492 --> A_aa60c7a8
  S_838f5492 --> A_aa8c0d1f
  S_838f5492 --> A_a97c4b66
  S_838f5492 --> A_afc306f8
  S_838f5492 --> A_a56817b8
  S_838f5492 --> A_a8e23db7
  S_838f5492 --> A_a811d43c
  S_838f5492 --> A_a471ad51
  S_838f5492 --> A_a4a79714
  S_838f5492 --> A_ac262443
  S_838f5492 --> A_a3064cfa
  S_838f5492 --> A_a7ded060
  S_838f5492 --> A_abb9f6bc
  S_838f5492 --> A_af5ec295
  S_838f5492 --> A_ac16f25a
  S_838f5492 --> A_a6e0cf3e
  S_838f5492 --> A_aed5065f
  S_838f5492 --> A_a63744b6
  S_838f5492 --> A_ac71a894
  S_838f5492 --> A_ae756e15
  S_838f5492 --> A_ad6954df
  S_838f5492 --> A_a71567dc
  S_838f5492 --> A_aa8d7a14
  S_838f5492 --> A_ab046faf
  S_838f5492 --> A_aba20169
  S_838f5492 --> A_a4fd8082
  S_838f5492 --> A_af041e0e
  S_838f5492 --> A_ae2e5a67
  S_838f5492 --> A_a8abf4a2
  S_838f5492 --> A_a1695415
  A_a06aba61 -.-> C_87c5e48d95d9
  A_a0c1b5c5 -.-> C_43fce714326f
  A_a0fd8194 -.-> C_eefbb28f260f
  A_a1695415 -.-> C_83aca681b999
  A_a1beb96a -.-> C_c83a1584220b
  A_a272d058 -.-> C_b31feb1563a8
  A_a305c652 -.-> C_9ea5cdbaa15b
  A_a3064cfa -.-> C_60d7d61eebe4
  A_a38766e7 -.-> C_082e9368e623
  A_a3f16e75 -.-> C_0cea508bf4c0
  A_a471ad51 -.-> C_b78c78b7b51c
  A_a4a79714 -.-> C_5631f666a0fb
  A_a4abf8cd -.-> C_65989a05c662
  A_a4f6f6bb -.-> C_187e00fd21b0
  A_a4f6f6bb -.-> C_91a047fb9856
  A_a4f6f6bb -.-> C_4fadd4bca01e
  A_a4fd8082 -.-> C_e5e3e77d0ff9
  A_a4fd8082 -.-> C_9d32dde608b6
  A_a50ed4bd -.-> C_5b25da11dd44
  A_a50ed4bd -.-> C_124f4bbe81a6
  A_a56817b8 -.-> C_b78c78b7b51c
  A_a5b53da3 -.-> C_2e3a773e071b
  A_a5b53da3 -.-> C_3e2dd206f262
  A_a5c3f32f -.-> C_600e55961546
  A_a627997a -.-> C_187e00fd21b0
  A_a63744b6 -.-> C_50dcb224cc09
  A_a6e0cf3e -.-> C_b9a0c1764519
  A_a71567dc -.-> C_2979243d0522
  A_a78c8acd -.-> C_2551661d73b0
  A_a7ded060 -.-> C_ce6db0acfb9c
  A_a811d43c -.-> C_b78c78b7b51c
  A_a8abf4a2 -.-> C_d60387bc6eea
  A_a8abf4a2 -.-> C_3114df752330
  A_a8e23db7 -.-> C_b78c78b7b51c
  A_a91e0ae8 -.-> C_647ffc202aa1
  A_a97c4b66 -.-> C_dae068322e09
  A_aa60c7a8 -.-> C_12ed16a58548
  A_aa8c0d1f -.-> C_e6b2022e2e0b
  A_aa8d7a14 -.-> C_fcdfa6e77e00
  A_ab046faf -.-> C_05e1efe63fc0
  A_ab83a028 -.-> C_b9f2d7a73e02
  A_aba20169 -.-> C_4b5a902b7519
  A_abb9f6bc -.-> C_33103711fe82
  A_ac16f25a -.-> C_38771d6f3ebf
  A_ac16f25a -.-> C_3029065367c6
  A_ac262443 -.-> C_a5acc4715fca
  A_ac450736 -.-> C_c06759060f19
  A_ac71a894 -.-> C_d7952b4a62b4
  A_acb838c4 -.-> C_c7ec014eacbe
  A_ad4d57f9 -.-> C_4a0693d198a4
  A_ad6954df -.-> C_463f2964893c
  A_ae2e5a67 -.-> C_a2e99ea76677
  A_ae756e15 -.-> C_ba8054c0c0e0
  A_aed5065f -.-> C_0b96ae291bae
  A_af041e0e -.-> C_1988c7cba3b0
  A_af5ec295 -.-> C_9e7780d2dc89
  A_af8a99f8 -.-> C_b78c78b7b51c
  A_afc306f8 -.-> C_44ef78abc76f
  S_838f5492 -.-> C_b78c78b7b51c
  S_838f5492 -.-> C_187e00fd21b0
  S_838f5492 -.-> C_262dde168dff
  S_838f5492 -.-> C_91a047fb9856
  S_838f5492 -.-> C_a5acc4715fca
  S_838f5492 -.-> C_dfee26bfe646
  S_838f5492 -.-> C_4fadd4bca01e
  S_838f5492 -.-> C_5b25da11dd44
  S_838f5492 -.-> C_f8bc66e1aeb8
  S_838f5492 -.-> C_eefbb28f260f
  S_838f5492 -.-> C_5631f666a0fb
  S_838f5492 -.-> C_4fdce3ced25d
  S_838f5492 -.-> C_124f4bbe81a6
  S_838f5492 -.-> C_27ec5fb86404
  S_838f5492 -.-> C_8b32e06853ce
  S_838f5492 -.-> C_2e3a773e071b
  S_838f5492 -.-> C_dbe819925151
  S_838f5492 -.-> C_60d7d61eebe4
  S_838f5492 -.-> C_3e2dd206f262
  S_838f5492 -.-> C_ce6db0acfb9c
  S_838f5492 -.-> C_ac669f08cb42
  S_838f5492 -.-> C_4a0693d198a4
  S_838f5492 -.-> C_65989a05c662
  S_838f5492 -.-> C_9e7780d2dc89
  S_838f5492 -.-> C_33103711fe82
  S_838f5492 -.-> C_600e55961546
  S_838f5492 -.-> C_c06759060f19
  S_838f5492 -.-> C_4eb3852259f9
  S_838f5492 -.-> C_647ffc202aa1
  S_838f5492 -.-> C_b9f2d7a73e02
  S_838f5492 -.-> C_a2439e3839df
  S_838f5492 -.-> C_38771d6f3ebf
  S_838f5492 -.-> C_607ae52f4853
  S_838f5492 -.-> C_3029065367c6
  S_838f5492 -.-> C_99903d22ab2c
  S_838f5492 -.-> C_3c1ca4802e49
  S_838f5492 -.-> C_0e71e5682f4d
  S_838f5492 -.-> C_0b96ae291bae
  S_838f5492 -.-> C_b9a0c1764519
  S_838f5492 -.-> C_0f58f8077610
  S_838f5492 -.-> C_43fce714326f
  S_838f5492 -.-> C_50dcb224cc09
  S_838f5492 -.-> C_d7952b4a62b4
  S_838f5492 -.-> C_c83a1584220b
  S_838f5492 -.-> C_9ea5cdbaa15b
  S_838f5492 -.-> C_ba8054c0c0e0
  S_838f5492 -.-> C_463f2964893c
  S_838f5492 -.-> C_082e9368e623
  S_838f5492 -.-> C_c7ec014eacbe
  S_838f5492 -.-> C_87f06723b8a2
  S_838f5492 -.-> C_0cea508bf4c0
  S_838f5492 -.-> C_f7ce315515df
  S_838f5492 -.-> C_8e5c9f9b6ace
  S_838f5492 -.-> C_1ae50b5dce96
  S_838f5492 -.-> C_b31feb1563a8
  S_838f5492 -.-> C_3d71a0f2c80d
  S_838f5492 -.-> C_fcdfa6e77e00
  S_838f5492 -.-> C_2979243d0522
  S_838f5492 -.-> C_05e1efe63fc0
  S_838f5492 -.-> C_4b5a902b7519
  S_838f5492 -.-> C_bb2a9e00539a
  S_838f5492 -.-> C_bbf10722a039
  S_838f5492 -.-> C_2551661d73b0
  S_838f5492 -.-> C_a2e99ea76677
  S_838f5492 -.-> C_e5e3e77d0ff9
  S_838f5492 -.-> C_9d32dde608b6
  S_838f5492 -.-> C_1988c7cba3b0
  S_838f5492 -.-> C_352e8ce59a64
  S_838f5492 -.-> C_83aca681b999
  S_838f5492 -.-> C_5da5a1ddc5f6
  S_838f5492 -.-> C_87c5e48d95d9
  S_838f5492 -.-> C_d60387bc6eea
  S_838f5492 -.-> C_12ed16a58548
  S_838f5492 -.-> C_3114df752330
  S_838f5492 -.-> C_d52194877e7e
  S_838f5492 -.-> C_e6b2022e2e0b
  S_838f5492 -.-> C_dae068322e09
  S_838f5492 -.-> C_44ef78abc76f
