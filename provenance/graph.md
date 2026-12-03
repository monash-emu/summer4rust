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
  C_eefbb28f260f(("eefbb28 Add the summer4-taxonomy crate (lane 1c)"))
  C_60d7d61eebe4(("60d7d61 WIP card M1: actualize (not yet compiled)"))
  C_b78c78b7b51c(("b78c78b Start summer4rust: research reports, plan and scaffold"))
  C_5631f666a0fb(("5631f66 Add the summer4-solve crate (lane 1a)"))
  C_65989a05c662(("65989a0 Card E2: registry of named Rust functions and smooth-first conditions"))
  C_187e00fd21b0(("187e00f Add specs for taxonomy, expressions and tapes; record D1-D3 decisions"))
  C_91a047fb9856(("91a047f List the phase-2 spec's break candidates in open decisions"))
  C_4fadd4bca01e(("4fadd4b Spec smooth-first conditions and the Hermite interpolator factory"))
  C_5b25da11dd44(("5b25da1 Exclude target.noindex at any depth when syncing to the laptop"))
  C_124f4bbe81a6(("124f4bb Add the Enzyme probe and an enzyme pixi environment (lane 1d)"))
  C_2e3a773e071b(("2e3a773 WIP card E1: summer4-expr core (not yet compiled)"))
  C_3e2dd206f262(("3e2dd20 Card E1: compile fixes, clippy and formatting"))
  C_600e55961546(("600e559 Card H1: Hermite interpolator factory, rules and tape instructions"))
  C_ce6db0acfb9c(("ce6db0a Card T1: tape core (all instructions, forward and VJP)"))
  C_33103711fe82(("3310371 Card M2: lowering to run and step tapes; CompiledModel and Prepared"))
  C_a5acc4715fca(("a5acc47 Add the parity reference pipeline (lane 1b)"))
  C_c06759060f19(("c067590 Card M4: lower FOI, mixing, interpolation and Hermite; wire the initial population"))
  C_4a0693d198a4(("4a0693d Integrate cards E1, T1 and M1: workspace compiles, L0 parity passes"))
  C_9e7780d2dc89(("9e7780d Card M3: initial population (host plan, InitY0 program, y0 gradient)"))
  C_262dde168dff(("262dde1 Ignore agent worktrees under .claude/"))
  C_dfee26bfe646(("dfee26b Record D3: hard where_ included, smooth Hermite conditions by default"))
  C_f8bc66e1aeb8(("f8bc66e Add D14: jump times for C0 and step breakpoints in native models"))
  C_4fdce3ced25d(("4fdce3c Regenerate Cargo.lock for the merged workspace"))
  C_27ec5fb86404(("27ec5fb Update the provenance graph (lanes 1a-1d, specs, card E1)"))
  C_8b32e06853ce(("8b32e06 Record phase 1 results and drop the export-loader card"))
  C_dbe819925151(("dbe8199 Let test and build tasks narrow with -p"))
  C_ac669f08cb42(("ac669f0 Fall back to the local devq queue when the build laptop is offline"))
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
  A_a0fd8194 -.-> C_eefbb28f260f
  A_a3064cfa -.-> C_60d7d61eebe4
  A_a471ad51 -.-> C_b78c78b7b51c
  A_a4a79714 -.-> C_5631f666a0fb
  A_a4abf8cd -.-> C_65989a05c662
  A_a4f6f6bb -.-> C_187e00fd21b0
  A_a4f6f6bb -.-> C_91a047fb9856
  A_a4f6f6bb -.-> C_4fadd4bca01e
  A_a50ed4bd -.-> C_5b25da11dd44
  A_a50ed4bd -.-> C_124f4bbe81a6
  A_a56817b8 -.-> C_b78c78b7b51c
  A_a5b53da3 -.-> C_2e3a773e071b
  A_a5b53da3 -.-> C_3e2dd206f262
  A_a5c3f32f -.-> C_600e55961546
  A_a627997a -.-> C_187e00fd21b0
  A_a7ded060 -.-> C_ce6db0acfb9c
  A_a811d43c -.-> C_b78c78b7b51c
  A_a8e23db7 -.-> C_b78c78b7b51c
  A_abb9f6bc -.-> C_33103711fe82
  A_ac262443 -.-> C_a5acc4715fca
  A_ac450736 -.-> C_c06759060f19
  A_ad4d57f9 -.-> C_4a0693d198a4
  A_af5ec295 -.-> C_9e7780d2dc89
  A_af8a99f8 -.-> C_b78c78b7b51c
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
