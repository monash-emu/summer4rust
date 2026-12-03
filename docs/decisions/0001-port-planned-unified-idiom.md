# 0001. Port summer4's planned unified idiom

- Status: accepted by the maintainers, 2026-12-03 (was open decision D1).
- Context: summer4 v0.3.0a6 has landed only part of the unified lazy idiom (stages are still
  `Literal["run", "step"]`; `OutputExpr` is still a second expression language). Its plan
  (`plans/unified-lazy-idiom.plan.md`, steps 36–38 and 43) makes rate expressions the only
  expression type, with stages `Run <: Step <: Post` checked by type.
- Decision: summer4rust implements the planned design: one expression type `Expr<S>` with sealed
  stage markers `Run`, `Step` and `Post`, post-stage nodes for outputs, and stage errors caught by
  rustc.
- Consequence: where summer4's eventual implementation differs from its plan, summer4rust follows
  summer4 and records the change here.
