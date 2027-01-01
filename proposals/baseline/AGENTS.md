# Agent Instructions

## Scope
These instructions apply only to the baseline proposal in `proposals/baseline/`. This is an experimental architecture, not the final project design.

## References
- `baseline.md`: research background and information extraction strategy.
- `SPEC.md`: requirements and evaluation targets.
- `DESIGN.md`: proposed architecture.
- `PLAN.md`: implementation and experiment sequence.

## Rules
- Prioritize accuracy, inference latency and model size.
- Keep components modular and configurable; preserve spatial and token-level features.
- Verify checkpoint availability, licensing, language coverage and tensor dimensions before implementation.
- Do not silently substitute models or change the architecture.
- Keep experiments reproducible; report measured results separately from estimates.
- Analyze errors before adding components.
- Do not modify unrelated proposals or introduce APIs, databases, deployment infrastructure or large VLMs.
- Do not treat this proposal as authorization to implement the entire project.
