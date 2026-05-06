# Reviewer Gate Prompt

Review the generated ASTROLABE-style artifacts. Focus on claim discipline.

Checklist:

- Does each task card tie the horizon to a concrete real-world action?
- Does each task card include a `human_confirmation` gate with confirmed
  status, human reviewer role, confirmation date, and locked config hash?
- Are metric-view disagreements shown as findings rather than treated as noise?
- Are normalization regimes named wherever scores are compared?
- Is loss sensitivity evaluated with the backbone fixed?
- Are simple baselines included in every task where a ranking claim is made?
- Are modern-model statements bounded to the actual modern models run?
- Does the final report avoid implying external utility validation when the
  evidence is only an internal construct check?

Return required fixes as a short list with file paths and exact sections.
