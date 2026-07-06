# Codex Project Instructions

## Core Research Principle

Do not keep turning every failure into reward-weight tuning.

Before changing reward weights, first check:

1. Target definition.
2. Boundary conditions.
3. Parameterization.
4. Physical mechanism.

If a constraint can be expressed as mechanism grammar or design parameterization, encode it there before adding a penalty term. Reward should mainly evaluate candidate quality; it should not carry all physical priors.

For this project, prefer interpretable magnetic-sheet mechanisms such as material/passive material/hole separation, panel/transition/hinge roles, planar magnetization when the target is 2D, and explicit magnetic field/torque diagnostics over ad hoc target-specific penalty weights.

When a target has straight segments with sharp bends, prefer an articulated panel-hinge grammar: panels are mostly passive/intact and hinges concentrate holes plus active magnetic torque. Do not solve circular-arc over-bending by first adding a curve-shape penalty.
