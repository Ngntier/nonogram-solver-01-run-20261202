# nonogram-solver-01

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Ngntier/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Ngntier/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

An exact nonogram solver for the make.fun bounty "Build the best nonogram
solver". `main.ts` (Node 22, no dependencies) solves every puzzle of a set in
one run: exact line solving by forward/backward placement DP to a fixpoint,
then probing (each unknown cell tried both ways), then deterministic
depth-first search branching on the placements of the most constrained line.
Work is budgeted in deterministic line-solve counts, never by the wall clock,
so two runs on the same set produce byte-identical output.

Run: `node main.ts` with the set under `$MAKEFUN_INPUT_DIR` (default
`/input`); answers land in `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt`
(default `/output`).

---

<sub>Entered on [make.fun](https://make.fun/?ref=nelit-ganti&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
