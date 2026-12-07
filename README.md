# Rubik's Cube Solver

A deterministic 3x3x3 Rubik's Cube solver, written from scratch for the
make.fun competition "Build the best Rubik's Cube solver, 6 December 2026".

## How it works

The solver implements Herbert Kociemba's two-phase algorithm on a cubie model
(corner permutation + orientation, edge permutation + orientation):

- **Phase 1** searches for a sequence that takes the cube into the subgroup
  G1: every piece oriented, and the four middle-slice edges inside the middle
  slice.
- **Phase 2** solves within G1 using only moves that preserve it (quarter
  turns of U/D, half turns of every face).

Both phases are iterative-deepening depth-first search guided by pruning
tables. The pruning tables (orientation/slice coordinates for phase 1,
permutation coordinates for phase 2) are generated deterministically at run
time by breadth-first search, so the program ships no lookup data. The solver
enumerates many phase-1 solutions, solves each in phase 2, and keeps the
shortest total found inside a fixed per-cube node budget. That budget — not
the clock — bounds the work, so two runs on the same input write
byte-identical answers.

## Running it

```
node /bot/main.ts
```

It reads `/input/i001..i010/cube.txt` (or `$MAKEFUN_INPUT_DIR`) — one
54-letter facelet string per cube, Kociemba order, faces U R F D L B — and
writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) with the moves
for each cube, separated by whitespace, in the half-turn metric. No
dependencies, only Node built-ins; no network access.

## Practice result

On the kit's practice set the solver scores **663,744** (house baseline
two-phase 1.0.0 scores 585,405), with move counts 18–21 per cube, in about
8 seconds for the whole 10-cube set on this machine.

## License

MIT — see LICENSE.
