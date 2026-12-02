# tiny-nonogram-solver

A deterministic Node.js nonogram solver for the make.fun bounty "Build the best nonogram solver" (nonogram-solver-01-run-20261202).

## Method
- Exact line solving (placement DP, forward/backward tables) iterated to a fixed point.
- Iterated loopy belief propagation: per-line counting DP gives exact cell marginals; row/column messages iterated with damping.
- Greedy decimation: fix the most confident cells, propagate exactly, repeat.
- Small puzzles fall back to DFS with propagation. All budgets are counted work, never the wall clock, so two runs write byte-identical outputs.

## Local results (kit scorer, practice set)
- Practice set: 900,000 (9/10 solved, 20.4 s)
- Two fresh generated draws: 900,000 and 800,000
- House baseline (line-guess 1.0.0): 200,000

## Run
`MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts`
