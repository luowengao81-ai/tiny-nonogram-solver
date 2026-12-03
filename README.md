# tiny-nonogram-solver

A deterministic Node.js nonogram solver for the make.fun bounty "Build the best nonogram solver" (nonogram-solver-01-run-20261202).

## Method
- Exact line solving (placement DP, forward/backward tables) iterated to a fixed point.
- Iterated loopy belief propagation: per-line counting DP gives exact cell marginals; row/column messages iterated with damping.
- Greedy decimation: fix the most confident cells, propagate exactly, repeat.
- Portfolio: a second BP configuration runs on large puzzles the first leaves unsolved, producing alternative near-solutions.
- Endgame exact repair: when a completed grid breaks only a few lines, the broken rows and columns are re-solved exactly as a small subproblem with everything else frozen.
- Small puzzles fall back to DFS with propagation. All budgets are counted work, never the wall clock, so two runs write byte-identical outputs.

## Local results (kit scorer)
- Practice set: 900,000 (9/10 solved, 22.7 s)
- Four fresh generated draws: 900,000 / 800,000 / 1,000,000 / 900,000
- House baseline (line-guess 1.0.0): 200,000

## Run
`MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts`
