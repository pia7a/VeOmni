# EP16 Two-Node Expert Swap p1 Commit A/B

Both runs use two nodes, 16 NPUs, EP16, mbs4, gbs64, max sequence length
4096, layer-mode expert swap p1, token dedup, and no redundant slots. Steps
3-4 on all ranks provide 32 rank-step samples per version.

| Version | E2E (s) | Exclusive all-to-all (s) | Expert compute (s) | Expert swap (s) | Other (s) |
|---|---:|---:|---:|---:|---:|
| `23b77f1` | 14.799 | 3.386 | 0.890 | 0.728 | 9.794 |
| current | 20.022 | 5.926 | 0.890 | 0.772 | 12.434 |

`23b77f1` is 1.353x faster end to end than the current code. The current
regression is 5.223 s per step: 2.540 s comes from exclusive all-to-all, only
0.043 s comes from expert swap, and about 2.639 s comes from other paths.
This points to a communication/routing and non-swap regression rather than an
expert-weight exchange regression.

The `23b77f1` loss sequence is 1.48, 1.18, 0.96, and 0.92. The current loss
sequence is 1.48, 1.17, 0.98, and 0.92.
