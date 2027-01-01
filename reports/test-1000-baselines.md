Split: **test**, users: **1000**, model: **none**, new API cost: **$0**.

| System | Recall@10 | NDCG@10 | Tail recall@10 | NDCG gain vs popularity | Distinct games | Failures |
|---|---|---|---|---|---|---|
| popularity | 0.244 [0.226, 0.265] | 0.175 [0.161, 0.191] | 0.000 [0.000, 0.000] | n/a | 16 | 0 |
| content | 0.042 [0.033, 0.051] | 0.029 [0.022, 0.036] | 0.042 [0.029, 0.056] | -0.147 [-0.164, -0.130] * | 2095 | 0 |
| collaborative | 0.215 [0.197, 0.234] | 0.157 [0.142, 0.172] | 0.028 [0.019, 0.039] | -0.019 [-0.029, -0.009] * | 1542 | 0 |
| hybrid | 0.254 [0.234, 0.274] | 0.176 [0.162, 0.192] | 0.014 [0.008, 0.021] | +0.001 [-0.008, +0.010] | 232 | 0 |
| hybrid_discovery | 0.152 [0.136, 0.169] | 0.095 [0.084, 0.107] | 0.063 [0.048, 0.079] | -0.080 [-0.096, -0.066] * | 1356 | 0 |

Brackets show 95% bootstrap confidence intervals. An asterisk marks a paired difference whose interval excludes zero, without correction for multiple comparisons. Tail recall counts only hidden games outside the 50 most liked in training data.
