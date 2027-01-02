# M12: the metric parameters of item 8 (design.md section 4.9)

Written by `python -m tools.v11_budget metric-choice results/v1.1-stage1/2026-11-29 --max-hours 4`: 5000 rows of 256 characters, 3 of 3 repeats (seed 20261129), the reference random non-overlapping windows of the test split; mean ± standard deviation over the repeats.

## Jensen–Shannon divergence (bits) to the reference, by n

| rows | n = 3 | n = 4 | n = 5 | n = 6 | n = 7 | n = 8 | n = 9 |
|---|---|---|---|---|---|---|---|
| floor | 0.0035 ± 0.0000 | 0.0200 ± 0.0001 | 0.0641 ± 0.0003 | 0.1445 ± 0.0005 | 0.2502 ± 0.0008 | 0.3656 ± 0.0011 | 0.4807 ± 0.0011 |
| held-out | 0.0078 ± 0.0001 | 0.0323 ± 0.0000 | 0.0862 ± 0.0001 | 0.1745 ± 0.0005 | 0.2860 ± 0.0012 | 0.4046 ± 0.0016 | 0.5207 ± 0.0018 |
| markov-2 | 0.0074 ± 0.0001 | 0.1676 ± 0.0001 | 0.3922 ± 0.0003 | 0.6163 ± 0.0001 | 0.7905 ± 0.0003 | 0.8969 ± 0.0001 | 0.9541 ± 0.0002 |
| markov-3 | 0.0074 ± 0.0001 | 0.0310 ± 0.0001 | 0.1712 ± 0.0001 | 0.3588 ± 0.0002 | 0.5456 ± 0.0003 | 0.7013 ± 0.0006 | 0.8161 ± 0.0007 |
| markov-4 | 0.0075 ± 0.0003 | 0.0311 ± 0.0004 | 0.0844 ± 0.0006 | 0.2136 ± 0.0004 | 0.3736 ± 0.0001 | 0.5320 ± 0.0001 | 0.6710 ± 0.0003 |
| markov-5 | 0.0074 ± 0.0002 | 0.0311 ± 0.0003 | 0.0843 ± 0.0004 | 0.1726 ± 0.0006 | 0.3021 ± 0.0007 | 0.4443 ± 0.0006 | 0.5811 ± 0.0007 |
| separation (held-out − markov-5) / larger SD | 1.6484 | 3.6987 | 4.8418 | 3.3247 | −13.5676 | −25.2269 | −33.8000 |

## NCD (xz, LZMA2, level 9, dictionary 64 MiB) to the reference

| rows | NCD |
|---|---|
| floor | 0.9214 ± 0.0011 |
| held-out | 0.9372 ± 0.0008 |
| markov-2 | 0.9978 ± 0.0004 |
| markov-3 | 0.9914 ± 0.0006 |
| markov-4 | 0.9775 ± 0.0005 |
| markov-5 | 0.9639 ± 0.0007 |

## The judge's order: BPC on the whole validation split

| order | validation BPC | gain over the order below | model memory (MiB) | build (s) | BPC (s) |
|---|---|---|---|---|---|
| 2 | 3.4327 | undefined | 0.0 | 6.5 | 0.6 |
| 3 | 2.8646 | 0.5681 | 0.3 | 15.6 | 1.2 |
| 4 | 2.3026 | 0.5620 | 2.7 | 18.8 | 2.3 |
| 5 | 1.9206 | 0.3820 | 16.1 | 47.1 | 3.6 |
| 6 | 1.7290 | 0.1917 | 64.1 | 68.9 | 4.0 |
| 7 | 1.6405 | 0.0885 | 188.6 | 87.2 | 5.6 |
| 8 | 1.5931 | 0.0474 | 442.8 | 88.0 | 3.0 |
| 9 | 1.5671 | 0.0260 | 881.5 | 80.3 | 7.8 |
| 10 | 1.5556 | 0.0115 | 1555.0 | 122.0 | 10.5 |
| 11 | 1.5517 | 0.0039 | 2500.3 | 168.5 | 22.9 |

Chosen order (`best_order`): 11.

## The divergence floor's inputs (design.md section 4.5)

Over 10 of 10 disjoint draws of 5000 × 256, the n-gram divergence at n = 8 and the NCD. Rule (a): `model_gap`, the mean divergence of samples of the judge model (order 11) to the reference minus that of a disjoint set of test windows; rule (b): `held_out_sd`, the standard deviation of the latter; the floor, the larger of 10% of (a) and twice (b).

| metric | held-out divergence (mean ± SD) | model divergence (mean ± SD) | model_gap | held_out_sd | floor |
|---|---|---|---|---|---|
| ngram_divergence | 0.3657 ± 0.0009 | 0.4039 ± 0.0010 | 0.0383 | 0.0009 | 0.0038 |
| ncd | 0.9212 ± 0.0010 | 0.9429 ± 0.0010 | 0.0218 | 0.0010 | 0.0022 |
