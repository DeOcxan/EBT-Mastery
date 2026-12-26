"""Metrics of design.md section 5 (method.md section 26): likelihood, the character n-gram floor,
sample-quality divergences, compression ratio, calibration, diversity, memorization, self-scoring
selection, latency and peak memory. Layer 6: they may import inference/, never training/.

Every value of a metric is a required argument here, without a default, so that the protocol
gives it: the n-gram order of the divergence, the compressor and its level, the calibration bins
and how better candidates are judged (item 8 of design.md section 4.9, fixed 2026-11-29), and the
sample length and count (item 12, still open). Every metric returns a typed record whose fields
are always present (None when undefined).
"""
