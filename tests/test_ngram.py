"""The character n-gram model with interpolated Kneser-Ney smoothing (method.md section 26.2)."""

from fractions import Fraction

import numpy as np
import pytest

from equipoise.metrics.ngram import build_ngram, choose_order


def test_a_bigram_model_by_hand():
    """Text "a a b a b" over {a, b, c} (0, 1, 2), order 2.

    Bigrams: aa 1, ab 2, ba 1, so D_2 = n1 / (n1 + 2 n2) = 2 / 4. Unigram continuation counts:
    a follows {a, b} (2), b follows {a} (1), so D_1 = 1 / 3, total 3, two distinct.
    p_1(a) = (2 - 1/3) / 3 + (1/3) · 2/3 · 1/3 = 17/27, p_1(b) = 8/27, p_1(c) = 2/27.
    Context a: total 3, two distinct: p(a|a) = 0.5/3 + 0.5 · 2/3 · 17/27 = 61/162,
    p(b|a) = 1.5/3 + (1/3) · 8/27 = 97/162, p(c|a) = (1/3) · 2/27 = 4/162.
    An unseen context (c) gives the unigram level.
    """
    model = build_ngram(np.array([0, 0, 1, 0, 1]), 2, 3)
    assert [level.discount for level in model.levels] == [1 / 3, 0.5]
    expected = {
        (0,): [Fraction(61, 162), Fraction(97, 162), Fraction(4, 162)],
        (2,): [Fraction(17, 27), Fraction(8, 27), Fraction(2, 27)],
        (-1,): [Fraction(17, 27), Fraction(8, 27), Fraction(2, 27)],
    }
    for history, values in expected.items():
        assert model.distribution(history).tolist() == pytest.approx(
            [float(v) for v in values], abs=1e-15
        )


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_probabilities_sum_to_1_over_the_27_symbols_for_every_context(order):
    rng = np.random.default_rng(0)
    text = rng.integers(0, 27, 3000)
    text[::4] = 0  # spaces, as in text8
    model = build_ngram(text, order, 27)
    histories = [[-1] * (order - 1)]
    histories += [list(text[i : i + order - 1]) for i in range(0, 2000, 37)]
    histories += [list(rng.integers(0, 27, order - 1)) for _ in range(50)]
    if order > 2:
        histories.append([-1] * (order - 2) + [5])
    for history in histories:
        p = model.distribution(history)
        assert p.shape == (27,) and (p > 0).all()
        assert p.sum() == pytest.approx(1.0, abs=1e-12)


def test_the_discount_is_0_exactly_where_an_order_has_no_singletons():
    """Sequences of stride 1, 2 and 4 modulo 27 give every character the predecessors j - 1,
    j - 2 and j - 4, at least 3 distinct, so the unigram level has n1 = n2 = 0 and D = 0 by the
    rule; the bigram level has singletons and keeps Equation (11). The uniform floor then gets
    weight 0, and the probabilities still sum to 1 over the 27 symbols for every context."""
    text = np.concatenate([(np.arange(54) * stride) % 27 for stride in (1, 2, 4)])
    model = build_ngram(text, 2, 27)
    unigram, bigram = model.levels
    assert (unigram.singletons, unigram.discount) == (False, 0.0)
    n1, n2 = int((bigram.counts == 1).sum()), int((bigram.counts == 2).sum())
    assert bigram.singletons and bigram.discount == n1 / (n1 + 2 * n2) > 0
    for history in ([-1], [0], [13], [26]):
        p = model.distribution(history)
        assert p.sum() == pytest.approx(1.0, abs=1e-12) and (p > 0).all()
    # Unigram level alone: p(w) = continuation count / total, without the uniform floor.
    continuation = np.bincount(unigram.keys, weights=unigram.counts, minlength=27)
    assert model.distribution([-1]) == pytest.approx(continuation / continuation.sum(), abs=1e-15)


def test_with_n1_0_and_n2_positive_equation_11_and_the_rule_agree():
    """Counts (2, 2, 3): Equation (11) gives 0 / (0 + 4) = 0, the value of the rule."""
    from equipoise.metrics.ngram import discount

    assert discount(np.array([2, 2, 3])) == 0.0
    assert discount(np.array([1, 2, 3])) == 1 / 3
    assert discount(np.array([3, 4])) == 0.0


def test_the_order_is_chosen_on_validation_data_among_the_given_orders():
    rng = np.random.default_rng(1)
    # A text whose next character is fixed by the two before it: order 3 predicts it.
    table = rng.integers(0, 5, (5, 5))
    text = list(rng.integers(0, 5, 2))
    for _ in range(4000):
        text.append(int(table[text[-2], text[-1]]) if rng.random() < 0.9 else int(rng.integers(5)))
    text = np.array(text)
    choice = choose_order(text[:3000], text[3000:], (1, 2, 3), 5)
    assert choice.order == 3 and choice.orders == (1, 2, 3)
    assert choice.validation_bpc[2] < choice.validation_bpc[1] < choice.validation_bpc[0]
    with pytest.raises(ValueError, match="no candidate"):
        choose_order(text, text, (), 5)


def test_the_memory_is_the_size_of_the_count_arrays():
    model = build_ngram(np.array([0, 0, 1, 0, 1]), 2, 3)
    level = model.levels[1]
    arrays = (level.keys, level.counts, level.contexts, level.totals, level.distinct)
    assert level.nbytes == sum(a.nbytes for a in arrays)
    assert model.nbytes == sum(lv.nbytes for lv in model.levels)
    assert all(a.dtype == np.int64 for a in arrays)


def test_codes_that_would_overflow_64_bits_are_refused():
    """27^13 < 2^63 ≤ 27^14."""
    from equipoise.metrics.ngram import codes

    assert len(codes(np.zeros(20, dtype=np.int64), 13, 27)) == 8
    with pytest.raises(ValueError, match="64 bits"):
        codes(np.zeros(20, dtype=np.int64), 14, 27)
