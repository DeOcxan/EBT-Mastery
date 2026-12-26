"""The samplers of the v1.1 text families (method.md sections 25.1 and 25.2), apart from the
family adapters of `tasks/families.py`: only the evaluation stages (`text8_eval`) and the pilot
(`text8_pilot`) import this module, so the code fingerprint of the training (`text8_lm`) does not
cover the sampling, the key-value caches or best-of-N.

`SAMPLING[family].sampler(built, context)` is the family's sampler in its best exact
implementation (design.md section 4.9, item 16). Its `own_score` is the family's only own score
(item 13): the negative log-likelihood from the generation for the autoregressive model, the
final-step energy for the EBT (`inference/sampling.py`).
"""

from abc import ABC, abstractmethod

from equipoise.config import Family
from equipoise.inference.sampling import AutoregressiveSampler, EBTSampler, Sampler
from equipoise.tasks.families import Built, initial_fn


class SamplingAdapter(ABC):
    """The sampler of one built family."""

    family: Family

    @abstractmethod
    def sampler(self, built: Built, context: int) -> Sampler:
        """The family's sampler for sequences within `context` characters."""


class AutoregressiveSampling(SamplingAdapter):
    family = Family.AUTOREGRESSIVE

    def sampler(self, built: Built, context: int) -> Sampler:
        return AutoregressiveSampler(built.model, context, cache=True)


class EBTSampling(SamplingAdapter):
    family = Family.EBT

    def sampler(self, built: Built, context: int) -> Sampler:
        config = built.config
        return EBTSampler(
            built.model, built.loop, initial_fn(config.model.vocabulary), config.inference, context
        )


SAMPLING: dict[Family, SamplingAdapter] = {
    Family.AUTOREGRESSIVE: AutoregressiveSampling(),
    Family.EBT: EBTSampling(),
}
"""The sampling adapter of every v1.1 family."""
