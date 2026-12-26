"""The verdict of a comparison from the verdict table of the rule configuration
(`experiments/report_config.py`): generic, with no question in it and no verdict word.

A table is a sequence of rows {"when": {condition: value}, "verdict": word}, read first to last;
the first row whose every condition holds gives the verdict. The conditions are on the
quantities the report computes for a comparison, and nothing else:

- `superiority`: the Holm-adjusted superiority p-value is at most 0.05 (bool);
- `direction`: the sign of D = mean(a) − mean(b) (between the families, the EBT minus the
  autoregressive model), "positive", "negative" or "zero" (str);
- `beyond_minimum_effect`: |D| is at least the minimum effect (bool);
- `equivalence`: the Holm-adjusted equivalence (TOST) p-value is at most 0.05 (bool).

A condition whose quantity is undefined (a comparison with too few seeds, a minimum effect that
is open) holds for no value, so a row needing it does not match. A row with no condition always
matches. No matching row gives None.
"""

from collections.abc import Mapping, Sequence

CONDITIONS = {
    "superiority": bool,
    "direction": str,
    "beyond_minimum_effect": bool,
    "equivalence": bool,
}
DIRECTIONS = ("positive", "negative", "zero")


def check_table(table: Sequence[Mapping]) -> None:
    """ValueError for a row without exactly the keys "when" and "verdict", a verdict that is not
    a non-empty string, an unknown condition, or a condition value of the wrong type."""
    for index, row in enumerate(table):
        if set(row) != {"when", "verdict"}:
            raise ValueError(f"verdict row {index} has the keys {sorted(row)}, not when, verdict")
        if not isinstance(row["verdict"], str) or not row["verdict"]:
            raise ValueError(f"verdict row {index} has no verdict word")
        for name, value in row["when"].items():
            if name not in CONDITIONS:
                raise ValueError(f"verdict row {index}: no condition {name!r}; {list(CONDITIONS)}")
            if type(value) is not CONDITIONS[name]:
                raise ValueError(f"verdict row {index}: {name} takes a {CONDITIONS[name].__name__}")
            if name == "direction" and value not in DIRECTIONS:
                raise ValueError(f"verdict row {index}: direction is one of {DIRECTIONS}")


def verdict(table: Sequence[Mapping], quantities: Mapping[str, object]) -> str | None:
    """The verdict of the first row of `table` whose conditions all equal `quantities` (the
    computed value of every condition of `CONDITIONS`, None where undefined); None if no row
    matches. ValueError for quantities that are not exactly those of `CONDITIONS`."""
    check_table(table)
    if set(quantities) != set(CONDITIONS):
        raise ValueError(f"the quantities are {sorted(quantities)}, not {sorted(CONDITIONS)}")
    for row in table:
        if all(quantities[name] == value for name, value in row["when"].items()):
            return row["verdict"]
    return None
