#!/usr/bin/env python
"""``rewrite_dates`` in ``halo/rewards/graders/matching.py``: a calendar date written out in any of the forms release
pages use reads as the ISO date a reference stores, and a name that is no real date is left alone."""

import pytest

from halo.rewards.graders.matching import rewrite_dates


@pytest.mark.parametrize(
    ("text", "rewritten"),
    [
        ("Released Aug 28, 2025", "Released 2025-08-28"),
        ("on Sept. 6th, 2022.", "on 2022-09-06."),
        ("Posted on 18 Oct 2018", "Posted on 2018-10-18"),
        ("December 6 2022 and 7 December 2022", "2022-12-06 and 2022-12-07"),
        ("Feb 30, 2024", "Feb 30, 2024"),
        ("version 3.12 in May", "version 3.12 in May"),
    ],
)
def test_rewrite_dates_writes_each_real_date_in_iso_form(text, rewritten):
    assert rewrite_dates(text) == rewritten


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
