"""Playback reads sealed inputs and never calls a provider or overwrites reports."""

import pytest

from eval.models import kv_summary, tool_boundary_study as boundary


@pytest.mark.parametrize("split", ["dev", "blind"])
def test_frozen_tool_episodes_match_archive(split):
    boundary.regrade(split)


def test_prefill_measurements_reproduced_from_saved_inputs():
    assert kv_summary.verify("sources") == kv_summary.verify("check")
