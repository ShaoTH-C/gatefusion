import os
import re
import runpy

import pytest

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


@pytest.mark.parametrize("name", ["quickstart", "points_with_ids"])
def test_example(name, capsys):
    runpy.run_path(os.path.join(EXAMPLES, name + ".py"))
    first = capsys.readouterr().out.splitlines()[0]
    assert float(re.search(r"([\d.]+) m,", first)[1]) < 0.1
