import re
from pathlib import Path

import pytest

import riskchoice

FILES = Path(riskchoice.__file__).parent / "_report"


def names(file):
    """Names declared at the top level of a script, including ``const a = 1, b = 2``."""
    found = []
    for line in (FILES / file).read_text(encoding="utf-8").splitlines():
        if m := re.match(r"function (\w+)", line):
            found.append(m[1])
        elif re.match(r"(const|let) ", line):
            found += re.findall(r"(?:^(?:const|let)|,) (\w+)(?= =[^=>])", line)
    return found


@pytest.mark.parametrize("file", sorted(f.name for f in FILES.glob("*.js") if f.name != "base.js"))
def test_no_script_redeclares_a_shared_name(file):  # the browser would show a blank page
    shared = set(names("base.js")) | {"top", "window", "document", "location"}
    assert "exploreCharts" in shared
    assert not shared & set(names(file))
