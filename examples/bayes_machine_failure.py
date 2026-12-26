"""Why is a machine producing bad parts? Synthetic data: every number is invented."""

import sys
from pathlib import Path

from riskchoice.bayes import Network


def build():
    net = Network()
    net.add("Maintenance", {"On time": 0.7, "Late": 0.3})
    net.add("Operator", {"Expert": 0.6, "New": 0.4})
    net.add("Material", {"Good": 0.85, "Poor": 0.15})
    net.add("Wear", {"On time": {"Low": 0.9, "High": 0.1}, "Late": {"Low": 0.45, "High": 0.55}}, "Maintenance")
    net.add("Vibration", {"Low": {"Normal": 0.95, "Strong": 0.05}, "High": {"Normal": 0.2, "Strong": 0.8}}, "Wear")
    net.add("Setup", {"Expert": {"Right": 0.96, "Wrong": 0.04}, "New": {"Right": 0.8, "Wrong": 0.2}}, "Operator")
    bad = {("Low", "Right", "Good"): 0.01, ("Low", "Right", "Poor"): 0.15, ("Low", "Wrong", "Good"): 0.3,
           ("Low", "Wrong", "Poor"): 0.5, ("High", "Right", "Good"): 0.35, ("High", "Right", "Poor"): 0.5,
           ("High", "Wrong", "Good"): 0.6, ("High", "Wrong", "Poor"): 0.8}
    net.add("Bad parts", {k: {"Few": 1 - p, "Many": p} for k, p in bad.items()}, ["Wear", "Setup", "Material"])
    return net


if __name__ == "__main__":
    net = build()
    print(net.probabilities("Wear", {"Bad parts": "Many"}))
    print(net.probabilities("Wear", {"Bad parts": "Many", "Vibration": "Strong"}))
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "bayes_machine_failure.html")
    print(net.report(out, title="Bad parts (synthetic example)", target="Wear", state="High",
                     evidence={"Bad parts": "Many"}, lang=sys.argv[2] if len(sys.argv) > 2 else "en"))
