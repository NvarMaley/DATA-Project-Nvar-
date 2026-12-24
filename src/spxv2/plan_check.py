"""Structural consistency of the research plan, independent of data and models."""
from collections import Counter
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(root=ROOT):
    def read(name):
        return (root / name).read_text(encoding="utf8")

    checklist = read("PROJECT_CHECKLIST.md")
    rows = re.findall(r"^- \[([ x])\] [*][*]([A-Z]+[0-9]+)(?: — G[123])?[*][*] (.+)$", checklist, re.M)
    tasks = {key: body for _, key, body in rows}
    decision = json.loads(read("config/comparisons.json"))
    require(decision["primary"] == "H4" and decision["months"] == 168, "Scope drift")
    require(decision["alpha"] == .95 and decision["trade_days"] == 1 and decision["fee_bps"] == 1, "Primary hedge")
    require(not decision["pilot"]["deadline_as_launch_gate"] and not decision["scope_reduction"], "Scope cut")
    require(not decision["reserved_frozen"] and not decision["test_access"], "Reserved outcomes closed")
    require(len(rows) == len(tasks) == 123, "Missing or repeated checklist task")
    plan = json.loads(read("config/stages.json"))
    phases = json.loads(read("config/phases.json"))
    scope = json.loads(read("config/scope.json"))
    rules = json.loads(read("config/acceptance.json"))
    require(set(scope["methods"]) == {"heston_scalar", "heston_optimized", "mlp"}
            and len(scope["methods"]) == 3, "Methods")
    require(scope["appendix"] + "_pinn" in plan, "PINN")
    require(not scope["market_test_open"], "Preparation expects a closed test")
    require(rules["market"]["contract_split_seed"] != rules["seeds"]["synthetic"], "Seed collision")
    require(len(rules["calibration"]["start_vectors"]) == 3, "Calibration starts")
    require(decision["methods"] == scope["methods"], "Methods disagree")
    require(decision["contrast"] == dict(candidate=scope["methods"][2],reference=scope["methods"][1]), "Wrong contrast")
    require(decision["replicates"] == rules["bootstrap"]["replicates"], "Bootstrap size")
    bounds = [rules["bounds"][key] for key in rules["parameter_order"]]
    for start in rules["calibration"]["start_vectors"]:
        require(len(start) == len(bounds) == 5 and all(lo < x < hi for x, (lo, hi) in zip(start, bounds)), "Start outside box")
    seeds = [rules["market"]["contract_split_seed"]]
    for value in rules["seeds"].values():
        seeds.extend(value if isinstance(value, list) else [value])
    require(len(seeds) == len(set(seeds)), "Repeated random seed")
    require(rules["status"] == "proposed", "Preparation settings must remain provisional")
    entries = re.findall(r"^\| ([A-Z]+[0-9]+) \| (\w+) \| ([^|]+) \| ([^|]+) \|$", read("docs/ACCEPTANCE.md"), re.M)
    contracts = {k: (step, test) for k, step, test, file in entries if file.strip() and test.strip()}
    require(len(entries) == len(tasks) and set(contracts) == set(tasks), "Acceptance register")
    require(len(plan) == 31, "Expected 31 single-stage notebooks")
    require(plan["03_forward"]["requires"] == ["02_quotes","04_settlement"], "Settlement before forward")
    require("04_settlement" not in plan["02_quotes"]["requires"], "Cyclic preprocessing")
    require(plan["05_iv"]["requires"] == ["03_forward"], "Carry required before IV")
    require(len(rows) - len(phases["transversal"]) == 101, "Ownership totals")
    require([k for k in read("config/stages.json").splitlines() if "ANN01_" in k], "Scientific appendix absent")
    assigned = list(phases["transversal"])
    for key in assigned:
        require(contracts[key][0] == "transversal", key)
    require(set(plan) == {p.stem for p in (root / "notebooks").glob("*.ipynb")}, "Notebook inventory")
    seen = set()
    for step, spec in plan.items():
        require(set(spec["requires"]) <= seen, step)
        seen.add(step)
        nb = json.loads(read("notebooks/" + step + ".ipynb"))
        first = "".join(nb["cells"][0]["source"])
        require(re.findall(r"[*][*]([A-Z]+[0-9]+)[*][*]", first) == spec["tasks"], step)
        for k in spec["tasks"]:
            owner, test = contracts[k]
            require(owner == step and "**" + k + "** " + tasks[k] in first and k + " • " + test in first, (step, k))
            assigned.append(k)
    require(Counter(assigned) == Counter(tasks.keys()), "Incomplete or duplicate assignment")
    freeze = phases["seal"]
    pre = phases["before_freeze"]
    reserved = phases["reserved"]
    require(pre + [freeze] + reserved[:2] + phases["after_evaluation"] == list(plan), "Order")
    require(reserved[:2] == ["14_synthetic", "15_market"], "Test order")
    require(reserved[2:] == [n for n in pre if re.match(r"^(1[6789]|20|21|ANN)", n)], "Missing evaluation")
    ancestors = set()
    for stage in reversed(pre + [freeze]):
        if stage == freeze or stage in ancestors:
            ancestors.update(plan[stage]["requires"])
    require(ancestors == set(pre) and plan[freeze]["tasks"] == ["T01"], "Incomplete freeze")
    refs = re.findall(r"^[|] (BR\d+) [|]", read("docs/BRIEF.md"), re.M)
    links = re.findall(r"^- (BR\d+) → (.*)$", read("docs/CONTROLS.md"), re.M)
    expected = [f"BR{i:02d}" for i in range(1, 29)]
    require(refs == expected and [k for k, _ in links] == expected, "Brief mapping")
    brief_rows = {row.split('|')[1].strip(): set(row.split('|')[4].strip().split(', '))
                  for row in read('docs/BRIEF.md').splitlines() if row.startswith('| BR')}
    for key, group in links:
        ids = re.findall(r"[A-Z]+[0-9]+", group)
        require(ids and set(ids) <= set(tasks), key)
        require(brief_rows[key] == {contracts[item][0] for item in ids}, (key, "Brief owners"))
    for gate in ("G1", "G2", "G3"):
        require(any(line.startswith("| " + gate + " ") and "Closed" in line for line in checklist.splitlines()), gate)
    print(f"{len(tasks)} criteria, {len(assigned)-len(phases['transversal'])} notebook tasks, "
          f"{len(phases['transversal'])} cross-cutting checks, {len(refs)} brief entries.")


if __name__ == "__main__":
    verify()
