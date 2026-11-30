"""Rebuild all analysis tables and validate the frozen, measured paths without new paired trials."""
import json
from pipeline import ROOT,run
if __name__=="__main__":
    run(["analysis.py","primary","pilot","measured","budget"])
    run(["mechanisms.py","pilot","shop","extra"])
    run(["pilot_information.py"])
    run(["audit_forward.py"])
    run(["matched.py","analyze"])
    if (ROOT/"results/repeat_audit.json").exists() and json.loads((ROOT/"design/nomination.json").read_text())["nominated"]=="capacity":
        run(["verify_design.py"])
        run(["report.py"])
