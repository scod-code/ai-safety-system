import xml.etree.ElementTree as ET
import os, json, re

results_dir = "results"
report_lines = []
summary = {
    "pipeline":      "lab9-advanced",
    "job":           os.environ.get("JOB_NAME", "lab9-advanced"),
    "build":         os.environ.get("BUILD_NUMBER", "0"),
    "host":          os.environ.get("JENKINS_URL", "http://jenkins-comp40771:8080"),
    "files_checked": [],
    "overall":       "SUCCESS",
}

xml_path = os.path.join(results_dir, "test_all.xml")

if os.path.exists(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for suite in root.iter("testsuite"):
        total   = int(suite.attrib.get("tests",    0))
        failed  = int(suite.attrib.get("failures", 0))
        errors  = int(suite.attrib.get("errors",   0))
        skipped = int(suite.attrib.get("skipped",  0))
        passed  = total - failed - errors - skipped
        report_lines += [
            f"Tests run  : {total}",
            f"Passed     : {passed}",
            f"Failed     : {failed}",
            f"Errors     : {errors}",
            "",
        ]

    # Determine per-file result
    src_results = {}
    for case in root.iter("testcase"):
        for tag in ("failure", "error"):
            elem = case.find(tag)
            if elem is not None and elem.text:
                for line in elem.text.splitlines():
                    if "src/" in line and ".py" in line:
                        m = re.search(r"src/([\w.]+\.py)", line)
                        if m:
                            fname = m.group(1)
                            src_results.setdefault(fname, []).append("FAIL")

    tracked = [
        "original_art11_sim.py",
        "improved_deepcoder_1_5b.py",
        "improved_qwen2_5_coder_1_5b.py",
    ]
    for fname in tracked:
        if fname in src_results:
            result = "FAIL"
            if fname != "original_art11_sim.py":
                summary["overall"] = "UNSTABLE"
            else:
                summary["overall"] = "FAILURE"
        else:
            result = "PASS"
        report_lines.append(f"{fname}: {result}")
        summary["files_checked"].append(fname)
else:
    report_lines.append("No XML results found.")
    summary["overall"] = "FAILURE"

summary["report_excerpt"] = " | ".join(report_lines[:6])

os.makedirs(results_dir, exist_ok=True)
with open(os.path.join(results_dir, "pipeline_report.txt"), "w") as f:
    f.write("\n".join(report_lines))
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\n".join(report_lines))
print("\nSummary written to results/summary.json")
