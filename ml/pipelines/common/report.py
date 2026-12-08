"""Phase reports: one Markdown file per phase, one section per numbered step.

Every phase script builds a PhaseReport, calls .step(n) before each step's work,
adds tables / text / charts, then .save(). The same text is printed to the console.
Sections are written in step order, whatever order they run in (a feature has to be
engineered, step 23, before it can be selected, step 22).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

STEP_NAMES = {
    1: "Dataset Collection", 2: "Data Uploading", 3: "Data Loading", 4: "Data Inspection",
    5: "Data Understanding", 6: "Data Overview", 7: "Statistical Analysis", 8: "Missing Values Analysis",
    9: "Duplicate Detection", 10: "Outlier Detection", 11: "Data Visualization", 12: "Correlation Analysis",
    13: "Handle Missing Values", 14: "Remove Duplicates", 15: "Handle Outliers", 16: "Fix Data Types",
    17: "Correct Inconsistent Data", 18: "Remove Irrelevant Features", 19: "Categorical Encoding",
    20: "Feature Scaling", 21: "Feature Transformation", 22: "Feature Selection", 23: "Feature Engineering",
    24: "Class Imbalance Handling", 25: "Training Set", 26: "Validation Set", 27: "Testing Set",
    28: "Algorithm Selection", 29: "Model Initialization", 30: "Baseline Model", 31: "Model Training",
    32: "Prediction Generation", 33: "Loss Calculation", 34: "Optimization", 35: "Parameter Tuning",
    36: "Cross-Validation", 37: "Performance Evaluation", 38: "Classification Metrics",
    39: "Regression Metrics", 40: "Model Comparison", 41: "Hyperparameter Selection",
    42: "Grid Search / Random Search", 43: "Best Model Selection", 44: "Validation",
    45: "Load Best Model", 46: "Unseen Data Testing", 47: "Prediction Testing", 48: "Error Analysis",
    49: "Generalization Testing", 50: "Model Serialization", 51: "Preprocessing Pipeline Saving",
    52: "API Integration", 53: "Frontend Integration", 54: "Real-World Input Testing", 55: "Monitoring",
}
PHASE_NAMES = {
    1: "Data Collection & Loading", 2: "Exploratory Data Analysis (EDA)", 3: "Data Cleaning",
    4: "Data Preprocessing", 5: "Splitting the Dataset", 6: "Model Selection", 7: "Model Training",
    8: "Model Evaluation", 9: "Hyperparameter Tuning", 10: "Final Testing", 11: "Model Saving & Deployment",
}
NL = "\n"


def fmt_hp(hp: dict) -> str:
    """Hyperparameters as one line: 'max_depth=10, min_leaf=50'."""
    return ", ".join(f"{k}={v}" for k, v in hp.items())


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if v != v:  # NaN
            return "—"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        if abs(v) >= 1:
            return f"{v:,.3f}".rstrip("0").rstrip(".")
        return f"{v:.4f}".rstrip("0").rstrip(".") if v else "0"
    return "—" if v is None else str(v)


class PhaseReport:
    def __init__(self, dataset_dir: Path, phase: int, dataset_name: str, script: str, phases_label: str | None = None):
        self.dir = Path(dataset_dir)
        self.phase = phase
        self.script = script
        self.title = phases_label or f"Phase {phase}: {PHASE_NAMES[phase]}"
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        self.lines: list[str] = [f"# {dataset_name} · {self.title}", "",
                                 f"Script: [`{script}`](../{script}). Generated {stamp}.", ""]
        self.sections: list[tuple[float, list[str]]] = []
        print(NL + f"{dataset_name} · {self.title}".upper())

    def _cur(self) -> list[str]:
        return self.sections[-1][1] if self.sections else self.lines

    def _hl(self) -> str:
        return "###" if "Phases" in self.title else "##"

    def phase_header(self, phase: int, first_step: int):
        """For files that cover several phases: a heading placed just before `first_step`."""
        self.sections.append((first_step - 0.5, ["", f"## Phase {phase}: {PHASE_NAMES[phase]}", ""]))
        print(NL + f"=== Phase {phase}: {PHASE_NAMES[phase]} ===")

    def step(self, n: int, title: str | None = None, note: str | None = None):
        sec = ["", f"{self._hl()} Step {n} · {title or STEP_NAMES[n]}", ""]
        if note:
            sec += [f"*{note}*", ""]
        self.sections.append((n, sec))
        print(NL + f"--- Step {n} · {title or STEP_NAMES[n]} ---")

    def section(self, title: str, after_step: float = 999):
        """An unnumbered section (e.g. a summary) placed after `after_step`."""
        self.sections.append((after_step + 0.9, ["", f"{self._hl()} {title}", ""]))
        print(NL + f"--- {title} ---")

    def text(self, s: str):
        self._cur().extend([s, ""])
        print(s)

    def bullets(self, items):
        cur = self._cur()
        for it in items:
            cur.append(f"- {it}")
            print(f"  - {it}")
        cur.append("")

    def table(self, headers, rows, max_rows: int | None = None):
        rows = list(rows)
        shown = rows if max_rows is None else rows[:max_rows]
        cur = self._cur()
        cur.append("| " + " | ".join(str(h) for h in headers) + " |")
        cur.append("|" + "|".join("---" for _ in headers) + "|")
        for r in shown:
            cur.append("| " + " | ".join(_fmt(v).replace("|", "/") for v in r) + " |")
        if max_rows is not None and len(rows) > max_rows:
            cur.append("")
            cur.append(f"*{len(rows) - max_rows:,} more rows not shown.*")
        cur.append("")
        widths = [min(max([len(str(h))] + [len(_fmt(r[i])) for r in shown]), 28) for i, h in enumerate(headers)]
        print("  " + "  ".join(str(h)[:28].ljust(w) for h, w in zip(headers, widths)))
        for r in shown[:15]:
            print("  " + "  ".join(_fmt(v)[:28].ljust(w) for v, w in zip(r, widths)))
        if len(shown) > 15:
            print(f"  ... {len(shown) - 15} more")

    def kv(self, pairs):
        self.table(["Item", "Value"], [(k, v) for k, v in pairs])

    def image(self, rel_path: str, alt: str):
        self._cur().extend([f"![{alt}](../{rel_path})", ""])
        print(f"  [chart] {rel_path}")

    def code(self, s: str, lang: str = ""):
        self._cur().extend([f"```{lang}", s, "```", ""])

    def save(self, name: str) -> Path:
        body = list(self.lines)
        for _, sec in sorted(self.sections, key=lambda t: t[0]):  # stable: same step keeps run order
            body += sec
        out = self.dir / "reports" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(NL.join(body).rstrip() + NL, encoding="utf-8")
        print(NL + f"Report written: {out}")
        return out
