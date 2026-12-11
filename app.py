"""Local conference demo server for ICICF-2027 Paper ID 953.

Serves the interactive offline-capable web demo (`index.html`), real verified
experimental CSV outputs from `plot_data/` and safety audit tables via
`/api/demo-data`, and verified CGMacros food photographs via `/api/meal-image`.
"""

import argparse
import csv
import http.server
import json
import math
import os
import socketserver
import threading
import time
import urllib.parse
import webbrowser

PORT = 8000
SERVE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(SERVE_DIR, "plot_data")
MEALS_CSV = os.path.join(SERVE_DIR, "data", "meals_clean.csv")

_DEMO_CACHE = None
_MEAL_META = None


def _parse_scalar(val):
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "na"}:
        return None
    try:
        if any(c in s for c in (".", "e", "E")) and not s.startswith("CGMacros"):
            f = float(s)
            return None if (math.isnan(f) or math.isinf(f)) else f
        if s.lstrip("-").isdigit():
            return int(s)
    except ValueError:
        pass
    return val


def _read_csv_records(path, raw_strings_only=False):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if raw_strings_only:
                rows.append({k: v for k, v in row.items()})
            else:
                rows.append({k: _parse_scalar(v) for k, v in row.items()})
    return rows


def _load_meal_meta():
    global _MEAL_META
    if _MEAL_META is not None:
        return _MEAL_META
    meta = {}
    if os.path.exists(MEALS_CSV):
        with open(MEALS_CSV, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                mid = (row.get("meal_id") or "").strip()
                img_path = (row.get("image_path") or "").strip()
                if img_path and not os.path.isabs(img_path):
                    img_path = os.path.join(SERVE_DIR, img_path.lstrip("./\\"))
                meta[mid] = {
                    "meal_id": mid,
                    "meal_text": row.get("meal_text") or "",
                    "image_path": os.path.abspath(img_path) if img_path else "",
                    "timestamp": row.get("timestamp") or "",
                    "peak_glucose": _parse_scalar(row.get("peak_glucose")),
                    "mean_glucose": _parse_scalar(row.get("mean_glucose")),
                    "last_glucose": _parse_scalar(row.get("last_glucose")),
                }
    _MEAL_META = meta
    return _MEAL_META


def _build_demo_payload():
    global _DEMO_CACHE
    if _DEMO_CACHE is not None:
        return _DEMO_CACHE

    meal_meta = _load_meal_meta()
    audit_rows = _read_csv_records(os.path.join(PLOT_DIR, "generative_audit_v2_all.csv"))
    for r in audit_rows:
        m = meal_meta.get(str(r.get("meal_id") or ""), {})
        img_abs = m.get("image_path", "")
        r["has_image"] = bool(img_abs and os.path.exists(img_abs))
        r["meal_text"] = m.get("meal_text", "")
        r["timestamp"] = m.get("timestamp", "")

    blinded_inputs = {
        r.get("blind_id"): r
        for r in _read_csv_records(os.path.join(PLOT_DIR, "human_rating_sample_blinded_v2.csv"))
    }
    ai_safety_rows = _read_csv_records(
        os.path.join(SERVE_DIR, "ICICF2027_AI_Clinical_Safety_Assessment_30.csv")
    )
    for r in ai_safety_rows:
        src = blinded_inputs.get(r.get("blind_id"), {})
        r["final_output"] = src.get("final_output") or ""
        r["Clinician_Clinical_Safety_1to5"] = src.get("Clinician_Clinical_Safety_1to5")
        r["Clinician_Notes"] = src.get("Clinician_Notes")

    _DEMO_CACHE = {
        "paper": {
            "paper_id": 953,
            "conference": "ICICF-2027 (JAIN University, Bengaluru, Jan 21-23, 2027)",
            "title": (
                "Do Frozen Foundation Models and Small Generative Models Help? "
                "A Participant-Level Evaluation and Safety Audit for Photo-Based "
                "Postprandial Glucose Guidance"
            ),
            "dataset": "CGMacros (44 participants, 1,375 clean meals; 1,602 w/ 233 overlaps)",
            "github_url": "https://github.com/Mythili23Manivel/Multimodal-Glucose-prediction",
        },
        "audit_v2_all": audit_rows,
        "audit_v2_summary": _read_csv_records(
            os.path.join(PLOT_DIR, "generative_audit_v2_summary.csv")
        ),
        "pilot_150_summary": _read_csv_records(
            os.path.join(PLOT_DIR, "generative_objective_metrics.csv")
        ),
        "cv_results": _read_csv_records(
            os.path.join(PLOT_DIR, "all_cv_results_consolidated.csv")
        ),
        "pca_probes": _read_csv_records(
            os.path.join(PLOT_DIR, "req6_pca_linear_probe_results.csv")
        ),
        "paired_tests": _read_csv_records(
            os.path.join(PLOT_DIR, "req8_paired_multiple_testing.csv")
        ),
        "vlm_summary": _read_csv_records(
            os.path.join(PLOT_DIR, "req6_vlm_multifold_summary.csv")
        ),
        "personalization": _read_csv_records(
            os.path.join(PLOT_DIR, "req5_personalization_results.csv")
        ),
        "hypo_audit": _read_csv_records(
            os.path.join(PLOT_DIR, "req4_cond_b_hypo_audit.csv")
        ),
        "spike_operating_points": _read_csv_records(
            os.path.join(PLOT_DIR, "req7_spike_operating_points.csv")
        ),
        "iauc_results": _read_csv_records(
            os.path.join(PLOT_DIR, "req9_iauc_results.csv")
        ),
        "overlap_sensitivity": _read_csv_records(
            os.path.join(PLOT_DIR, "req9_overlap_sensitivity.csv")
        ),
        "ai_safety_table": _read_csv_records(
            os.path.join(SERVE_DIR, "ICICF2027_AI_Clinical_Safety_Table.csv")
        ),
        "ai_safety_30": ai_safety_rows,
        "final_results_summary": _read_csv_records(
            os.path.join(SERVE_DIR, "ICICF2027_Final_Results_Summary.csv")
        ),
    }
    return _DEMO_CACHE


class DemoHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class DemoHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=SERVE_DIR, **kwargs)

    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.path = "/index.html"
            return super().do_GET()

        if parsed.path == "/api/demo-data":
            try:
                payload = _build_demo_payload()
                return self._send_json(payload)
            except Exception as exc:
                return self._send_json({"error": str(exc)}, status=500)

        if parsed.path == "/api/meal-image":
            params = urllib.parse.parse_qs(parsed.query)
            meal_id = (params.get("meal_id") or [""])[0].strip()
            meta = _load_meal_meta().get(meal_id)
            if not meta or not meta.get("image_path"):
                self.send_error(404, "Meal image not found")
                return
            img_path = meta["image_path"]
            if os.path.commonpath([SERVE_DIR, img_path]) != SERVE_DIR or not os.path.isfile(img_path):
                self.send_error(403, "Invalid image path")
                return
            ext = os.path.splitext(img_path)[1].lower()
            ctype = "image/png" if ext == ".png" else "image/jpeg"
            with open(img_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(data)
            return

        return super().do_GET()


def main():
    parser = argparse.ArgumentParser(description="Run ICICF-2027 Paper 953 Live Demo")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    os.chdir(SERVE_DIR)
    _build_demo_payload()

    httpd = DemoHTTPServer(("127.0.0.1", args.port), DemoHandler)
    url = f"http://localhost:{args.port}/index.html"
    print("===========================================================")
    print(" ICICF-2027 Paper 953 Live Demo Server")
    print(f" URL: {url}")
    print(f" Directory: {SERVE_DIR}")
    print(" Press Ctrl+C in terminal to stop the server.")
    print("===========================================================", flush=True)

    if not args.no_browser and os.environ.get("NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server...")
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
