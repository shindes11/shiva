import json
from typing import List, Dict, Any, Tuple
import math

def _coerce_input(json_data: Any) -> List[Dict[str, Any]]:
    """
    Accepts list[dict] or JSON string and returns list[dict] with required keys.
    Expected fields per row (case-sensitive):
      - datetime
      - machineid
      - part_name
      - x_bar
      - ucl
      - lcl
      - spon_mean_c (optional)
      - reference_value (optional)
    """
    if isinstance(json_data, str):
        data = json.loads(json_data)
    else:
        data = json_data
    if not isinstance(data, list):
        raise ValueError("Input must be a list of records or a JSON array string.")
    return data

def _compute_center_and_sigma(rows: List[Dict[str, Any]]) -> Tuple[float, float]:
    """
    Compute global center line (median of available center estimates) and sigma.
    Sigma is estimated from control limits if available; otherwise from IQR-based estimate.
    """
    center_candidates: List[float] = []
    sigmas: List[float] = []
    for r in rows:
        center_line = r.get("reference_value") or r.get("spon_mean_c") or r.get("x_bar")
        if center_line is not None:
            try:
                center_candidates.append(float(center_line))
            except Exception:
                pass
        ucl = r.get("ucl")
        lcl = r.get("lcl")
        try:
            if ucl is not None and lcl is not None:
                ucl_f = float(ucl)
                lcl_f = float(lcl)
                if ucl_f > lcl_f:
                    sigmas.append((ucl_f - lcl_f) / 6.0)
        except Exception:
            pass
    # Fallbacks
    if not center_candidates:
        raise ValueError("No center line candidates found in data.")
    center_candidates.sort()
    mid = len(center_candidates) // 2
    if len(center_candidates) % 2 == 0:
        center = (center_candidates[mid - 1] + center_candidates[mid]) / 2.0
    else:
        center = center_candidates[mid]
    sigma = sum(sigmas) / len(sigmas) if sigmas else 0.0
    # Reasonable fallback if sigma is zero or not provided
    if sigma <= 0.0:
        # Use robust MAD estimate if limits are missing
        vals = [float(r.get("x_bar")) for r in rows if r.get("x_bar") is not None]
        if len(vals) >= 6:
            vals_sorted = sorted(vals)
            mid2 = len(vals_sorted) // 2
            median = (vals_sorted[mid2 - 1] + vals_sorted[mid2]) / 2.0 if len(vals_sorted) % 2 == 0 else vals_sorted[mid2]
            mad = sorted([abs(v - median) for v in vals_sorted])[mid2]
            sigma = 1.4826 * mad if mad > 0 else (max(vals_sorted) - min(vals_sorted)) / 6.0
        else:
            sigma = 1e-6  # minimal non-zero to avoid division by zero
    return center, sigma

def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)

def _z_score(x: float, center: float, sigma: float) -> float:
    if sigma <= 0:
        return 0.0
    return (x - center) / sigma

def analyze_spc_rules(json_data: Any) -> Dict[str, Any]:
    """
    Analyze Nelson's 8 rules on inline QC inspection data.
    Input: list[dict] or JSON string with fields: datetime, machineid, part_name, x_bar, ucl, lcl,
           spon_mean_c, reference_value.
    Output: dict containing evaluations for all eight rules with occurrences.
    """
    rows = _coerce_input(json_data)
    if not rows:
        return {"error": "Empty data"}
    # Sort by datetime to ensure correct sequencing
    # Accept both epoch-like numbers and ISO strings
    def _key(r):
        return r.get("datetime")
    rows = sorted(rows, key=_key)
    center, sigma = _compute_center_and_sigma(rows)
    # Precompute z and side
    z_values: List[float] = []
    sides: List[int] = []
    for r in rows:
        x = float(r.get("x_bar"))
        z = _z_score(x, center, sigma)
        z_values.append(z)
        sides.append(_sign(z))
    n = len(rows)
    # Helper to collect occurrence dicts
    def occ(i: int, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
        base = {
            "index": i,
            "datetime": rows[i].get("datetime"),
            "machineid": rows[i].get("machineid"),
            "part_name": rows[i].get("part_name"),
            "value": rows[i].get("x_bar"),
            "z": round(z_values[i], 3),
        }
        if extra:
            base.update(extra)
        return base
    # Rule definitions
    results: Dict[int, Dict[str, Any]] = {}
    # Rule 1: One point more than 3σ from mean
    r1 = [occ(i, {"side": "above" if z_values[i] > 0 else "below"}) for i in range(n) if abs(z_values[i]) > 3.0]
    results[1] = {
        "rule": 1,
        "name": "One point beyond 3σ from center",
        "pattern": "Large shift from average (outlier)",
        "occurrences": r1,
    }
    # Rule 2: 9 points in a row on same side of mean
    r2 = []
    count = 0
    last_side = 0
    for i, s in enumerate(sides):
        if s == 0:
            count = 0
            last_side = 0
            continue
        if s == last_side:
            count += 1
        else:
            count = 1
            last_side = s
        if count >= 9:
            start = i - count + 1
            r2.append({"start_index": start, "end_index": i, "side": "above" if s > 0 else "below",
                       "start_datetime": rows[start].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[2] = {"rule": 2, "name": "Nine points on same side of center", "pattern": "Small shift from average", "occurrences": r2}
    # Rule 3: Six points in a row trending up or down (strictly increasing or decreasing)
    r3 = []
    inc = 1
    dec = 1
    for i in range(1, n):
        if rows[i].get("x_bar") is None or rows[i-1].get("x_bar") is None:
            inc = dec = 1
            continue
        if rows[i]["x_bar"] > rows[i-1]["x_bar"]:
            inc += 1
            dec = 1
        elif rows[i]["x_bar"] < rows[i-1]["x_bar"]:
            dec += 1
            inc = 1
        else:
            inc = dec = 1
        if inc >= 6:
            r3.append({"start_index": i - inc + 1, "end_index": i, "direction": "increasing",
                       "start_datetime": rows[i - inc + 1].get("datetime"), "end_datetime": rows[i].get("datetime")})
        if dec >= 6:
            r3.append({"start_index": i - dec + 1, "end_index": i, "direction": "decreasing",
                       "start_datetime": rows[i - dec + 1].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[3] = {"rule": 3, "name": "Six points trending", "pattern": "Trend", "occurrences": r3}
    # Rule 4: 14 points alternating up/down
    r4 = []
    alt_count = 1
    for i in range(2, n):
        diff1 = rows[i-1]["x_bar"] - rows[i-2]["x_bar"]
        diff2 = rows[i]["x_bar"] - rows[i-1]["x_bar"]
        if diff1 == 0 or diff2 == 0:
            alt_count = 1
            continue
        if diff1 * diff2 < 0:
            alt_count += 1
        else:
            alt_count = 2
        if alt_count >= 14:
            r4.append({"start_index": i - alt_count + 1, "end_index": i,
                       "start_datetime": rows[i - alt_count + 1].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[4] = {"rule": 4, "name": "Fourteen points alternating", "pattern": "Overcontrol", "occurrences": r4}
    # Rule 5: Two out of three consecutive points > 2σ on same side
    r5 = []
    for i in range(2, n):
        window = z_values[i-2:i+1]
        sides_w = [_sign(z) for z in window]
        above = [j for j,z in enumerate(window) if z > 2]
        below = [j for j,z in enumerate(window) if z < -2]
        if len(above) >= 2:
            r5.append({"start_index": i-2, "end_index": i, "side": "above",
                       "start_datetime": rows[i-2].get("datetime"), "end_datetime": rows[i].get("datetime")})
        if len(below) >= 2:
            r5.append({"start_index": i-2, "end_index": i, "side": "below",
                       "start_datetime": rows[i-2].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[5] = {"rule": 5, "name": "Two of three beyond 2σ on same side", "pattern": "Large shift from average", "occurrences": r5}
    # Rule 6: Four out of five consecutive points > 1σ on same side
    r6 = []
    for i in range(4, n):
        window = z_values[i-4:i+1]
        above = sum(1 for z in window if z > 1)
        below = sum(1 for z in window if z < -1)
        if above >= 4:
            r6.append({"start_index": i-4, "end_index": i, "side": "above",
                       "start_datetime": rows[i-4].get("datetime"), "end_datetime": rows[i].get("datetime")})
        if below >= 4:
            r6.append({"start_index": i-4, "end_index": i, "side": "below",
                       "start_datetime": rows[i-4].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[6] = {"rule": 6, "name": "Four of five beyond 1σ on same side", "pattern": "Small shift from average", "occurrences": r6}
    # Rule 7: Fifteen points in a row within 1σ from center (both sides allowed)
    r7 = []
    span = 15
    if n >= span:
        window_count = 0
        for i in range(n):
            if abs(z_values[i]) < 1:
                window_count += 1
            else:
                window_count = 0
            if window_count >= span:
                r7.append({"start_index": i - span + 1, "end_index": i,
                           "start_datetime": rows[i - span + 1].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[7] = {"rule": 7, "name": "Fifteen points within 1σ", "pattern": "Stratification", "occurrences": r7}
    # Rule 8: Eight points in a row outside 1σ (on both sides of center)
    r8 = []
    span8 = 8
    if n >= span8:
        for i in range(span8 - 1, n):
            window = z_values[i - span8 + 1:i + 1]
            if all(abs(z) > 1 for z in window):
                if any(z > 0 for z in window) and any(z < 0 for z in window):
                    r8.append({"start_index": i - span8 + 1, "end_index": i,
                               "start_datetime": rows[i - span8 + 1].get("datetime"), "end_datetime": rows[i].get("datetime")})
    results[8] = {"rule": 8, "name": "Eight points outside 1σ on both sides", "pattern": "Mixture", "occurrences": r8}
    severity_order = [1, 5, 6, 2, 3, 4, 8, 7]
    triggered = [r for r in severity_order if len(results[r]["occurrences"]) > 0]
    window = {"from": rows[0].get("datetime"), "to": rows[-1].get("datetime")}
    machine_ids = sorted({str(r.get("machineid")) for r in rows if r.get("machineid") is not None})
    parts = sorted({str(r.get("part_name")) for r in rows if r.get("part_name") is not None})
    probable_causes = {
        1: ["setup change", "measurement error", "operator mistake", "tool failure"],
        2: ["gradual setup drift", "material change", "process adjustment"],
        3: ["wear/temperature trend", "tooling degradation"],
        4: ["over-adjustment by operator", "alternating raw material"],
        5: ["major setup shift", "new operator/equipment"],
        6: ["minor systematic shift", "work instruction change"],
        7: ["stratification or measurement resolution issue"],
        8: ["mixture of different sources/processes"],
    }
    for r in results.values():
        r["probable_causes"] = probable_causes.get(r["rule"], [])
    return {
        "summary": {
            "samples": n,
            "machineids": machine_ids,
            "parts": parts,
            "window": window,
            "center_line": center,
            "sigma": sigma,
        },
        "rules": results,
        "triggered_rules": triggered,
    }














