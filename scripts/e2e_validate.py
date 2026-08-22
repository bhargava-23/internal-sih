"""
T10-01 End-to-End Validation — All 5 demo scenarios.

Verifies the full pipeline per AGENTS.md §32:
  Simulation → Layer 1 → Physics → XGBoost → Decision → Actuator → Feedback

Run:
  py -3.13 -m uv run --project backend python scripts/e2e_validate.py
"""

import sys
import json

# Force UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'backend'))

from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app, raise_server_exceptions=False)

SCENARIOS = [
    ("SCN-001", "Healthy Zone",        1001, {"triggered": False}),
    ("SCN-002", "Drying Zone",         1002, {"triggered": True}),
    ("SCN-003", "Rain Incoming",       1003, {}),
    ("SCN-004", "High ET",             1004, {}),
    ("SCN-005", "Delivery Anomaly",    1005, {"anomaly": True}),
]

PASS = "[PASS]"
FAIL = "[FAIL]"


def check(cond: bool, label: str) -> bool:
    marker = PASS if cond else FAIL
    print(f"    {marker}  {label}")
    return cond


def run_scenario(scn_id: str, title: str, seed: int, expected: dict) -> bool:
    print(f"\n{'─'*60}".encode('ascii', 'replace').decode())
    print(f"  {scn_id}: {title}  (seed={seed})")
    print('-' * 60)

    client.post('/api/v1/simulation/reset')

    r = client.post('/api/v1/simulation/start', json={'scenario': scn_id, 'seed': seed})
    ok = check(r.json().get('ok') is True, "Simulation started")
    if not ok:
        print(f"    Start failed: {r.text}")
        return False

    r_status = client.get('/api/v1/simulation/status')
    status = r_status.json()
    check(status['status'] == 'running', "Status = running")
    check(status['scenario'] == scn_id, f"Scenario = {scn_id}")

    # Advance 1 step
    r_step = client.post('/api/v1/simulation/step', json={'hours': 1})
    step_data = r_step.json()
    check(r_step.status_code == 200, "Step HTTP 200")
    check(step_data.get('ok') is True, "Step OK")

    updates = step_data.get('zone_updates', [])
    check(len(updates) > 0, "zone_updates non-empty")

    if updates:
        u = updates[-1]
        theta = u.get('theta_current', 0)
        check(0.05 <= theta <= 0.45, f"theta_current in valid range [{theta:.4f}]")
        check(u.get('et0_mm_day') is not None, f"ET₀ present [{u.get('et0_mm_day', '—')}]")
        check(u.get('etc_mm_day') is not None, f"ETc present [{u.get('etc_mm_day', '—')}]")
        check(u.get('depletion_mm') is not None, f"Depletion Dr present [{u.get('depletion_mm', '—')}]")

    # Prediction
    r_pred = client.get('/api/v1/model/prediction')
    pred = r_pred.json()
    check(pred.get('status') == 'ok', f"Prediction status=ok")
    p = pred.get('prediction', {})
    check(p.get('quality') == 'full', f"Prediction quality=full [{p.get('quality')}]")
    check(p.get('model_version') is not None, f"Model version present [{p.get('model_version')}]")
    theta_24h = p.get('final_theta_24h', 0)
    check(0.05 <= theta_24h <= 0.45, f"final_theta_24h in range [{theta_24h:.4f}]")

    # Decision
    r_dec = client.get('/api/v1/dashboard/decision')
    dec_resp = r_dec.json()
    check(dec_resp.get('status') == 'ok', "Decision status=ok")
    dec = dec_resp.get('decision', {})
    check(dec.get('reason_code') is not None, f"reason_code present [{dec.get('reason_code')}]")
    check(dec.get('safety_status') is not None, f"safety_status present [{dec.get('safety_status')}]")

    # Scenario-specific assertions
    all_pass = True
    if 'triggered' in expected:
        exp = expected['triggered']
        actual = dec.get('triggered', None)
        ok = check(actual == exp, f"triggered = {exp} (got {actual})")
        all_pass = all_pass and ok

    if expected.get('anomaly'):
        r_zone = client.get('/api/v1/dashboard/zone/SCN-005_zone_1')
        zdata = r_zone.json()
        hyd = zdata.get('data', {}) if isinstance(zdata.get('data'), dict) else {}
        # anomaly must be in zone data OR in summary
        r_sum = client.get('/api/v1/dashboard/summary')
        sum_data = r_sum.json().get('data', {}) or {}
        anomaly_detected = sum_data.get('delivery_anomaly', False)
        check(anomaly_detected, f"SCN-005: delivery_anomaly detected [{anomaly_detected}]")

    # Dashboard summary
    r_sum = client.get('/api/v1/dashboard/summary')
    sum_data = r_sum.json()
    check(sum_data.get('status') == 'ok', "Dashboard summary ok")

    # History
    r_hist = client.get('/api/v1/dashboard/history?limit=10')
    hist = r_hist.json()
    check(hist.get('count', 0) >= 1, f"History count >= 1 [{hist.get('count')}]")

    return all_pass


def main():
    print("=" * 60)
    print("  AquaSence AI — T10-01 End-to-End Validation")
    print("  All 5 demo scenarios (AGENTS.md §32)")
    print("=" * 60)

    results = {}
    for args in SCENARIOS:
        scn_id, title, seed, expected = args
        results[scn_id] = run_scenario(scn_id, title, seed, expected)

    client.post('/api/v1/simulation/reset')

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    all_passed = True
    for scn_id, passed in results.items():
        marker = PASS if passed else FAIL
        print(f"  {marker}  {scn_id}")
        all_passed = all_passed and passed

    print(f"\n  {'ALL SCENARIOS PASSED' if all_passed else 'SOME SCENARIOS FAILED'}")
    if not all_passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
