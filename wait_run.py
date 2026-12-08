#!/usr/bin/env python
"""Block until the watchdog of the current launch has finished, then print its final status.

One quiet process instead of a polling loop in the shell. Changes nothing.
"""
import sys
import time

import vast_util as V

state = V.read_json(V.STATE_FILE)
if not state:
    sys.exit("no launch state")
t0 = time.time()
while time.time() - t0 < 3 * 3600:
    status = V.read_json(V.STATUS_FILE)
    if status and status.get("instance_id") == state["instance_id"] and status.get("finished_at"):
        print("run", state["run_id"], "| instance", state["instance_id"], state["gpu_name"], f"${state['dph_total']:.3f}/h")
        print("status:", {k: status.get(k) for k in ("reason", "retrieved", "detail", "destroyed", "credit_used", "credit_after")})
        print("instances now:", [i["id"] for i in V.instances()])
        sys.exit(0)
    time.sleep(20)
sys.exit("timed out waiting for the watchdog")
