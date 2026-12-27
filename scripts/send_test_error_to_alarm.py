"""Write one fake ERROR line into the agent's logs and wait for the error alarm to fire.

This checks the path from log line to alarm (and so to email) without breaking the app.
Run from the repo root after `aws login`:  python -m scripts.send_test_error_to_alarm
"""

import json
import time

from scripts.smoke_test_live import STACK, aws

ALARM_NAME = "scifact-agent-errors"
STREAM = "alarm-test"


def main() -> None:
    function_name = aws("cloudformation", "describe-stack-resource", "--stack-name", STACK,
                        "--logical-resource-id", "AgentFunction",
                        "--query", "StackResourceDetail.PhysicalResourceId", "--output", "text")
    log_group = f"/aws/lambda/{function_name}"

    streams = aws("logs", "describe-log-streams", "--log-group-name", log_group,
                  "--log-stream-name-prefix", STREAM, "--query", "length(logStreams)", "--output", "text")
    if streams == "0":
        aws("logs", "create-log-stream", "--log-group-name", log_group, "--log-stream-name", STREAM)

    message = json.dumps({"level": "ERROR", "trace_id": STREAM, "outcome": "alarm_test"})
    events = json.dumps([{"timestamp": int(time.time() * 1000), "message": message}])
    aws("logs", "put-log-events", "--log-group-name", log_group,
        "--log-stream-name", STREAM, "--log-events", events)
    print("fake error written, waiting for the alarm (usually a few minutes)...")

    for _ in range(40):
        time.sleep(15)
        state = aws("cloudwatch", "describe-alarms", "--alarm-names", ALARM_NAME,
                    "--query", "MetricAlarms[0].StateValue", "--output", "text")
        print(f"alarm state: {state}")
        if state == "ALARM":
            print("the alarm fired. Check your email.")
            return
    raise SystemExit("the alarm did not fire within 10 minutes")


if __name__ == "__main__":
    main()
