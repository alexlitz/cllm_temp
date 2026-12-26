"""Measure end-to-end host acknowledgement times from a separate event producer."""
import json
import math
import secrets
import subprocess
import sys
import threading
import time


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": round(values[math.ceil(len(values)*p/100)-1], 3) for p in (50, 95, 99)}


def main():
    if len(sys.argv) == 1:
        raise SystemExit("provide a verify_one command with --push")
    sent = []
    observed = {"sampled": [], "verified_after": []}
    stop = threading.Event()
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                          bufsize=1, text=True) as proc:
        def produce(seconds):
            held = None
            end = time.monotonic() + seconds
            while time.monotonic() < end and not stop.is_set():
                next_key = secrets.choice([k for k in (0xAC, 0xAD, 0xAE) if k != held])
                data = (bytes([1, held]) if held is not None else b"") + bytes([0, next_key])
                sent.append(time.monotonic_ns())
                proc.stdin.write(data.hex()+"\n")
                proc.stdin.flush()
                held = next_key
                stop.wait(.15)

        producer = None
        try:
            for line in proc.stderr:
                now = time.monotonic_ns()
                if not line.startswith(('{"started":', '{"sampled":', '{"verified_after":')):
                    print(line, file=sys.stderr, end="")
                    continue
                event = json.loads(line)
                if 'started' in event:
                    seconds = (event['started']-1)/event["hz"]
                    producer = threading.Thread(target=produce, args=(max(.05, seconds-.8),))
                    producer.start()
                    continue
                for name, delays in observed.items():
                    if name in event:
                        count = event[name]
                        if not len(delays) < count <= len(sent):
                            raise ValueError("acknowledgements out of order")
                        delays.extend((now-t)/1e6 for t in sent[len(delays):count])
        finally:
            stop.set()
            if producer:
                producer.join()
            proc.stdin.close()
        rc = proc.wait()
        if rc or not sent:
            raise SystemExit(rc or 1)
    print(json.dumps({"sent": len(sent), **{
        name: dict(count=len(values), missing=len(sent)-len(values),
                   ms=percentiles(values) if values else None)
        for name, values in observed.items()}}))
    if not observed["verified_after"]:
        raise SystemExit("no post-input frames acknowledged")


if __name__ == "__main__":
    main()
