"""Test a live input channel by answering the verifier's JSON prompts.

Run with the verifier command as arguments. A new choice is made after each
prompt. The verifier saves the received input for an independent CPU replay.
"""
import json
import secrets
import subprocess
import sys


def main():
    if len(sys.argv) == 1:
        raise SystemExit("supply a verify_one command with --stdin")
    count, held = 0, None
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, bufsize=1) as proc:
        try:
            for line in proc.stderr:
                if not line.startswith('{"request":'):
                    print(line, file=sys.stderr, end="")
                    continue
                index = json.loads(line)["request"]
                if index != count+1:
                    raise RuntimeError("out of order input request")
                if index % 4 == 1:
                    key = secrets.choice([k for k in (0xAC, 0xAD, 0xAE) if k != held])
                    data = (bytes([1, held]) if held is not None else b"") + bytes([0, key])
                    held = key
                else:
                    data = b""
                proc.stdin.write(data.hex()+"\n")
                proc.stdin.flush()
                count += 1
        finally:
            proc.stdin.close()
        rc = proc.wait()
        if rc or not count:
            raise SystemExit(rc or 1)
    print(f"answered {count} input requests")


if __name__ == "__main__":
    main()
