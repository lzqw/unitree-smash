"""Read-only FZMotion frames as JSON Lines; coordinates remain unconverted."""
import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import argparse
import json
import sys
import time
import zmq
from google.protobuf.json_format import MessageToDict
import LusterFrameStruct_pb2 as pb

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:16868")
    parser.add_argument("--seconds", type=float, default=0, help="0: until Ctrl-C")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("--seconds must be nonnegative")
    deadline = time.monotonic() + args.seconds if args.seconds else None
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.LINGER, 0)
    sub.connect(args.endpoint)
    last_rx = time.monotonic()
    warned = False
    try:
        while deadline is None or time.monotonic() < deadline:
            if not sub.poll(200):
                if not warned and time.monotonic() - last_rx >= 2:
                    print("No frames for 2s; check source and SSH tunnel", file=sys.stderr, flush=True)
                    warned = True
                continue
            raw = sub.recv()
            last_rx = time.monotonic()
            warned = False
            frame = pb.Frame()
            try:
                frame.ParseFromString(raw)
                record = MessageToDict(frame, preserving_proto_field_name=True)
            except Exception as exc:
                print("Decode error:", exc, file=sys.stderr, flush=True)
                continue
            record["_receive_monotonic_s"] = last_rx
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sub.close()
        ctx.term()
if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.stdout = open(os.devnull, "w")
