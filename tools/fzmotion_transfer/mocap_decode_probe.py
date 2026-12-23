import os, time
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import zmq
import LusterFrameStruct_pb2 as pb
ctx = zmq.Context()
sub = ctx.socket(zmq.SUB)
sub.setsockopt(zmq.SUBSCRIBE, b"")
sub.setsockopt(zmq.LINGER, 0)
sub.connect("tcp://127.0.0.1:16868")
deadline = time.monotonic() + 10
ok = bad = 0
first = last = None
while time.monotonic() < deadline:
    if not sub.poll(200):
        continue
    raw = sub.recv()
    try:
        frame = pb.Frame()
        frame.ParseFromString(raw)
        ok += 1
        if first is None:
            first = str(frame)
        last = str(frame)
    except Exception as e:
        bad += 1
        if bad == 1:
            print("decode error:", type(e).__name__, e)
print("decoded:", ok, "errors:", bad)
print("first frame:", first)
print("last frame:", last)
sub.close()
ctx.term()
