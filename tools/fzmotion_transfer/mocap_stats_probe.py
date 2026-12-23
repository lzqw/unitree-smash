import time
from collections import Counter
import zmq
import LusterFrameStruct_pb2 as pb

ctx = zmq.Context()
sub = ctx.socket(zmq.SUB)
sub.setsockopt(zmq.SUBSCRIBE, b"")
sub.setsockopt(zmq.LINGER, 0)
sub.connect("tcp://127.0.0.1:16868")
deadline = time.monotonic() + 20
count = errors = empty = 0
first_id = last_id = first_at = last_at = None
first_stamp = last_stamp = None
deltas = Counter()
while time.monotonic() < deadline:
    if not sub.poll(200):
        continue
    try:
        frame = pb.Frame()
        frame.ParseFromString(sub.recv())
    except Exception:
        errors += 1
        continue
    now = time.monotonic()
    count += 1
    if first_id is None:
        first_id, first_at, first_stamp = frame.FrameId, now, frame.TimeStamp
    else:
        deltas[frame.FrameId - last_id] += 1
    last_id, last_at, last_stamp = frame.FrameId, now, frame.TimeStamp
    empty += not bool(frame.markers)
sub.close()
ctx.term()
print("decoded:", count, "errors:", errors, "empty marker frames:", empty)
print("FrameId:", first_id, "to", last_id, "TimeStamp:", first_stamp, "to", last_stamp)
print("FrameId deltas:", sorted(deltas.items()))
if count > 1 and last_at > first_at:
    print("receipt rate:", round((count - 1) / (last_at - first_at), 2), "Hz")
