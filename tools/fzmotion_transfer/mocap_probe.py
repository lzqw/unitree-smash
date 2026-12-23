import time
import zmq
context = zmq.Context()
sub = context.socket(zmq.SUB)
sub.setsockopt(zmq.SUBSCRIBE, b"")
sub.setsockopt(zmq.LINGER, 0)
sub.connect("tcp://127.0.0.1:16868")
end = time.monotonic() + 10
sizes = []
while time.monotonic() < end:
    if sub.poll(500):
        parts = sub.recv_multipart()
        sizes.append(sum(map(len, parts)))
print("messages:", len(sizes), "first sizes:", sizes[:10])
sub.close()
context.term()
