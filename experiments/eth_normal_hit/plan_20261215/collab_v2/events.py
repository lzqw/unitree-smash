"""Linux event input. No scans or timers in the idle path."""
import ctypes as C
import os
import selectors
import struct
import time

CREATE, MOVED_TO, CLOSE_WRITE, MODIFY, MOVED_FROM, DELETE = 256, 128, 8, 2, 64, 512
BROKEN = 0x400 | 0x800 | 0x2000 | 0x4000 | 0x8000


class Watch:
    def __init__(self, dirs, extra=0):
        lib = C.CDLL(None, use_errno=True)
        self.fd = lib.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(C.get_errno(), "inotify_init1")
        self.dirs = {}
        self.selector = selectors.DefaultSelector()
        try:
            self.selector.register(self.fd, selectors.EVENT_READ)
            mask = MOVED_TO | MOVED_FROM | CLOSE_WRITE | CREATE | DELETE | 0xc00 | 0x3000000 | extra
            for path in dirs:
                if path.resolve(strict=True) != path:
                    raise ValueError("unsafe watch root")
                wd = lib.inotify_add_watch(self.fd, os.fsencode(path), mask)
                if wd < 0 or wd in self.dirs:
                    raise OSError(C.get_errno(), "watch failed or aliased")
                self.dirs[wd] = path
        except BaseException:
            self.close()
            raise

    def read(self, timeout=None):
        if not self.selector.select(timeout):
            return []
        events = []
        while True:
            try:
                buf = os.read(self.fd, 65536)
            except BlockingIOError:
                return events
            if not buf:
                raise RuntimeError("watch closed")
            observed = time.monotonic_ns()
            offset = 0
            while offset < len(buf):
                wd, mask, _, size = struct.unpack_from("=iIII", buf, offset)
                if mask & BROKEN or wd not in self.dirs:
                    raise RuntimeError("lost watch or overflow")
                offset += 16
                name = os.fsdecode(buf[offset:offset + size].rstrip(b"\x00"))
                events.append((self.dirs[wd], name, mask, observed))
                offset += size

    def close(self):
        self.selector.close()
        os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
