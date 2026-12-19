"""Install only eth-collab-v2. Atomic per-file writes, no app restart or RPC."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

ROOT = Path(__file__).resolve().parent
BASE = Path.home()/".gemini/config"
NAME = "eth-collab-v2"
DEST = BASE/"sidecars"/NAME
CONFIG = BASE/"config.json"


def verify(path, directory=False):
    st = path.lstat()
    if path.resolve() != path or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise ValueError(f"unsafe owner/path {path.name}")
    if directory:
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError("directory required")
    elif not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("ordinary file required")
    return stat.S_IMODE(st.st_mode)


def replace(path, contents, old, mode):
    tmp = path.with_name(".collab-" + os.urandom(8).hex())
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(contents)
            os.fchmod(f.fileno(), mode)
            f.flush()
            os.fsync(f.fileno())
        if old is None:
            if os.path.lexists(path):
                raise FileExistsError(path)
            os.link(tmp, path)
            tmp.unlink()
        else:
            verify(path)
            if path.read_bytes() != old:
                raise ValueError("concurrent edit")
            os.replace(tmp, path)
        d = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        tmp.unlink(missing_ok=True)


def install(update):
    os.umask(0o077)
    for directory in (ROOT, BASE, BASE/"sidecars"):
        verify(directory, True)
    mode = verify(CONFIG)
    raw = CONFIG.read_bytes()
    old = json.loads(raw)
    existing = old.get("sidecars", {}).get(NAME)
    if update:
        verify(DEST, True)
        if not isinstance(existing, dict) or existing.get("enabled") is not True:
            raise ValueError("not our enabled sidecar")
    else:
        if os.path.lexists(DEST) or NAME in old.get("sidecars", {}):
            raise ValueError("already present")
        DEST.mkdir(mode=0o700)
    for fn in ("bridge.py", "sidecar.json"):
        src = ROOT/fn
        verify(src)
        if fn == "sidecar.json":
            if not update:
                merged = json.loads(raw)
                merged.setdefault("sidecars", {})[NAME] = {"enabled": True}
                new = (json.dumps(merged, ensure_ascii=False, indent=2) + "\n").encode()
                replace(CONFIG, new, raw, mode)
                check = json.loads(CONFIG.read_bytes())
                assert check["sidecars"].pop(NAME) == {"enabled": True} and check == old
        target = DEST/fn
        if update:
            verify(target)
        previous = target.read_bytes() if update else None
        if src.read_bytes() != previous:
            replace(target, src.read_bytes(), previous, 0o600)
        assert target.read_bytes() == src.read_bytes()
    print("Installed", NAME, "enabled", json.loads(CONFIG.read_bytes())["sidecars"][NAME]["enabled"])
    print("bridge sha256",hashlib.sha256((DEST/"bridge.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--update-code", action="store_true")
    install(parser.parse_args().update_code)
