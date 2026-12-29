#!/usr/bin/env python3
"""Prepare the exact 1214 STQ 3.250-bpw pack. Only the cache targets are written."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

PACK_HASH = "a4d62f7811690372c55cef18b524b68af78152bb74c4d13abf5f9eea0667ec8f"
ENGRAM_HASH = "8a731a02839da469d291fbc3f04ddd8e1781d4d1cc65d8fcc27d815211f00ecc"
SIZE, START, LENGTH, END = 402015327451, 221532651520, 161284798500, 382818320384
STRIPE, CHUNK = 75 * 1024**3, 8 * 1024**2
PAD = (-LENGTH) % 4096
SPACE_MARGIN = 1024**3


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def identity(path):
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino]


def chunks(total):
    while total > 0:
        n = min(CHUNK, total)
        yield n
        total -= n


def read_exact(file, size):
    data = file.read(size)
    check(len(data) == size, "unexpected EOF")
    return data


def regions():
    # Keep the page-aligned hole for the Engram section sparse in the stripes.
    for start, stop in ((0, START), (END, SIZE)):
        pos = start
        while pos < stop:
            block, off = divmod(pos, STRIPE)
            n = min(CHUNK, STRIPE - off, stop - pos)
            yield block % 2, block // 2 * STRIPE + off, pos, n
            pos += n


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def stage(model, work, nvme, second):
    check(model.is_file() and model.stat().st_size == SIZE, "wrong pack size")
    check((work / "bin").is_dir(), "run build.sh first")
    ref = identity(model)
    check(second or not (work / "bin/weight-cache.conf").exists(), "existing stripe map requires both cache directories")
    alias = Path(str(model) + ".engram")
    dest = [nvme / "stq3250-engram.bin"]
    if second:
        dest += [nvme / "stq3250-weights-a.bin", second / "stq3250-weights-b.bin"]
        for p in [model] + dest:
            check(not any(c.isspace() for c in str(p)), "stripe map requires paths without spaces")
    check(not os.path.lexists(alias) or (alias.is_symlink() and alias.resolve() == dest[0]),
          "a different Engram link or file already exists")
    for p in dest:
        check(p.parent.is_dir() and not p.is_symlink(), "use existing mounted directories and regular files")
        check(not p.exists() or (p.is_file() and not p.samefile(model)), "refusing unsafe target")
    sizes = [LENGTH + PAD, 0, 0]
    if second:
        for i, _, _, n in regions():
            sizes[1+i] += n
    needs = {}
    for p, n in zip(dest, sizes):
        dev = p.parent.stat().st_dev
        needs[dev] = needs.get(dev, 0) + (0 if p.exists() else n)
    for p in dest:
        check(shutil.disk_usage(p.parent).free >= needs[p.parent.stat().st_dev] + SPACE_MARGIN,
              "insufficient free space")

    with model.open("rb") as src, contextlib.ExitStack() as stack:
        outputs = []
        for p in dest:
            if p.exists():
                outputs.append(stack.enter_context(p.open("rb")))
            else:
                outputs.append(stack.enter_context(tempfile.NamedTemporaryFile(dir=p.parent, prefix=".stq-")))
        digest, section, weights = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()

        def copy(src_pos, n, index=None, offset=0, pack=True):
            src.seek(src_pos)
            data = read_exact(src, n)
            if pack:
                digest.update(data)
            if index is not None:
                out = outputs[index]
                if index:
                    weights.update(data)
                else:
                    section.update(data)
                if out.writable():
                    out.seek(offset)
                    out.write(data)

        print("Reading and verifying the pack. This can take a while.", flush=True)
        for i, off, pos, n in regions():
            if pos >= START:
                break
            copy(pos, n, 1 + i if second else None, off)
        pos = START
        for n in chunks(LENGTH):
            copy(pos, n, 0, pos - START)
            pos += n
        if outputs[0].writable():
            outputs[0].write(bytes(PAD))
        for n in chunks(END - pos):
            copy(pos, n)
            pos += n
        for i, off, pos, n in regions():
            if pos >= END:
                copy(pos, n, 1 + i if second else None, off)
        check(digest.hexdigest() == PACK_HASH, "pack checksum mismatch")
        check(section.hexdigest() == ENGRAM_HASH, "Engram section mismatch")
        for f in outputs:
            if f.writable():
                f.flush()
                os.fsync(f.fileno())
        print("Verifying staged files before activation.", flush=True)
        out = outputs[0]
        out.seek(0)
        actual = hashlib.sha256()
        for n in chunks(LENGTH):
            actual.update(read_exact(out, n))
        check(actual.digest() == section.digest() and out.read(PAD + 1) == bytes(PAD), "bad Engram cache")
        if second:
            actual = hashlib.sha256()
            for i, off, _, n in regions():
                f = outputs[1+i]
                f.seek(off)
                actual.update(read_exact(f, n))
            check(actual.digest() == weights.digest(), "bad stripe data")
        check(identity(model) == ref, "source changed during staging")
        for p, f in zip(dest, outputs):
            if f.writable():
                os.link(f.name, p)  # atomic no-clobber within this filesystem
        if not alias.is_symlink():
            alias.symlink_to(dest[0])
        state = [ref] + [identity(p) for p in dest]
        if second:
            lines = [f"stripes-v1 {STRIPE} {START} {END}"] + [
                " ".join(map(str, item)) for item in [state[0], *state[2:]]]
            atomic_text(work / "bin/weight-cache.conf", "\n".join(lines) + "\n")
        atomic_text(work / "cache-state.json", json.dumps(state))
    print("Verified and activated", len(dest), "cache file(s).")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("nvme", type=Path, help="existing directory for Engram and optional stripe A")
    ap.add_argument("second", type=Path, nargs="?", help="existing directory for stripe B")
    a = ap.parse_args()
    work = Path(os.environ.get("BASALT_WORK", str(Path.home() / ".local/share/basalt-dual-a100"))) / "basalt"
    with (work / "bin/serve.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage(a.model.resolve(strict=True), work, a.nvme.resolve(strict=True),
              a.second.resolve(strict=True) if a.second else None)


if __name__ == "__main__":
    main()

