#!/usr/bin/env python3
"""Build the golden gate's EuRoC clip: the first N stereo frames of MH_01_easy.

    fetch_euroc_clip.py --out DIR --frames 400 (--from-tree PATH | --from-url [URL]) [--expect FILE]

Writes DIR/MH_01_easy/mav0/{cam0,cam1}/{data.csv,sensor.yaml,data/*.png},
imu0/{data.csv,sensor.yaml} and body.yaml; DIR/manifest.sha256 (one `sha256  path` line per
file, sorted by path) and DIR/CLIP.txt (source, etag, licence). Kept are the first N cam0 rows,
the cam1 rows inside their time span and the IMU rows up to the last cam0 stamp + 0.1 s. CSV
lines are copied byte for byte, so the clip of a source does not depend on this script's version.

--from-url reads the ETH Research Collection's machine_hall.zip with HTTP Range requests and
streams the MH_01_easy.zip member to DIR/inner.zip, deleted afterwards. The licence ("In
Copyright - Non-Commercial Use Permitted") allows no re-hosting: download in CI, never commit.

--expect FILE holds the sha256 of manifest.sha256; a different clip exits 1. Stdlib only.
"""

import argparse
import hashlib
import io
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
    "7b2419c1-62b5-4714-b7f8-485e5fe3e5fe/content"
)
MEMBER = "machine_hall/MH_01_easy/MH_01_easy.zip"
LICENCE = "In Copyright - Non-Commercial Use Permitted (ETH Research Collection); do not re-host"
SEQ = "MH_01_easy"
CHUNK = 32 << 20
IMU_TAIL_NS = 100_000_000
# A generic client name: the server needs no contact details.
USER_AGENT = "euroc-clip-fetch/1"


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a URL through HTTP Range requests, one CHUNK cached."""

    def __init__(self, url, retries=3):
        self.url, self.retries, self.pos = url, retries, 0
        self.cache_start, self.cache = 0, b""
        # The server answers HEAD without a length: a one-byte Range request gives it.
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        with self._open(req) as r:
            if r.status != 206:
                raise OSError(f"HTTP {r.status} to a Range request")
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            self.etag = (r.headers.get("ETag") or "").strip('"')

    def _open(self, req):
        for attempt in range(self.retries):
            try:
                return urllib.request.urlopen(req, timeout=120)
            except OSError as e:
                if attempt + 1 == self.retries:
                    raise
                print(f"fetch_euroc_clip: retry after {e}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))

    def _fill(self, start):
        end = min(start + CHUNK, self.size) - 1
        for attempt in range(self.retries):
            req = urllib.request.Request(
                self.url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
            )
            try:
                with self._open(req) as r:
                    if r.status != 206:
                        raise OSError(f"HTTP {r.status} to a Range request")
                    data = r.read()
                if len(data) != end - start + 1:
                    raise OSError(f"short read {len(data)} of {end - start + 1}")
                self.cache_start, self.cache = start, data
                return
            except OSError as e:
                if attempt + 1 == self.retries:
                    raise
                print(f"fetch_euroc_clip: retry after {e}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        off = self.pos - self.cache_start
        if not 0 <= off < len(self.cache):
            self._fill(self.pos)
            off = 0
        n = min(len(buf), len(self.cache) - off)
        buf[:n] = self.cache[off : off + n]
        self.pos += n
        return n


class TreeSource:
    """An extracted sequence: PATH/mav0/..."""

    def __init__(self, root):
        self.root = Path(root)

    def read(self, rel):
        return (self.root / "mav0" / rel).read_bytes()


class ZipSource:
    """A sequence zip whose members are `[prefix/]mav0/...`."""

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.names = {}
        for name in self.zip.namelist():
            if "mav0/" in name and not name.endswith("/"):
                self.names[name.split("mav0/", 1)[1]] = name

    def read(self, rel):
        return self.zip.read(self.names[rel])


def rows(csv):
    """(header lines, data lines) of a CSV, line endings kept."""
    lines = csv.splitlines(keepends=True)
    head = [x for x in lines if x.startswith(b"#")]
    data = [x for x in lines if x.strip() and not x.startswith(b"#")]
    return head, data


def stamp(line):
    return int(line.split(b",", 1)[0])


def image_name(line):
    return line.split(b",")[1].strip().decode()


def build(src, out, frames):
    """Writes the clip of `src` under out/SEQ; returns the manifest text."""
    seq = Path(out) / SEQ
    if seq.exists():
        shutil.rmtree(seq)
    files = {}
    head0, cam0 = rows(src.read("cam0/data.csv"))
    cam0 = cam0[:frames]
    if len(cam0) < frames:
        raise SystemExit(f"fetch_euroc_clip: the source has {len(cam0)} cam0 rows, < {frames}")
    first, last = stamp(cam0[0]), stamp(cam0[-1])
    head1, cam1 = rows(src.read("cam1/data.csv"))
    cam1 = [x for x in cam1 if first <= stamp(x) <= last]
    headi, imu = rows(src.read("imu0/data.csv"))
    imu = [x for x in imu if stamp(x) <= last + IMU_TAIL_NS]
    for cam, head, data in (("cam0", head0, cam0), ("cam1", head1, cam1)):
        files[f"{cam}/data.csv"] = b"".join(head + data)
        files[f"{cam}/sensor.yaml"] = src.read(f"{cam}/sensor.yaml")
        for line in data:
            files[f"{cam}/data/{image_name(line)}"] = src.read(f"{cam}/data/{image_name(line)}")
    files["imu0/data.csv"] = b"".join(headi + imu)
    files["imu0/sensor.yaml"] = src.read("imu0/sensor.yaml")
    files["body.yaml"] = src.read("body.yaml")
    lines = []
    for rel in sorted(files):
        path = seq / "mav0" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[rel])
        lines.append(f"{hashlib.sha256(files[rel]).hexdigest()}  {SEQ}/mav0/{rel}\n")
    manifest = "".join(lines)
    (Path(out) / "manifest.sha256").write_text(manifest)
    return manifest


def fetch_member(url, out):
    """Streams MEMBER of the remote archive to out/inner.zip; returns (path, etag)."""
    remote = RangeFile(url)
    inner = Path(out) / "inner.zip"
    with zipfile.ZipFile(io.BufferedReader(remote, CHUNK)) as outer:
        with outer.open(MEMBER) as m, open(inner, "wb") as f:
            shutil.copyfileobj(m, f, CHUNK)
    return inner, remote.etag


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=400)
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--from-tree", metavar="PATH")
    how.add_argument("--from-url", metavar="URL", nargs="?", const=URL)
    ap.add_argument("--expect", metavar="FILE", help="sha256 of manifest.sha256, first word")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.from_tree:
        manifest = build(TreeSource(a.from_tree), a.out, a.frames)
        source, etag = f"tree {a.from_tree}", ""
    else:
        inner, etag = fetch_member(a.from_url, a.out)
        try:
            manifest = build(ZipSource(inner), a.out, a.frames)
        finally:
            inner.unlink()
        source = f"{a.from_url} member {MEMBER}"
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    (Path(a.out) / "CLIP.txt").write_text(
        f"source={source}\netag={etag}\nlicence={LICENCE}\nframes={a.frames}\n"
        f"manifest_sha256={digest}\n"
    )
    print(f"fetch_euroc_clip: {len(manifest.splitlines())} files, manifest sha256 {digest}")
    if a.expect:
        want = Path(a.expect).read_text().split()[0]
        if want != digest:
            print(f"fetch_euroc_clip: manifest {digest} != expected {want}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
