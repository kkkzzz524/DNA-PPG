"""Fetch selected ZIP members from the official research archives."""

import argparse
import hashlib
import io
import os
import re
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

RAW = Path("data/raw/stage6")
LINKS = {"wesad": "HGdUkoNlW1Ub0Gx", "dalia": "pfHzlTepXkiJ4jP"}


TAIL_SHA = {
    "dalia": "485f20b40e4b09aa82afe900a123179d292fd490d960acbf76baf3f6f89b146c",
    "wesad": "219628668b9378caaa1d6a503ee572753ed38485fbc2b7d1e5100614da6b05f9",
    "ecsmp": "5e14b4563aa05708658863581593d656887750e83804be6ac915606a4e59dd80",
}


def candidates(dataset, official):
    urls = []
    for key, host in (
        ("TUNA", "mirrors.tuna.tsinghua.edu.cn"),
        ("ALIYUN", "mirrors.aliyun.com"),
    ):
        url = os.environ.get(f"DNA_PPG_{dataset.upper()}_{key}")
        if url:
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.netloc != host:
                raise ValueError(f"Expected HTTPS mirror at {host}")
            urls.append(url)
    return [*urls, official]


def read_range(url, span, size):
    return subprocess.check_output(
        [
            "curl.exe",
            "-fsSL",
            "--proto",
            "=https",
            "--retry",
            "2",
            "--max-time",
            "300",
            "--max-filesize",
            str(size),
            "--range",
            span,
            url,
        ]
    )


def select_source(urls, size, expected):
    for url in urls:
        try:
            tail = read_range(url, f"-{size}", size)
        except subprocess.CalledProcessError:
            continue
        if len(tail) == size and hashlib.sha256(tail).hexdigest() == expected:
            return tail, url
    raise ValueError("No matching archive directory. Check source and pinned version.")


def fetch(dataset):
    root = RAW / dataset
    root.mkdir(parents=True, exist_ok=True)
    url = (
        "https://data.mendeley.com/public-api/zip/vn5nknh3mn/download/2"
        if dataset == "ecsmp"
        else f"https://uni-siegen.sciebo.de/s/{LINKS[dataset]}/download"
    )

    tail_size = 262144 if dataset == "ecsmp" else 65536
    sources = candidates(dataset, url)
    tail, source = select_source(sources, tail_size, TAIL_SHA[dataset])
    print("Selected", urlsplit(source).hostname, flush=True)

    # Recover directory offset from EOCD. Each selected member is CRC checked.
    import struct

    end = tail.rindex(b"PK\x05\x06")
    size, offset = struct.unpack_from("<II", tail, end + 12)
    origin = offset + size - end
    archive = zipfile.ZipFile(io.BytesIO(tail))
    suffix = "_E4_Data.zip" if dataset == "wesad" else ".pkl"
    if dataset == "ecsmp":
        suffix = "/BVP.csv"
    entries = [f for f in archive.infolist() if f.filename.endswith(suffix)]
    if len(entries) != (67 if dataset == "ecsmp" else 15):
        raise ValueError("Unexpected subject count")

    def part(start, end):
        folder = root / "chunks"
        folder.mkdir(exist_ok=True)
        path = folder / f"{start}-{end}"
        if not path.exists() or path.stat().st_size != end - start:
            chunk = read_range(source, f"{start}-{end - 1}", end - start)
            if len(chunk) != end - start:
                raise ValueError("Invalid range")
            path.write_bytes(chunk)
        return path

    def member(f):
        import zlib

        name = Path(f.filename).name
        if dataset == "ecsmp":
            name = Path(f.filename).parent.name + ".csv"
            if not re.fullmatch(r"[0-9]{3}\.csv", name):
                raise ValueError(name)
        elif not re.fullmatch(r"S[0-9]+(_E4_Data\.zip|\.pkl)", name):
            raise ValueError(name)
        path = root / name
        if path.exists() and zlib.crc32(path.read_bytes()) == f.CRC:
            return
        start = origin + f.header_offset
        length = f.compress_size + 1024
        block = 2 * 1024**2
        chunks = [
            part(start + left, start + min(left + block, length))
            for left in range(0, length, block)
        ]
        raw = b"".join(path.read_bytes() for path in chunks)
        if raw[:4] != b"PK\x03\x04":
            raise ValueError("Invalid member")
        pos = 30 + sum(struct.unpack_from("<HH", raw, 26))
        buf = raw[pos : pos + f.compress_size]
        if f.compress_type == zipfile.ZIP_DEFLATED:
            buf = zlib.decompress(buf, -15)
        if len(buf) != f.file_size or zlib.crc32(buf) != f.CRC:
            raise ValueError("ZIP CRC mismatch")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(buf)
        tmp.replace(path)
        print(name, len(buf), flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(member, entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=[*LINKS, "ecsmp"])
    fetch(parser.parse_args().dataset)
