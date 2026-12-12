"""Extract only the selected JPEGs from public POLAR preview ZIPs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import RawIOBase
import json
from pathlib import Path, PurePosixPath
import struct
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import requests


class RemoteZip(RawIOBase):
    """A seekable ZIP view backed by checked HTTP byte ranges."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, position, whence=0):
        self.position = (0, self.position, self.size)[whence] + position
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.position + count, self.size)
        if end <= self.position:
            return b""
        data = download_range(self.url, self.size, self.position, end)
        self.position = end
        return data


def download_range(url, size, start, end):
    expected = f"bytes {start}-{end - 1}/{size}"
    for _ in range(3):
        try:
            # A unique URL prevents a CDN cache from replaying a different byte range.
            with requests.get(url, params={"download": "true", "part": uuid4().hex},
                              headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
                              timeout=(15, 40), stream=True) as response:
                actual = response.headers.get("Content-Range")
                if response.status_code != 206 or actual != expected:
                    raise OSError(f"Expected HTTP partial content {expected}; got {response.status_code}, {actual}")
                data = response.content
                if len(data) != end - start:
                    raise OSError("Truncated HTTP range")
                return data
        except (OSError, requests.RequestException) as error:
            last_error = error
    raise RuntimeError(f"Cannot read public POLAR archive range {start}-{end - 1}: {type(last_error).__name__}") from last_error


def extract_frame(url, size, entry, destination):
    if destination.is_file():
        if destination.stat().st_size != entry.file_size:
            raise ValueError(f"Existing image has unexpected size: {destination}")
        return
    # Fetch one local ZIP record. Its file-name and extra lengths sit in the 30-byte header.
    offset = entry.header_offset
    header = download_range(url, size, offset, offset + 30)
    if header[:4] != b"PK\x03\x04":
        raise BadZipFile(f"Bad local header for {entry.filename}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    end = offset + 30 + name_len + extra_len + entry.compress_size
    record = header + download_range(url, size, offset + 30, end)
    # ZipFile validates decompression and CRC via the real central-directory entry.
    from io import BytesIO
    from copy import copy
    from zipfile import ZipExtFile

    local = copy(entry)
    local.header_offset = 0
    buffer = BytesIO(record)
    buffer.seek(30 + name_len + extra_len)
    with ZipExtFile(buffer, "r", local, close_fileobj=True) as stream:
        pixels = stream.read()
    if len(pixels) != entry.file_size:
        raise BadZipFile(f"Bad length for {entry.filename}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    temporary.write_bytes(pixels)
    temporary.replace(destination)
    print(destination, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--limit", choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    repo, revision = manifest["source_repository"], manifest["source_revision"]
    if repo != "Rex0191/POLAR" or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        parser.error("Expected the official POLAR repository and a pinned dataset revision")
    base = args.manifest.resolve().parent
    for subject in manifest["subjects"][:args.limit]:
        name = PurePosixPath(subject["archive"])
        if name.is_absolute() or ".." in name.parts or name.suffix != ".zip":
            parser.error(f"Invalid archive path: {name}")
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
        size = subject["archive_size"]
        with ZipFile(RemoteZip(url, size)) as archive:
            files = [(archive.getinfo(frame["archive_member"]), (base / frame["path"]).resolve())
                     for frame in subject["frames"].values()]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(extract_frame, url, size, info, path) for info, path in files]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
