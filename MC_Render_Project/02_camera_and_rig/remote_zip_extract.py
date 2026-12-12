import urllib.request
import zipfile
import io
import os
from pathlib import Path

with open("/tmp/mf_direct_url.txt") as f:
    DIRECT_URL = f.read().strip()

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


class SeekableHTTPFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.pos = 0
        self.tail_cache = None
        self.tail_start = max(0, size - 512 * 1024)

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def _fetch_range(self, start, end):
        req = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": UA,
                "Range": f"bytes={start}-{end - 1}"
            }
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        # Use tail cache for central directory lookups near EOF
        if self.pos >= self.tail_start:
            if self.tail_cache is None:
                self.tail_cache = self._fetch_range(self.tail_start, self.size)
            rel = self.pos - self.tail_start
            data = self.tail_cache[rel : rel + n]
            self.pos += len(data)
            return data
        data = self._fetch_range(self.pos, self.pos + n)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


remote_file = SeekableHTTPFile(DIRECT_URL, 1205411963)
out_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems/Greenfield")
out_dir.mkdir(parents=True, exist_ok=True)
region_dir = out_dir / "region"
region_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(remote_file, "r") as zf:
    names = zf.namelist()
    print(f"Total entries in remote ZIP: {len(names)}")
    top_dirs = sorted(set(n.split("/")[0] for n in names if "/" in n))
    print("Top-level folders:", top_dirs[:10])

    # Find level.dat and region/*.mca files
    mca_entries = [
        info for info in zf.infolist()
        if "/region/r." in info.filename and info.filename.endswith(".mca") and "DIM" not in info.filename
    ]
    print(f"Found {len(mca_entries)} Overworld .mca region files.")

    # Extract level.dat and icon.png
    for info in zf.infolist():
        if info.filename.endswith("level.dat") or info.filename.endswith("icon.png"):
            bname = os.path.basename(info.filename)
            with zf.open(info) as src, open(out_dir / bname, "wb") as dst:
                dst.write(src.read())
            print(f"Extracted {bname} ({info.file_size} bytes)")

    # Sort .mca around downtown (Greenfield downtown is around r.-1.-1, r.-1.0, r.0.-1, r.0.0, r.-2.-1, r.-2.0)
    target_mcas = {
        "r.0.0.mca", "r.-1.0.mca", "r.0.-1.mca", "r.-1.-1.mca",
        "r.-2.-1.mca", "r.-2.0.mca", "r.-1.-2.mca", "r.0.-2.mca"
    }
    for info in mca_entries:
        bname = os.path.basename(info.filename)
        if bname in target_mcas:
            target_path = region_dir / bname
            with zf.open(info) as src, open(target_path, "wb") as dst:
                dst.write(src.read())
            print(f"Extracted {bname} ({info.file_size / 1024 / 1024:.2f} MB)")
