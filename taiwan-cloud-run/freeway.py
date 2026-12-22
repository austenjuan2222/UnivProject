"""Load recent minute-level detector records from the Freeway Bureau archive."""
from functools import lru_cache
from urllib.request import Request, urlopen

from vd_parse import parse_vdlive_xml

BASE = "https://tisvcloud.freeway.gov.tw/history/motc20/VD"
MAX_COMPRESSED_BYTES = 2 * 1024 * 1024


@lru_cache(maxsize=150)
def minute_rows(minute, vds):
    url = f"{BASE}/{minute:%Y%m%d}/VDLive_{minute:%H%M}.xml.gz"
    req = Request(url, headers={"User-Agent": "univproject-forecast/1.0"})
    with urlopen(req, timeout=5) as response:
        data = response.read(MAX_COMPRESSED_BYTES + 1)
    if len(data) > MAX_COMPRESSED_BYTES:
        raise ValueError("VD archive exceeds the download limit")
    rows = parse_vdlive_xml(data, keep=vds.__contains__, max_bytes=16 * 1024 * 1024)
    if not rows:
        raise ValueError("VD archive has no matching detectors")
    return rows


