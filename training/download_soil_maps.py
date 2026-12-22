"""Download all-India topsoil maps (0-5 cm) from ISRIC SoilGrids via WCS, ~2.75 km grid.

Usage: python -m training.download_soil_maps
Five small GeoTIFFs (~1 MB each) replace thousands of rate-limited point-API calls.
"""
import requests

from smartfarm.config import SOIL_DIR
from smartfarm.geo import INDIA_BBOX

PROPS = ["phh2o", "clay", "sand", "soc", "nitrogen"]
WIDTH, HEIGHT = 1200, 1240


def main():
    SOIL_DIR.mkdir(parents=True, exist_ok=True)
    lo0, lo1, la0, la1 = INDIA_BBOX
    crs = "http://www.opengis.net/def/crs/EPSG/0/4326"
    for p in PROPS:
        params = [("map", f"/map/{p}.map"), ("SERVICE", "WCS"), ("VERSION", "2.0.1"),
                  ("REQUEST", "GetCoverage"), ("COVERAGEID", f"{p}_0-5cm_mean"),
                  ("FORMAT", "GEOTIFF_INT16"), ("SUBSET", f"long({lo0:g},{lo1:g})"),
                  ("SUBSET", f"lat({la0:g},{la1:g})"), ("SUBSETTINGCRS", crs), ("OUTPUTCRS", crs),
                  ("SCALESIZE", f"long({WIDTH}),lat({HEIGHT})")]
        r = requests.get("https://maps.isric.org/mapserv", params=params, timeout=300)
        r.raise_for_status()
        (SOIL_DIR / f"india_{p}.tif").write_bytes(r.content)
        print(p, len(r.content), "bytes")


if __name__ == "__main__":
    main()
