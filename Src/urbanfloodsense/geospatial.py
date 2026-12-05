"""Map layers and spatial masks. Existing geospatial inputs are read-only.

Downloading OSM layers requires an explicit call with allow_download=True.
Use a writable cache path for downloads; original map files need not be altered.
"""

from pathlib import Path
from time import sleep
import geopandas as gpd
import numpy as np
import requests
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
MAJOR_ROADS = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}
MINOR_ROADS = {"residential", "unclassified", "living_street", "service", "pedestrian"}
OSM_QUERIES = {  # layer -> Overpass filters; '{bbox}' is replaced by 's,w,n,e'
    "buildings": ['way["building"]({bbox})', 'relation["building"]({bbox})'],
    "streets": ['way["highway"]({bbox})'],
    "water": [
        'way["natural"="water"]({bbox})',
        'relation["natural"="water"]({bbox})',
        'way["waterway"="riverbank"]({bbox})',
        'way["landuse"="reservoir"]({bbox})',
    ],
}


def overpass(query, rounds=3, wait=30):
    """Run an Overpass query; public servers are often busy, so try each mirror, then wait and retry."""
    for attempt in range(rounds):
        for url in OVERPASS:
            try:
                r = requests.post(
                    url,
                    data={"data": query},
                    timeout=300,
                    headers={"User-Agent": "hanoi-flood-study"},
                )
                if r.ok:
                    return r.json()
                print(f"{url}: HTTP {r.status_code}")
            except requests.RequestException as e:
                print(f"{url}: {type(e).__name__}")
        if attempt < rounds - 1:
            sleep(wait)
    raise RuntimeError("All Overpass servers failed; try again later.")


def _polygons(el):
    # Closed way -> one polygon; multipolygon relation -> polygons rebuilt from its outer rings.
    if el["type"] == "way":
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        return [Polygon(pts)] if len(pts) >= 4 and pts[0] == pts[-1] else []
    outer = [
        LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
        for m in el["members"]
        if m.get("role") == "outer" and "geometry" in m
    ]
    return list(polygonize(unary_union(outer)))


def download_osm_layer(layer, bounds, crs, path):
    """Download one OSM layer inside projected `bounds` (x0, y0, x1, y1) and append it to the GeoPackage `path`."""
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
        [bounds[0], bounds[0], bounds[2], bounds[2]],
        [bounds[1], bounds[3], bounds[1], bounds[3]],
    )
    bbox = f"{min(lat)},{min(lon)},{max(lat)},{max(lon)}"
    query = (
        "[out:json][timeout:180];("
        + "".join(f.format(bbox=bbox) + ";" for f in OSM_QUERIES[layer])
        + ");out geom;"
    )
    elements = overpass(query)["elements"]
    if layer == "streets":
        rows = [
            (
                el["tags"]["highway"],
                LineString([(p["lon"], p["lat"]) for p in el["geometry"]]),
            )
            for el in elements
            if el["type"] == "way" and len(el["geometry"]) >= 2
        ]
        gdf = gpd.GeoDataFrame(
            {"highway": [h for h, _ in rows]}, geometry=[g for _, g in rows], crs=4326
        )
    else:
        gdf = gpd.GeoDataFrame(
            geometry=[pg for el in elements for pg in _polygons(el)], crs=4326
        )
    gdf.to_crs(crs).to_file(path, layer=layer)


def load_osm(
    path, bounds, crs, layers=("buildings", "streets"), *, allow_download=False
):
    """Read cached layers; download missing layers only when explicitly requested."""
    path = Path(path)
    cached = set(gpd.list_layers(path)["name"]) if path.exists() else set()
    for layer in layers:
        if layer not in cached:
            if not allow_download:
                raise FileNotFoundError(
                    f"Missing OSM layer {layer!r} in {path}. Supply the map GeoPackage, "
                    "or explicitly call load_osm(..., allow_download=True) with a writable cache path."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            download_osm_layer(layer, bounds, crs, path)
    return {layer: gpd.read_file(path, layer=layer).to_crs(crs) for layer in layers}


def polygon_mask(gdf, x, y):
    """Boolean (ny, nx) mask of grid cells whose centre lies inside any polygon of `gdf`."""
    xx, yy = np.meshgrid(x, y)
    return shapely.contains_xy(unary_union(gdf.geometry.values), xx, yy)
