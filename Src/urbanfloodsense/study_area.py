"""Read open vector layers for the study-area map."""

import geopandas as gpd


def read_network(path, crs):
    """Return point nodes and link polylines in the computational grid CRS."""
    nodes = (
        gpd.read_file(path, layer="nodes")
        .to_crs(crs)
        .set_index("id", verify_integrity=True)
    )
    links = (
        gpd.read_file(path, layer="links")
        .to_crs(crs)
        .set_index("id", verify_integrity=True)
    )
    nodes["type"], links["type"] = nodes["type"].astype(str), links["type"].astype(str)
    nodes["x"], nodes["y"] = nodes.geometry.x, nodes.geometry.y
    return nodes, links, links.geometry


def load_context(path):
    """Read locator-map countries and island groups in WGS 84."""
    return tuple(
        gpd.read_file(path, layer=layer).to_crs(4326)
        for layer in ("countries", "islands")
    )
