"""
Map tests (issue 3): the dashboard draws each ward on its own polygon.

The data use the 198-ward 2009-2022 BBMP delimitation, so the map must be the 198-ward layer
data/raw/BBMP_oldWards.geojson, joined on properties.WARD_NO. Checked: every data ward has exactly
one polygon, the names agree, no polygon is left without data, the simplified display geometry
stays on the original polygon, and the zone outlines contain their wards.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
import shapely
from shapely.geometry import shape

from conftest import ROOT, require_artefact

APP = ROOT / "dashboard" / "app.py"
GEOJSON = ROOT / "data" / "raw" / "BBMP_oldWards.geojson"


def load_app_module(name: str):
    """Import dashboard/app.py as a module (registered first: its dataclasses need it)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def normalise(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).casefold())
    s = re.sub(r"\bward\b", " ", s)
    return " ".join(s.split())


@pytest.fixture(scope="module")
def layer() -> dict:
    with open(GEOJSON, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def polygons(layer) -> dict[int, object]:
    return {int(f["properties"]["WARD_NO"]): shape(f["geometry"]) for f in layer["features"]}


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    from wardq.validation import read_result_csv
    return read_result_csv(require_artefact("results/ward_table.csv")).set_index("ward_no")


@pytest.fixture(scope="module")
def app():
    return load_app_module("wardq_dashboard_app_map")


@pytest.fixture(scope="module")
def data(app):
    return app.load_data()


@pytest.fixture(scope="module")
def geometry(app, data):
    return app.load_geometry(data.wards)


def test_dashboard_uses_the_198_ward_layer(app):
    assert app.C.GEOJSON.resolve() == GEOJSON.resolve()
    assert app.FEATURE_ID_KEY == "properties.WARD_NO"
    assert app.MAP_TITLE == "Bengaluru, 198 wards (2009-2022 delimitation)"
    assert "KGISWardNo" not in APP.read_text(encoding="utf-8")


def test_layer_has_198_unique_whole_ward_numbers(layer):
    nos = [f["properties"]["WARD_NO"] for f in layer["features"]]
    assert len(nos) == 198
    assert all(float(n).is_integer() for n in nos)
    assert sorted(int(n) for n in nos) == list(range(1, 199))


def test_every_data_ward_has_its_polygon_and_no_polygon_lacks_data(layer, table):
    geo_ids = {int(f["properties"]["WARD_NO"]) for f in layer["features"]}
    assert set(table.index) == geo_ids          # 198/198 matched, nothing left over


def test_geometry_loader_refuses_mismatched_wards_or_names(app, data):
    wards = data.wards.copy()
    wards.loc[45, "ward_name"] = "Somewhere Else"
    with pytest.raises(app.ArtefactError, match="names differ"):
        app.load_geometry(wards)
    with pytest.raises(app.ArtefactError, match="polygons without data"):
        app.load_geometry(data.wards.drop(index=198))
    assert app.normalise_name("Kempegowda Ward") == app.normalise_name("KEMPEGOWDA  ward.") == "kempegowda"


def test_ward_names_agree(layer, table):
    geo_names = {int(f["properties"]["WARD_NO"]): f["properties"]["WARD_NAME"] for f in layer["features"]}
    bad = [(w, n, geo_names[w]) for w, n in table["ward_name"].items() if normalise(n) != normalise(geo_names[w])]
    assert not bad, f"{len(bad)} ward names differ, e.g. {bad[:5]}"


def test_layer_names_agree_with_sources_independent_of_the_layer(layer):
    """Review VC-7: the data's ward names come from the layer itself, so the check above cannot catch a
    layer numbered differently. Here each layer name is compared with the Databook's and the public
    ward list's name of the same ward number (fuzzy: spellings differ); a layer shifted by one ward
    number fails for almost every ward."""
    from difflib import SequenceMatcher

    def key(s):
        return re.sub("[^a-z0-9]", "", str(s).lower()).replace("ward", "")

    db = pd.read_csv(ROOT / "data" / "reference" / "wqs2013_databook_categories.csv").set_index("ward no")["name"]
    wiki = pd.read_csv(ROOT / "data" / "reference" / "ward_zone_lookup.csv").set_index("ward no")["name_wiki"]
    geo = {int(f["properties"]["WARD_NO"]): f["properties"]["WARD_NAME"] for f in layer["features"]}

    def score(name, ward):
        return max(SequenceMatcher(None, key(name), key(db[ward])).ratio(),
                   SequenceMatcher(None, key(name), key(wiki[ward])).ratio())

    low = [(w, geo[w], db[w], wiki[w]) for w in sorted(geo) if score(geo[w], w) < 0.8]
    assert not low, f"layer names that match neither independent source: {low[:5]}"
    shifted = [w for w in sorted(geo) if w > 1 and score(geo[w - 1], w) >= 0.8]
    assert len(shifted) < 10


def test_display_geometry_matches_the_layer(geometry, polygons):
    feats = geometry.geojson["features"]
    assert sorted(f["properties"]["WARD_NO"] for f in feats) == list(range(1, 199))
    assert all(isinstance(f["properties"]["WARD_NO"], int) for f in feats)
    for f in feats:
        ward = f["properties"]["WARD_NO"]
        original, shown = polygons[ward], shape(f["geometry"])
        assert abs(shown.area - original.area) <= 0.005 * original.area, ward
        assert shown.buffer(1e-4).contains(original.representative_point()), ward
        assert geometry.names[ward] == f["properties"]["WARD_NAME"]


def test_zone_outlines_contain_their_wards(geometry, polygons, table):
    assert sorted(geometry.zone_lines) == sorted(table["zone"].unique()) and len(geometry.zone_lines) == 8
    for zone, wards in table.groupby("zone").groups.items():
        outline = shapely.union_all([polygons[w] for w in wards])
        for w in wards:
            assert outline.buffer(1e-6).contains(polygons[w].representative_point())
        others = [w for w in table.index if w not in set(wards)]
        assert not any(outline.contains(polygons[w].representative_point()) for w in others), zone


@pytest.mark.parametrize("variable", [
    "Official WQS 2013 (Janaagraha Databook)", "Water component, 2013", "Out-of-fold prediction (final model)",
    "Residual: official score minus out-of-fold prediction"])
def test_map_figure_joins_on_ward_no(app, data, geometry, table, variable):
    fig = app.map_figure(data, geometry, variable, selected=45, show_zones=True)
    chor = [t for t in fig.data if isinstance(t, go.Choropleth)]
    assert len(chor) == 1
    tr = chor[0]
    assert tr.featureidkey == "properties.WARD_NO"
    locs = np.asarray(tr.locations, dtype=int)
    assert sorted(locs) == list(range(1, 199))
    column = app.MAP_VARIABLES[variable][0]
    z = np.asarray(tr.z, dtype=float)
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z, table.loc[locs, column].to_numpy(dtype=float))
    geo_ids = {f["properties"]["WARD_NO"] for f in tr.geojson["features"]}
    assert set(locs) == geo_ids
    # offline basemap: geo subplot fitted to the wards, no tile layers
    assert fig.layout.geo.fitbounds == "locations" and fig.layout.geo.visible is False
    assert not any(type(t).__name__.endswith("map") or type(t).__name__.endswith("mapbox") for t in fig.data)


def test_selected_ward_outline_is_drawn_on_its_polygon(app, data, geometry, polygons):
    fig = app.map_figure(data, geometry, "Water component, 2013", selected=45, show_zones=False)
    lines = [t for t in fig.data if isinstance(t, go.Scattergeo)]
    assert len(lines) == 1
    pts = [(lo, la) for lo, la in zip(lines[0].lon, lines[0].lat) if lo is not None]
    poly = polygons[45].buffer(1e-4)
    assert all(poly.contains(shapely.Point(p)) for p in pts)
