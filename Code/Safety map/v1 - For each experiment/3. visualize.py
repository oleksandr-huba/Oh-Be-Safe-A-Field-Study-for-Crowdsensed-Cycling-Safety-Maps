"""
Description:
    This script generates interactive OSM maps from cleaned CSV data representing OBS events. 
    It reads files from two input folders ("10s" and "20s"), groups nearby GPS points into clusters based on 
    configurable radius (10m, 15m, 20m) and visualizes them as color-coded circles on a map as green for safe 
    points and red for unsafe ones.

Main Steps:
    1. Read CSV files from predefined folders ("10s" and "20s")
    2. Extract geographic coordinates and cluster points within the specified radius
    3. Merge overlapping clusters and compute their central coordinates
    4. Generate OSM maps with visual markers for each cluster
    5. Save resulting HTML maps into subfolders ("10m", "15m", "20m") within the output directory
"""

from pathlib import Path
import csv, math, folium
from folium import Circle, Map
from folium.elements import MacroElement
from jinja2 import Template

INPUT_10S = r"D:\summer-of-research\STAI safety score\Safety map\Cleaned\10s"
INPUT_20S = r"D:\summer-of-research\STAI safety score\Safety map\Cleaned\20s"
OUTPUT_ROOT = r"D:\summer-of-research\STAI safety score\Safety map\Maps"

EARTH_R = 6371000
AREA_RADIUS = 10
COLOR_SAFE, COLOR_UNSAFE = "#90EE90", "#FFA07A"
TILES = "CartoDB positron"


def haversine(a, b, c, d):
    dlat, dlon = math.radians(c - a), math.radians(d - b)
    a, c = math.radians(a), math.radians(c)
    x = math.sin(dlat / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin(dlon / 2) ** 2
    return EARTH_R * 2 * math.atan2(math.sqrt(x), math.sqrt(1 - x))


def to_float(x):
    try: return float(x)
    except: return None


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def format_num(v):
    try: return f"{float(v):.2f}"
    except: return ""


def merge_clusters(clusters, merge_dist):
    merged = []
    while clusters:
        base = clusters.pop()
        group = [base]
        changed = True
        while changed:
            changed = False
            for c in clusters[:]:
                if any(haversine(a["lat"], a["lon"], c["lat"], c["lon"]) <= merge_dist for a in group):
                    group.append(c)
                    clusters.remove(c)
                    changed = True
        items = sum([g["items"] for g in group], [])
        lat = sum(x["lat"] for x in group) / len(group)
        lon = sum(x["lon"] for x in group) / len(group)
        merged.append({"lat": lat, "lon": lon, "items": items})
    return merged


def cluster_points(rows, group_radius):
    raw = []
    for r in rows:
        lat, lon = to_float(r.get("Latitude")), to_float(r.get("Longitude"))
        if lat and lon:
            raw.append({"lat": lat, "lon": lon, "items": [r]})
    return merge_clusters(raw, group_radius * 2)


class TileStyle(MacroElement):
    _template = Template("""
    {% macro script(this, kwargs) %}
    var s=document.createElement('style');
    s.innerHTML=`.leaflet-tile-pane{filter:brightness(1.1) saturate(0.9);}
                 .leaflet-container{background:#fff;}
                 .leaflet-popup-content{max-height:260px;overflow:auto;}`;
    document.head.appendChild(s);
    {% endmacro %}
    """)


def popup_html(group):
    any_unsafe = any(i.get("Safety","").lower()=="unsafe" for i in group["items"])
    badge = f"<b style='color:{'red' if any_unsafe else 'green'}'>{'unsafe' if any_unsafe else 'safe'}</b>"
    rows = ""
    for i in group["items"]:
        rows += f"<tr><td>{i.get('Timestamp','')}</td><td>{i.get('Right','')}</td><td>{i.get('Left','')}</td><td>{format_num(i.get('HR_delta_mean'))}</td></tr>"
    return f"<div>{badge}<table border=1 cellpadding=3 style='font-size:11px'><tr><th>Time</th><th>Right</th><th>Left</th><th>HRΔ</th></tr>{rows}</table></div>"


def render(csv_path, out_dir, radius):
    data = read_csv(csv_path)
    pts = [r for r in data if to_float(r.get("Latitude")) and to_float(r.get("Longitude"))]
    if not pts: return
    lat = sum(to_float(r["Latitude"]) for r in pts)/len(pts)
    lon = sum(to_float(r["Longitude"]) for r in pts)/len(pts)
    m = Map(location=[lat, lon], zoom_start=17, tiles=TILES)
    m.get_root().add_child(TileStyle())
    for c in cluster_points(pts, radius):
        any_unsafe = any(i.get("Safety","").lower()=="unsafe" for i in c["items"])
        color = COLOR_UNSAFE if any_unsafe else COLOR_SAFE
        Circle(
            location=(c["lat"], c["lon"]),
            radius=AREA_RADIUS,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.45,
            weight=2,
            popup=folium.Popup(popup_html(c), max_width=400)
        ).add_to(m)
    out_dir.mkdir(parents=True, exist_ok=True)
    m.save(str(out_dir / f"{csv_path.stem}.html"))


def process_folder(inp, out_root):
    for radius in [10, 15, 20]:
        sub_out = Path(out_root) / f"{radius}m"
        sub_out.mkdir(parents=True, exist_ok=True)
        for f in Path(inp).glob("*.csv"):
            render(f, sub_out, radius)


def main():
    process_folder(INPUT_10S, Path(OUTPUT_ROOT)/"10s")
    process_folder(INPUT_20S, Path(OUTPUT_ROOT)/"20s")
    print("Done")


if __name__ == "__main__":
    main()
