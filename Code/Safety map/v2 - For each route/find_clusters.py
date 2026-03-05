"""
Description:
-----
This script loads event data from experiment CSV files, groups events into
base clusters using a 10 meter distance rule, computes bounding circles
for those clusters and merges only directly overlapping circles into final
clusters without transitive merging.

It creates two interactive maps. The first map shows all events with 10 meter
circles. The second map shows final clusters as bounding circles organized into
layer controls.

Summary CSV with cluster statistics is also produced.

Workflow:
-----
1. The script reads all CSV files from a configured folder. Filenames must
   follow the ExpXX_final.csv pattern. Experiment IDs are extracted from
   filenames. The script loads latitude, longitude, safety and experiment
   ID columns

2. All events are combined into a single table and rows with invalid
   coordinates are removed

3. Base clusters are assigned by grouping any points within 10 meters.
   This stage uses transitive connectivity

4. Each base cluster receives a bounding circle. The center is the mean
   latitude and longitude. The radius is the maximum distance from the
   center to any point in the cluster

5. Clusters are merged only when their bounding circles directly overlap.
   Overlap occurs if the center distance is not greater than the sum of
   the two radii. Each base cluster can merge with one partner only. No
   chain or transitive merging is applied

6. Final clusters are rebuilt by collecting all points belonging to each
   merged group. The script computes a new center, bounding radius, point
   count, safe count, unsafe count and determines the cluster type

7. Summary CSV file is created with one row per final cluster containing
   center coordinates, event count, safety counts and experiment IDs

8. Map named visualized_events.html is created. It shows all events with
   10 meter circles. Clicking a circle displays the experiment ID

9. Map named visualized_clusters.html is created. It shows one bounding
   circle and one marker for each final cluster. Clusters are placed into
   four toggleable layers: safe clusters with two or more events, mixed
   clusters with two or more events, unsafe clusters with two or more
   events and single event clusters

10. Layer control is added so that cluster types can be shown or hidden
"""

import os
import re
import math
import pandas as pd
import folium

# Hardcoded paths
INPUT_FOLDER = r"D:\summer-of-research\STAI safety score\Safety map\v2 - For each route\prepared\route_5"
OUTPUT_FOLDER = r"D:\summer-of-research\STAI safety score\Safety map\v2 - For each route\clusters\route_5"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

MAP_EVENTS = os.path.join(OUTPUT_FOLDER, "visualized_events.html")
MAP_CLUSTERS = os.path.join(OUTPUT_FOLDER, "visualized_clusters.html")
CLUSTERS_CSV = os.path.join(OUTPUT_FOLDER, "clusters.csv")

# Regex for filenames
FILE_PATTERN = re.compile(r"Exp(\d+)_final\.csv", re.IGNORECASE)

# Event circle radius
POINT_RADIUS_M = 10
# Base cluster distance threshold (point-to-point, 10 m)
CLUSTER_DISTANCE_M = 10


def extract_exp_id(filename: str) -> int | None:
    m = FILE_PATTERN.match(filename)
    return int(m.group(1)) if m else None


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Distance in meters between two GPS points."""
    R = 6371000.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 2 * R * math.asin(math.sqrt(a))


def cluster_points(df: pd.DataFrame) -> pd.Series:
    """
    Base clustering: assign cluster IDs so that two points are in the same cluster
    if their distance <= CLUSTER_DISTANCE_M (10 m), using transitive connectivity.
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=int)

    lats = df["lat"].to_numpy()
    lons = df["lon"].to_numpy()

    cluster_id = [-1] * n
    current_cluster = 0

    for i in range(n):
        if cluster_id[i] != -1:
            continue

        cluster_id[i] = current_cluster
        stack = [i]

        while stack:
            k = stack.pop()
            for j in range(n):
                if cluster_id[j] != -1:
                    continue
                if (
                    haversine_m(lats[k], lons[k], lats[j], lons[j])
                    <= CLUSTER_DISTANCE_M
                ):
                    cluster_id[j] = current_cluster
                    stack.append(j)

        current_cluster += 1

    return pd.Series(cluster_id, index=df.index, name="cluster_id_primary")


def summarize_primary_cluster(g: pd.DataFrame) -> pd.Series:
    """
    For a base cluster: compute center and bounding radius (for merging step).
    """
    center_lat = g["lat"].mean()
    center_lon = g["lon"].mean()
    distances = g.apply(
        lambda r: haversine_m(center_lat, center_lon, r["lat"], r["lon"]),
        axis=1,
    )
    radius_m = distances.max()
    return pd.Series(
        {
            "center_lat": center_lat,
            "center_lon": center_lon,
            "radius_m": radius_m,
        }
    )


def summarize_final_cluster(g: pd.DataFrame) -> pd.Series:
    """
    For a merged cluster: compute center, radius, counts, and type.
    """
    center_lat = g["lat"].mean()
    center_lon = g["lon"].mean()
    distances = g.apply(
        lambda r: haversine_m(center_lat, center_lon, r["lat"], r["lon"]),
        axis=1,
    )
    radius_m = distances.max()

    n_points = len(g)
    safety_lower = g["safety"].astype(str).str.lower()
    n_safe = (safety_lower == "safe").sum()
    n_unsafe = (safety_lower == "unsafe").sum()

    if n_safe == n_points:
        cluster_type = "safe"
    elif n_unsafe == n_points:
        cluster_type = "unsafe"
    else:
        cluster_type = "mixed"

    experiment_ids = ",".join(sorted({str(x).zfill(2) for x in g["exp_id"].unique()}))

    return pd.Series(
        {
            "center_lat": center_lat,
            "center_lon": center_lon,
            "radius_m": radius_m,
            "n_points": n_points,
            "n_safe": n_safe,
            "n_unsafe": n_unsafe,
            "experiment_ids": experiment_ids,
            "cluster_type": cluster_type,
        }
    )


def main():
    # 1. Load all points
    all_data = []

    for fname in os.listdir(INPUT_FOLDER):
        if not fname.lower().endswith("_final.csv"):
            continue

        exp_id = extract_exp_id(fname)
        if exp_id is None:
            continue

        path = os.path.join(INPUT_FOLDER, fname)
        df = pd.read_csv(path)

        if not {"lat", "lon", "safety"}.issubset(df.columns):
            continue

        df["exp_id"] = exp_id
        df = df[["lat", "lon", "safety", "exp_id"]]
        all_data.append(df)

    if not all_data:
        print("No valid CSVs found.")
        return

    points = pd.concat(all_data, ignore_index=True)
    points["lat"] = pd.to_numeric(points["lat"], errors="coerce")
    points["lon"] = pd.to_numeric(points["lon"], errors="coerce")
    points = points.dropna(subset=["lat", "lon"])

    # 2. Base point clustering (10 m, transitive)
    points["cluster_id_primary"] = cluster_points(points)

    # 3. Compute primary cluster bounding circles (for merging)
    primary_stats = (
        points.drop(columns=["cluster_id_primary"])
        .groupby(points["cluster_id_primary"])
        .apply(summarize_primary_cluster)
        .reset_index()
        .rename(columns={"cluster_id_primary": "cluster_id_primary"})
    )

    # Build lookup dict: cluster_id_primary -> (center_lat, center_lon, radius_m)
    primary_stats = (
        primary_stats.rename(columns={"level_0": "cluster_id_primary"})
        if "level_0" in primary_stats.columns
        else primary_stats
    )
    primary_stats = (
        primary_stats.rename(columns={"index": "cluster_id_primary"})
        if "index" in primary_stats.columns
        else primary_stats
    )

    primary_stats = primary_stats.set_index("cluster_id_primary")
    primary_info = primary_stats.to_dict(orient="index")
    primary_ids = sorted(primary_info.keys())

    # 4. Non-transitive merging of overlapping cluster areas (pairs only)
    # If two base cluster circles overlap: merge them into one merged cluster
    # list of lists of primary ids; each element has size 1 or 2
    groups = []
    used = set()

    for cid in primary_ids:
        if cid in used:
            continue

        ci = primary_info[cid]
        center_i = (ci["center_lat"], ci["center_lon"])
        radius_i = ci["radius_m"]

        partner = None
        for cid2 in primary_ids:
            if cid2 <= cid or cid2 in used:
                continue
            cj = primary_info[cid2]
            center_j = (cj["center_lat"], cj["center_lon"])
            radius_j = cj["radius_m"]

            d = haversine_m(center_i[0], center_i[1], center_j[0], center_j[1])
            if d <= radius_i + radius_j:
                partner = cid2
                break

        if partner is not None:
            groups.append([cid, partner])
            used.add(cid)
            used.add(partner)
        else:
            groups.append([cid])
            used.add(cid)

    # Map each primary cluster id -> merged cluster id
    primary_to_merged = {}
    for merged_id, member_list in enumerate(groups):
        for cid in member_list:
            primary_to_merged[cid] = merged_id

    # Assign final cluster_id to each point
    points["cluster_id"] = points["cluster_id_primary"].map(primary_to_merged)

    # 5. Final cluster stats (after merging)
    cluster_stats = (
        points.drop(columns=["cluster_id", "cluster_id_primary"])
        .groupby(points["cluster_id"])
        .apply(summarize_final_cluster)
        .reset_index()
        .rename(columns={"cluster_id": "cluster_id"})
    )

    # Save CSV without cluster_id and radius/type columns
    csv_stats = cluster_stats.drop(columns=["cluster_id", "radius_m", "cluster_type"])
    csv_stats.to_csv(CLUSTERS_CSV, index=False)
    print(f"Cluster summary saved to: {CLUSTERS_CSV}")

    # 6. MAP 1: ALL EVENTS WITH 10m CIRCLES
    center_lat = points["lat"].mean()
    center_lon = points["lon"].mean()

    fmap_events = folium.Map(location=[center_lat, center_lon], zoom_start=14)

    def color_for_point(s):
        s = str(s).lower()
        if s == "safe":
            return "green"
        if s == "unsafe":
            return "red"
        return "blue"

    for _, row in points.iterrows():
        popup = f"Experiment: {int(row['exp_id']):02d}"
        folium.Circle(
            location=[row["lat"], row["lon"]],
            radius=POINT_RADIUS_M,
            color=color_for_point(row["safety"]),
            fill=True,
            fill_opacity=0.5,
            popup=popup,
        ).add_to(fmap_events)

    fmap_events.save(MAP_EVENTS)
    print(f"Event map saved to: {MAP_EVENTS}")

    # 7. MAP 2: CLUSTER BOUNDING CIRCLES WITH FILTERS
    fmap_clusters = folium.Map(location=[center_lat, center_lon], zoom_start=14)

    # Overlay groups:
    fg_safe_multi = folium.FeatureGroup(name="Safe clusters (≥2 events)", show=True)
    fg_mixed_multi = folium.FeatureGroup(name="Mixed clusters (≥2 events)", show=True)
    fg_unsafe_multi = folium.FeatureGroup(name="Unsafe clusters (≥2 events)", show=True)
    fg_singletons = folium.FeatureGroup(name="Singleton clusters (1 event)", show=True)

    for _, row in cluster_stats.iterrows():
        latc = row["center_lat"]
        lonc = row["center_lon"]
        radius = row["radius_m"]
        n_points = int(row["n_points"])
        n_safe = int(row["n_safe"])
        n_unsafe = int(row["n_unsafe"])
        cluster_type = row["cluster_type"]
        experiment_ids = row["experiment_ids"]

        popup = (
            f"<b>Cluster</b><br>"
            f"Lat: {latc:.6f}<br>"
            f"Lon: {lonc:.6f}<br><br>"
            f"Points: {n_points}<br>"
            f"Safe: {n_safe}<br>"
            f"Unsafe: {n_unsafe}<br>"
            f"Experiments: {experiment_ids}"
        )

        # Choose group and color
        if n_points == 1:
            group = fg_singletons
            color = "green" if cluster_type == "safe" else "red"
        else:
            if cluster_type == "safe":
                group = fg_safe_multi
                color = "green"
            elif cluster_type == "unsafe":
                group = fg_unsafe_multi
                color = "red"
            else:
                group = fg_mixed_multi
                color = "orange"

        # Bounding circle
        folium.Circle(
            location=[latc, lonc],
            radius=radius,
            color=color,
            fill=True,
            fill_opacity=0.25,
            popup=popup,
        ).add_to(group)

        # Center marker
        folium.Marker(
            location=[latc, lonc], popup=popup, icon=folium.Icon(color=color)
        ).add_to(group)

    # Add groups to map
    fg_safe_multi.add_to(fmap_clusters)
    fg_mixed_multi.add_to(fmap_clusters)
    fg_unsafe_multi.add_to(fmap_clusters)
    fg_singletons.add_to(fmap_clusters)

    folium.LayerControl().add_to(fmap_clusters)

    fmap_clusters.save(MAP_CLUSTERS)
    print(f"Cluster center map saved to: {MAP_CLUSTERS}")


if __name__ == "__main__":
    main()
