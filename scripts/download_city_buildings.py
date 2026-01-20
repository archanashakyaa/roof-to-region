"""
Download building footprints for any US city from OpenStreetMap.
Usage: python scripts/download_city_buildings.py --city houston
"""
import argparse
import json
import os

import requests

# City coordinates (same as NAIP script)
CITIES = {
    "austin": {"bbox": [-97.75, 30.26, -97.70, 30.30], "state": "TX"},
    "houston": {"bbox": [-95.38, 29.74, -95.33, 29.78], "state": "TX"},
    "dallas": {"bbox": [-96.82, 32.76, -96.77, 32.80], "state": "TX"},
    "los_angeles": {"bbox": [-118.26, 34.04, -118.21, 34.08], "state": "CA"},
    "san_francisco": {"bbox": [-122.42, 37.77, -122.37, 37.81], "state": "CA"},
    "seattle": {"bbox": [-122.35, 47.60, -122.30, 47.64], "state": "WA"},
    "phoenix": {"bbox": [-112.09, 33.44, -112.04, 33.48], "state": "AZ"},
    "denver": {"bbox": [-104.99, 39.73, -104.94, 39.77], "state": "CO"},
    "chicago": {"bbox": [-87.65, 41.87, -87.60, 41.91], "state": "IL"},
    "miami": {"bbox": [-80.21, 25.76, -80.16, 25.80], "state": "FL"},
    "atlanta": {"bbox": [-84.40, 33.74, -84.35, 33.78], "state": "GA"},
    "new_york": {"bbox": [-74.01, 40.71, -73.96, 40.75], "state": "NY"},
    "boston": {"bbox": [-71.08, 42.35, -71.03, 42.39], "state": "MA"},
}


def download_buildings(city_name):
    if city_name not in CITIES:
        print(f"❌ City '{city_name}' not found. Available: {list(CITIES.keys())}")
        return

    city = CITIES[city_name]
    bbox = city["bbox"]  # [west, south, east, north]
    
    # Overpass uses: south, west, north, east
    overpass_bbox = f"{bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]}"
    
    output_dir = f"data/cities/{city_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/{city_name}_buildings.geojson"

    print(f"🔍 Downloading buildings for {city_name.upper()}, {city['state']}...")
    print(f"   Bounding box: {overpass_bbox}")

    query = f"""
    [out:json][timeout:300];
    (
      way["building"]({overpass_bbox});
      relation["building"]({overpass_bbox});
    );
    out body;
    >;
    out skel qt;
    """

    print("📥 Querying Overpass API (may take 1-2 minutes)...")
    
    response = requests.post(
        "https://overpass-api.de/api/interpreter",
        data={"data": query},
        timeout=600
    )
    response.raise_for_status()
    data = response.json()

    print(f"   Received {len(data['elements'])} elements")

    # Convert to GeoJSON
    nodes = {}
    features = []

    for el in data["elements"]:
        if el["type"] == "node":
            nodes[el["id"]] = (el["lon"], el["lat"])
        elif el["type"] == "way" and "nodes" in el:
            coords = [nodes[nid] for nid in el["nodes"] if nid in nodes]
            if len(coords) >= 4:
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [coords]},
                    "properties": el.get("tags", {})
                })

    geojson = {"type": "FeatureCollection", "features": features}

    with open(output_path, "w") as f:
        json.dump(geojson, f)

    print(f"\n✅ Downloaded: {output_path}")
    print(f"   Buildings: {len(features)}")
    print(f"   Size: {os.path.getsize(output_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download building footprints for a US city")
    parser.add_argument("--city", required=True, help=f"City name: {list(CITIES.keys())}")
    args = parser.parse_args()
    
    download_buildings(args.city.lower().replace(" ", "_"))
