"""
Download Swimming Pool data from OpenStreetMap via Overpass API.
Pools are tagged as: leisure=swimming_pool
"""
import argparse
import json
import os
import time
import requests

# City bounding boxes (same as NAIP download)
CITIES = {
    "austin": [-97.75, 30.26, -97.70, 30.30],
    "houston": [-95.38, 29.74, -95.33, 29.78],
    "dallas": [-96.82, 32.76, -96.77, 32.80],
    "los_angeles": [-118.26, 34.04, -118.21, 34.08],
    "san_francisco": [-122.42, 37.77, -122.37, 37.81],
    "phoenix": [-112.09, 33.44, -112.04, 33.48],
    "miami": [-80.21, 25.76, -80.16, 25.80],
    "atlanta": [-84.40, 33.74, -84.35, 33.78],
}

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def download_pools(city_name, bbox=None):
    """Download swimming pool polygons from OSM"""
    
    if bbox is None:
        if city_name not in CITIES:
            print(f"❌ City '{city_name}' not found. Available: {list(CITIES.keys())}")
            return None
        bbox = CITIES[city_name]
    
    # Create output directory
    output_dir = f"data/labels/{city_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/pools.geojson"
    
    print(f"🏊 Downloading swimming pools for {city_name.upper()}...")
    print(f"   Bounding box: {bbox}")
    
    # Overpass query for swimming pools
    # leisure=swimming_pool captures most residential pools
    query = f"""
    [out:json][timeout:120];
    (
      way["leisure"="swimming_pool"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
      relation["leisure"="swimming_pool"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
    );
    out body;
    >;
    out skel qt;
    """
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"   Querying Overpass API (attempt {attempt + 1})...")
            response = requests.post(OVERPASS_URL, data={"data": query}, timeout=180)
            
            if response.status_code == 200:
                data = response.json()
                break
            elif response.status_code == 429:
                print(f"   Rate limited, waiting 30s...")
                time.sleep(30)
            else:
                print(f"   Error {response.status_code}, retrying...")
                time.sleep(10)
        except Exception as e:
            print(f"   Error: {e}")
            time.sleep(10)
    else:
        print("❌ Failed to download after retries")
        return None
    
    # Convert OSM data to GeoJSON
    elements = data.get("elements", [])
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    
    features = []
    for element in elements:
        if element["type"] == "way" and "nodes" in element:
            coords = [nodes[n] for n in element["nodes"] if n in nodes]
            if len(coords) >= 4:  # Valid polygon
                features.append({
                    "type": "Feature",
                    "properties": {
                        "osm_id": element["id"],
                        "class": "swimming_pool",
                        **element.get("tags", {})
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [coords]
                    }
                })
    
    geojson = {
        "type": "FeatureCollection",
        "features": features
    }
    
    with open(output_path, "w") as f:
        json.dump(geojson, f)
    
    print(f"✅ Downloaded {len(features)} swimming pools")
    print(f"   Saved: {output_path}")
    
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download swimming pools from OSM")
    parser.add_argument("--city", required=True, help=f"City name: {list(CITIES.keys())}")
    parser.add_argument("--bbox", nargs=4, type=float, help="Custom bbox: minlon minlat maxlon maxlat")
    args = parser.parse_args()
    
    bbox = args.bbox if args.bbox else None
    download_pools(args.city.lower().replace(" ", "_"), bbox)
