"""
Download Solar Panel installations from OpenStreetMap via Overpass API.
Solar panels are tagged as: generator:source=solar or power=generator + generator:source=solar
"""
import argparse
import json
import os
import time
import requests

# City bounding boxes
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


def download_solar_panels(city_name, bbox=None):
    """Download solar panel installations from OSM"""
    
    if bbox is None:
        if city_name not in CITIES:
            print(f"❌ City '{city_name}' not found. Available: {list(CITIES.keys())}")
            return None
        bbox = CITIES[city_name]
    
    # Create output directory
    output_dir = f"data/labels/{city_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/solar_panels.geojson"
    
    print(f"☀️ Downloading solar panels for {city_name.upper()}...")
    print(f"   Bounding box: {bbox}")
    
    # Overpass query for solar panels
    # Multiple tags used for solar installations
    query = f"""
    [out:json][timeout:120];
    (
      way["generator:source"="solar"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
      way["power"="generator"]["generator:source"="solar"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
      way["building"="roof"]["generator:source"="solar"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
      relation["generator:source"="solar"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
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
                        "class": "solar_panel",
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
    
    print(f"✅ Downloaded {len(features)} solar panel installations")
    print(f"   Saved: {output_path}")
    
    # Note: OSM solar panel data is often sparse
    if len(features) < 10:
        print("\n⚠️  Note: OSM has limited solar panel data.")
        print("   For better training data, consider:")
        print("   1. Using synthetic labels from building roofs")
        print("   2. Manual annotation of visible panels in imagery")
        print("   3. Using spectral analysis (solar panels have distinct signatures)")
    
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download solar panels from OSM")
    parser.add_argument("--city", required=True, help=f"City name: {list(CITIES.keys())}")
    parser.add_argument("--bbox", nargs=4, type=float, help="Custom bbox: minlon minlat maxlon maxlat")
    args = parser.parse_args()
    
    bbox = args.bbox if args.bbox else None
    download_solar_panels(args.city.lower().replace(" ", "_"), bbox)
