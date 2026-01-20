"""
Download building footprints for Austin, TX area.
Uses Overpass API (OpenStreetMap) as a reliable free source.
"""
import json
import os
import time

import requests

# Austin downtown bounding box (matches our NAIP tile area roughly)
# Format: south, west, north, east
BBOX = "30.24,-97.78,30.32,-97.68"
OUTPUT_PATH = "data/labels/texas_buildings.geojson"

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

print("Downloading building footprints from OpenStreetMap (Overpass API)...")
print(f"Area: Austin, TX ({BBOX})")

# Overpass QL query for buildings
query = f"""
[out:json][timeout:300];
(
  way["building"]({BBOX});
  relation["building"]({BBOX});
);
out body;
>;
out skel qt;
"""

url = "https://overpass-api.de/api/interpreter"
print("Sending query to Overpass API (this may take 1-2 minutes)...")

response = requests.post(url, data={"data": query}, timeout=600)
response.raise_for_status()
data = response.json()

print(f"Received {len(data['elements'])} elements")

# Convert OSM data to GeoJSON
nodes = {}
ways = []

for el in data["elements"]:
    if el["type"] == "node":
        nodes[el["id"]] = (el["lon"], el["lat"])
    elif el["type"] == "way":
        ways.append(el)

features = []
for way in ways:
    if "nodes" not in way:
        continue
    coords = [nodes[nid] for nid in way["nodes"] if nid in nodes]
    if len(coords) < 4:
        continue
    # Close the polygon if needed
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    
    feature = {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [coords]
        },
        "properties": way.get("tags", {})
    }
    features.append(feature)

geojson = {
    "type": "FeatureCollection",
    "features": features
}

print(f"Converted to {len(features)} building polygons")

with open(OUTPUT_PATH, "w") as f:
    json.dump(geojson, f)

print(f"\n✅ Saved to {OUTPUT_PATH}")
print(f"   File size: {os.path.getsize(OUTPUT_PATH) / 1e6:.1f} MB")
print(f"   Buildings: {len(features)}")
