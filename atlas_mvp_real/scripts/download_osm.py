"""Download Manhattan midtown road network via osmnx."""
import osmnx as ox
import pickle

# Manhattan midtown: 59th St ~ 34th St (N-S), 5th Ave ~ 9th Ave (E-W)
# Approx bounding box
north, south = 40.764, 40.748
east, west = -73.973, -73.994

print("Downloading road network for Manhattan midtown...")
G = ox.graph_from_bbox(bbox=(west, south, east, north), network_type="drive")

print(f"Downloaded: {len(G.nodes)} nodes, {len(G.edges)} edges")

out_path = "data/midtown_road_network.pkl"
with open(out_path, "wb") as f:
    pickle.dump(G, f)
print(f"Saved to {out_path}")
