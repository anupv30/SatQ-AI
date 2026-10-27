import time
from typing import Dict, Any, List, Optional, Tuple
from app.schemas.payloads import BoundingBox


class ExportService:
    """Geospatial Export Service for SatQ AI.

    Exports detected spatial evidence, change difference polygons, and spectral metadata
    into standard RFC 7946 GeoJSON FeatureCollections with real-world WGS84 coordinates.
    """

    @classmethod
    def generate_geojson(
        cls,
        bounding_boxes: List[Dict[str, Any]],
        task: str = "CHANGE_DETECTION",
        origin_lon: float = -122.4194,
        origin_lat: float = 37.7749,
        lon_span: float = 0.02,
        lat_span: float = 0.02,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        metadata = metadata or {}
        features = []

        # Extract Affine Transform matrix or Bounds if provided in metadata
        transform = metadata.get("transform")  # [a, b, c, d, e, f]
        bounds = metadata.get("bounds")        # [left, bottom, right, top]
        dims = metadata.get("dimensions", {"width": 1024, "height": 1024})
        img_w = float(dims.get("width") or 1024)
        img_h = float(dims.get("height") or 1024)
        crs = metadata.get("crs", "EPSG:4326 (WGS 84)")

        def pixel_to_geo(px: float, py: float) -> Tuple[float, float]:
            """Transforms image pixel coordinates (col, row) to geographic coordinates (lon, lat)."""
            if transform and len(transform) >= 6:
                # Affine transformation: X = a*col + b*row + c, Y = d*col + e*row + f
                a, b, c, d, e, f = transform[:6]
                geo_x = a * px + b * py + c
                geo_y = d * px + e * py + f
                return round(geo_x, 6), round(geo_y, 6)
            elif bounds and len(bounds) >= 4:
                left, bottom, right, top = bounds[:4]
                nx = px / img_w
                ny = py / img_h
                geo_x = left + nx * (right - left)
                geo_y = top - ny * (top - bottom)
                return round(geo_x, 6), round(geo_y, 6)
            else:
                nx = px / img_w
                ny = py / img_h
                geo_x = origin_lon + (nx * lon_span)
                geo_y = origin_lat - (ny * lat_span)
                return round(geo_x, 6), round(geo_y, 6)

        for idx, box_item in enumerate(bounding_boxes):
            label = box_item.get("label", f"Detected Region {idx+1}")
            box = box_item.get("box", [0, 0, 1000, 1000])
            conf = float(box_item.get("confidence", 0.95))
            polygon_pts = box_item.get("polygon")  # Optional exact SAM 2 polygon points [[px, py], ...]

            x1, y1, x2, y2 = box
            # Standardize scale to pixel coordinates
            scale = 1000.0 if (x2 > 100 or y2 > 100 or x1 > 100 or y1 > 100) else 100.0
            px1 = (x1 / scale) * img_w
            py1 = (y1 / scale) * img_h
            px2 = (x2 / scale) * img_w
            py2 = (y2 / scale) * img_h

            if polygon_pts and len(polygon_pts) >= 3:
                geo_ring = [list(pixel_to_geo(pt[0], pt[1])) for pt in polygon_pts]
                if geo_ring[0] != geo_ring[-1]:
                    geo_ring.append(geo_ring[0])
                coordinates = [geo_ring]
            else:
                p_tl = pixel_to_geo(px1, py1)
                p_tr = pixel_to_geo(px2, py1)
                p_br = pixel_to_geo(px2, py2)
                p_bl = pixel_to_geo(px1, py2)
                coordinates = [[
                    [p_bl[0], p_bl[1]],
                    [p_br[0], p_br[1]],
                    [p_tr[0], p_tr[1]],
                    [p_tl[0], p_tl[1]],
                    [p_bl[0], p_bl[1]]  # Close linear ring
                ]]

            # Derive ecological category
            lbl_lower = label.lower()
            category = "Surface Change"
            if "water" in lbl_lower or "flood" in lbl_lower or "river" in lbl_lower:
                category = "Hydrological / Water Expansion"
            elif "vegetation" in lbl_lower or "canopy" in lbl_lower or "forest" in lbl_lower:
                category = "Biomass / Vegetation Dynamics"
            elif "urban" in lbl_lower or "construction" in lbl_lower or "building" in lbl_lower:
                category = "Anthropogenic / Urban Infrastructure"
            elif "solar" in lbl_lower or "photovoltaic" in lbl_lower:
                category = "Energy / Solar Infrastructure"

            features.append({
                "type": "Feature",
                "id": f"satq-feature-{idx+1}",
                "properties": {
                    "label": label,
                    "category": category,
                    "confidence_score": conf,
                    "task": task,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "sensor_constellation": metadata.get("sensor", "WorldView-3 Optical / Multispectral"),
                    "spatial_resolution": metadata.get("spatial_resolution", "0.5m / pixel"),
                    "crs": crs,
                    "foundation_model": "Grounding DINO + SAM 2 / Prithvi-EO-2.0 / Siam-Swin",
                    "georeferencing": "Affine Transform (GeoTIFF)" if transform else "Geographic Origin Span"
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": coordinates
                }
            })

        return {
            "type": "FeatureCollection",
            "crs": {
                "type": "name",
                "properties": {
                    "name": "urn:ogc:def:crs:OGC:1.3:CRS84"
                }
            },
            "features": features,
            "metadata": {
                "generated_by": "SatQ AI Autonomous Remote-Sensing Orchestrator",
                "feature_count": len(features),
                "task": task,
                "georeferenced": bool(transform or bounds),
                "crs": crs
            }
        }
