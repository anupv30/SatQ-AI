import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import { MapContainer, TileLayer, GeoJSON, Marker, Popup, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import 'leaflet-draw';
import 'leaflet-draw/dist/leaflet.draw.css';
import {
  Search,
  X,
  MapPin,
  Compass,
  Crosshair,
  Loader2,
  Navigation,
  Globe,
  Layers
} from 'lucide-react';
import LandCoverLegend, { matchCategory, LAND_COVER_CATEGORIES } from './LandCoverLegend';

/**
 * SatQueryMap — Interactive Leaflet Map with Drawing, Search & Coordinates HUD
 * 
 * Features:
 * - Esri World Imagery satellite basemap
 * - Leaflet Draw toolbar for BBOX rectangle drawing
 * - Real-time Location / State Search & Fast Geocoding Zoom (OSM Nominatim + Lat/Lon jump)
 * - Quick State / Region Preset Chips for single-click navigation
 * - Live Coordinates HUD (Cursor Lat/Lon, Map Center Lat/Lon, Zoom level, CRS)
 * - GeoJSON FeatureCollection overlay rendering with semi-transparent red highlight
 * - Callbacks: onBboxDrawn(bbox) where bbox = [ymin, xmin, ymax, xmax]
 */

// Fix Leaflet default marker icons (common Vite/Webpack issue)
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-shadow.png',
});

// Custom glowing target pin for searched locations
const searchPinIcon = L.divIcon({
  className: 'search-target-pin',
  html: `
    <div style="position: relative; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center;">
      <div style="position: absolute; width: 28px; height: 28px; border-radius: 50%; background: rgba(239, 68, 68, 0.35); animation: ping 1.5s cubic-bezier(0, 0, 0.2, 1) infinite;"></div>
      <div style="width: 14px; height: 14px; border-radius: 50%; background: #ef4444; border: 2.5px solid #ffffff; box-shadow: 0 0 10px rgba(239, 68, 68, 0.8);"></div>
    </div>
  `,
  iconSize: [28, 28],
  iconAnchor: [14, 14],
  popupAnchor: [0, -14],
});

const ESRI_WORLD_IMAGERY_URL = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
const ESRI_ATTRIBUTION = 'Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community';

// Quick Jump State / Region Preset Chips
const QUICK_REGIONS = [
  { name: 'Karnataka', query: 'Karnataka, India' },
  { name: 'Maharashtra', query: 'Maharashtra, India' },
  { name: 'Tamil Nadu', query: 'Tamil Nadu, India' },
  { name: 'Gujarat', query: 'Gujarat, India' },
  { name: 'Kerala', query: 'Kerala, India' },
  { name: 'Delhi NCR', query: 'Delhi, India' },
  { name: 'California', query: 'California, USA' },
  { name: 'Dubai', query: 'Dubai, UAE' },
];

// ---------------------------------------------------------------------------
// Leaflet Draw Control Sub-Component
// ---------------------------------------------------------------------------

function DrawControl({ onBboxDrawn }) {
  const map = useMap();
  const drawnItemsRef = useRef(null);

  useEffect(() => {
    if (!map) return;

    const drawnItems = new L.FeatureGroup();
    drawnItemsRef.current = drawnItems;
    map.addLayer(drawnItems);

    const drawControl = new L.Control.Draw({
      position: 'topright',
      draw: {
        rectangle: {
          shapeOptions: {
            color: '#ef4444',
            weight: 2,
            fillOpacity: 0.15,
            fillColor: '#ef4444',
          },
        },
        polygon: false,
        circle: false,
        circlemarker: false,
        marker: false,
        polyline: false,
      },
      edit: {
        featureGroup: drawnItems,
        remove: true,
      },
    });

    map.addControl(drawControl);

    // Normalize longitude to [-180, 180]
    const normalizeLng = (lng) => ((lng % 360) + 540) % 360 - 180;

    const extractBbox = (layer) => {
      const bounds = layer.getBounds();
      return [
        bounds.getSouth(),              // ymin (latitude)
        normalizeLng(bounds.getWest()), // xmin
        bounds.getNorth(),              // ymax
        normalizeLng(bounds.getEast()), // xmax
      ];
    };

    const onCreated = (e) => {
      drawnItems.clearLayers();
      const layer = e.layer;
      drawnItems.addLayer(layer);
      onBboxDrawn(extractBbox(layer));
    };

    const onDeleted = () => {
      onBboxDrawn(null);
    };

    const onEdited = (e) => {
      const layers = e.layers;
      layers.eachLayer((layer) => {
        onBboxDrawn(extractBbox(layer));
      });
    };

    map.on(L.Draw.Event.CREATED, onCreated);
    map.on(L.Draw.Event.DELETED, onDeleted);
    map.on(L.Draw.Event.EDITED, onEdited);

    return () => {
      map.off(L.Draw.Event.CREATED, onCreated);
      map.off(L.Draw.Event.DELETED, onDeleted);
      map.off(L.Draw.Event.EDITED, onEdited);
      map.removeControl(drawControl);
      map.removeLayer(drawnItems);
    };
  }, [map, onBboxDrawn]);

  return null;
}

// ---------------------------------------------------------------------------
// Map Controller & Coordinates Tracker Sub-Component
// ---------------------------------------------------------------------------

function MapController({ onCoordsUpdate, searchTarget, defaultCenter, defaultZoom }) {
  const map = useMap();

  // Track map move & mouse move for live coordinate HUD
  useEffect(() => {
    if (!map) return;

    const handleMouseMove = (e) => {
      const lat = e.latlng.lat;
      const lng = ((e.latlng.lng % 360) + 540) % 360 - 180;
      onCoordsUpdate((prev) => ({
        ...prev,
        cursor: { lat, lng }
      }));
    };

    const handleMouseOut = () => {
      onCoordsUpdate((prev) => ({
        ...prev,
        cursor: null
      }));
    };

    const handleMove = () => {
      const center = map.getCenter();
      const lat = center.lat;
      const lng = ((center.lng % 360) + 540) % 360 - 180;
      const zoom = map.getZoom();
      onCoordsUpdate((prev) => ({
        ...prev,
        center: { lat, lng },
        zoom
      }));
    };

    map.on('mousemove', handleMouseMove);
    map.on('mouseout', handleMouseOut);
    map.on('moveend', handleMove);
    map.on('zoomend', handleMove);

    // Initialize center coords
    handleMove();

    return () => {
      map.off('mousemove', handleMouseMove);
      map.off('mouseout', handleMouseOut);
      map.off('moveend', handleMove);
      map.off('zoomend', handleMove);
    };
  }, [map, onCoordsUpdate]);

  // Handle Search Zoom & Navigation Command
  useEffect(() => {
    if (!map || !searchTarget) return;

    try {
      if (searchTarget.bbox && searchTarget.bbox.length === 4) {
        const [south, north, west, east] = searchTarget.bbox.map(parseFloat);
        map.fitBounds(
          [
            [south, west],
            [north, east]
          ],
          { padding: [50, 50], maxZoom: 15, duration: 1.5 }
        );
      } else if (searchTarget.lat && searchTarget.lon) {
        const lat = parseFloat(searchTarget.lat);
        const lon = parseFloat(searchTarget.lon);
        map.flyTo([lat, lon], searchTarget.zoom || 12, { duration: 1.5 });
      }
    } catch (err) {
      console.warn('[MapController] Zoom failed:', err);
    }
  }, [map, searchTarget]);

  return null;
}

// ---------------------------------------------------------------------------
// GeoJSON Result Styling & Fit Bounds Sub-Components
// ---------------------------------------------------------------------------

const getCategoryColor = (catId) => {
  const found = LAND_COVER_CATEGORIES.find((c) => c.id === catId);
  return found ? found.color : '#ef4444';
};

const getFeatureStyle = (feature, selectedCategory) => {
  const catId = matchCategory(feature?.properties?.class || feature?.properties?.label || '');
  const color = getCategoryColor(catId);

  if (selectedCategory) {
    if (catId === selectedCategory) {
      return {
        fillColor: color,
        fillOpacity: 0.70,
        color: '#ffffff',
        weight: 3.5,
        opacity: 1.0,
      };
    } else {
      return {
        fillColor: color,
        fillOpacity: 0.05,
        color: '#52525b',
        weight: 1,
        opacity: 0.15,
      };
    }
  }

  return {
    fillColor: color,
    fillOpacity: 0.45,
    color: color,
    weight: 2,
    opacity: 0.9,
  };
};

function onEachFeature(feature, layer) {
  if (feature.properties) {
    const label = feature.properties.label || 'Detection Zone';
    const cls = feature.properties.class || '';
    const conf = feature.properties.confidence
      ? `${(feature.properties.confidence * 100).toFixed(1)}%`
      : '';
    const area = feature.properties.area_km2 ? `${feature.properties.area_km2} km²` : '';
    const catId = matchCategory(cls || label);
    const catColor = getCategoryColor(catId);
    
    let popupContent = `
      <div style="font-family: 'Inter', sans-serif; padding: 4px; min-width: 140px;">
        <strong style="font-size: 13px; color: ${catColor};">${label}</strong>
        ${cls ? `<br/><span style="font-size: 11px; color: #d4d4d8;">Class: <b style="color: #fff;">${cls}</b></span>` : ''}
        ${conf ? `<br/><span style="font-size: 11px; color: #d4d4d8;">Confidence: <b style="color: #10b981;">${conf}</b></span>` : ''}
        ${area ? `<br/><span style="font-size: 11px; color: #d4d4d8;">Area: <b style="color: #38bdf8;">${area}</b></span>` : ''}
      </div>
    `;

    if (feature.properties.change_type) {
      popupContent += `
        <div style="font-size: 11px; color: #f59e0b; margin-top: 4px; font-weight: 500;">
          Δ ${feature.properties.change_type} (${feature.properties.change_magnitude}%)
        </div>
      `;
    }

    layer.bindPopup(popupContent);
  }
}

function FitBoundsToGeoJSON({ geojson }) {
  const map = useMap();

  useEffect(() => {
    if (geojson && geojson.features && geojson.features.length > 0) {
      try {
        const geoLayer = L.geoJSON(geojson);
        const bounds = geoLayer.getBounds();
        if (bounds.isValid()) {
          map.fitBounds(bounds, { padding: [40, 40], maxZoom: 16 });
        }
      } catch (e) {
        // Silently handle
      }
    }
  }, [geojson, map]);

  return null;
}

// ---------------------------------------------------------------------------
// Main SatQueryMap Component
// ---------------------------------------------------------------------------

export default function SatQueryMap({ 
  onBboxDrawn, 
  geojsonData, 
  selectedCategory = null, 
  onSelectCategory = null,
  answerText = '',
  showLegend = true
}) {
  const defaultCenter = [20.5937, 78.9629]; // India center
  const defaultZoom = 5;

  // Local category filter fallback if not controlled by parent
  const [internalCategory, setInternalCategory] = useState(null);
  const activeCategory = onSelectCategory ? selectedCategory : internalCategory;
  const handleCategoryChange = onSelectCategory || setInternalCategory;

  // Search state
  const [searchQuery, setSearchQuery] = useState('');
  const [isSearching, setIsSearching] = useState(false);
  const [searchResults, setSearchResults] = useState([]);
  const [showResults, setShowResults] = useState(false);
  const [searchTarget, setSearchTarget] = useState(null);
  const [selectedPlaceName, setSelectedPlaceName] = useState(null);

  // Map Coordinates Tracker state
  const [coords, setCoords] = useState({
    cursor: null,
    center: { lat: defaultCenter[0], lng: defaultCenter[1] },
    zoom: defaultZoom
  });

  const searchInputRef = useRef(null);
  const searchTimeoutRef = useRef(null);

  const handleBboxDrawn = useCallback((bbox) => {
    if (onBboxDrawn) onBboxDrawn(bbox);
  }, [onBboxDrawn]);

  const geojsonKey = useMemo(() => {
    if (!geojsonData) return 'empty';
    return JSON.stringify(geojsonData).substring(0, 100) + Date.now();
  }, [geojsonData]);

  // Search geocoding executor (Nominatim OpenStreetMap + Lat/Lon parsing)
  const executeSearch = useCallback(async (queryText) => {
    const q = queryText.trim();
    if (!q) return;

    // Check if query is coordinate string (e.g. "12.9716, 77.5946" or "12.97 77.59")
    const coordMatch = q.match(/^(-?\d+(\.\d+)?)[,\s]+(-?\d+(\.\d+)?)$/);
    if (coordMatch) {
      const lat = parseFloat(coordMatch[1]);
      const lon = parseFloat(coordMatch[3]);
      if (lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180) {
        setSearchTarget({ lat, lon, zoom: 13 });
        setSelectedPlaceName(`Coordinates: ${lat.toFixed(4)}°, ${lon.toFixed(4)}°`);
        setShowResults(false);
        return;
      }
    }

    setIsSearching(true);
    try {
      const url = `https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(q)}&limit=5`;
      const res = await fetch(url, {
        headers: { 'Accept-Language': 'en' }
      });
      if (res.ok) {
        const data = await res.json();
        setSearchResults(data || []);
        setShowResults(true);

        // If direct enter pressed and exact match found, jump immediately
        if (data && data.length > 0) {
          const top = data[0];
          setSearchTarget({
            lat: parseFloat(top.lat),
            lon: parseFloat(top.lon),
            bbox: top.boundingbox,
            zoom: top.type === 'administrative' || top.type === 'state' ? 7 : 12
          });
          setSelectedPlaceName(top.display_name.split(',')[0]);
        }
      }
    } catch (err) {
      console.warn('[SatQueryMap] Geocoding failed:', err);
    } finally {
      setIsSearching(false);
    }
  }, []);

  // Handle Search Input Change with live debouncing
  const handleInputChange = (e) => {
    const val = e.target.value;
    setSearchQuery(val);

    if (searchTimeoutRef.current) {
      clearTimeout(searchTimeoutRef.current);
    }

    if (val.trim().length >= 3) {
      searchTimeoutRef.current = setTimeout(() => {
        executeSearch(val);
      }, 500);
    } else {
      setSearchResults([]);
      setShowResults(false);
    }
  };

  const handleSelectResult = (result) => {
    setSearchTarget({
      lat: parseFloat(result.lat),
      lon: parseFloat(result.lon),
      bbox: result.boundingbox,
      zoom: result.type === 'state' || result.type === 'administrative' ? 7 : 13
    });
    setSelectedPlaceName(result.display_name.split(',')[0]);
    setSearchQuery(result.display_name.split(',')[0]);
    setShowResults(false);
  };

  const handleQuickRegionJump = (region) => {
    setSearchQuery(region.name);
    executeSearch(region.query);
  };

  const handleClearSearch = () => {
    setSearchQuery('');
    setSearchResults([]);
    setShowResults(false);
    setSearchTarget(null);
    setSelectedPlaceName(null);
  };

  // Helper to format lat/lng into clean directional strings
  const formatCoord = (val, isLat) => {
    if (val === null || val === undefined || isNaN(val)) return '--';
    const num = Math.abs(val).toFixed(4);
    if (isLat) {
      return `${num}° ${val >= 0 ? 'N' : 'S'}`;
    }
    return `${num}° ${val >= 0 ? 'E' : 'W'}`;
  };

  return (
    <div className="satquery-map-container relative w-full rounded-xl overflow-hidden border border-neutral-800 bg-neutral-950 flex flex-col" style={{ height: '100%', minHeight: '520px' }}>
      
      {/* ─── TOP SEARCH & FAST ZOOM OVERLAY ─── */}
      <div className="absolute top-3 left-12 right-14 z-[1000] pointer-events-auto space-y-1.5 max-w-xl">
        <div className="relative flex items-center">
          <div className="absolute left-3.5 text-neutral-400 pointer-events-none">
            {isSearching ? (
              <Loader2 className="w-4 h-4 text-red-500 animate-spin" />
            ) : (
              <Search className="w-4 h-4 text-neutral-400" />
            )}
          </div>

          <input
            ref={searchInputRef}
            type="text"
            value={searchQuery}
            onChange={handleInputChange}
            onKeyDown={(e) => e.key === 'Enter' && executeSearch(searchQuery)}
            placeholder="Search state, city, region or coordinates (e.g. Karnataka, California, 13.08, 80.27)..."
            className="w-full pl-10 pr-20 py-2.5 bg-neutral-950/90 backdrop-blur-md border border-neutral-700/80 hover:border-neutral-600 focus:border-red-500/80 rounded-xl text-xs font-mono text-white placeholder:text-neutral-500 shadow-2xl focus:outline-none focus:ring-1 focus:ring-red-500/30 transition-all"
          />

          <div className="absolute right-2.5 flex items-center space-x-1">
            {searchQuery && (
              <button
                onClick={handleClearSearch}
                className="p-1 hover:bg-neutral-800 text-neutral-400 hover:text-white rounded-md transition-colors"
                title="Clear search"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
            <button
              onClick={() => executeSearch(searchQuery)}
              className="px-2.5 py-1 bg-red-600 hover:bg-red-500 text-white rounded-lg text-[10px] font-mono font-semibold transition-colors shadow-sm"
            >
              Zoom
            </button>
          </div>
        </div>

        {/* Autocomplete Results Dropdown */}
        {showResults && searchResults.length > 0 && (
          <div className="bg-neutral-950/95 backdrop-blur-md border border-neutral-800 rounded-xl shadow-2xl overflow-hidden divide-y divide-neutral-900 max-h-60 overflow-y-auto">
            {searchResults.map((item, idx) => (
              <button
                key={idx}
                onClick={() => handleSelectResult(item)}
                className="w-full px-3.5 py-2.5 text-left flex items-start space-x-2.5 hover:bg-neutral-900/80 transition-colors text-xs font-mono group"
              >
                <MapPin className="w-3.5 h-3.5 text-red-500 flex-shrink-0 mt-0.5 group-hover:scale-110 transition-transform" />
                <div className="min-w-0 flex-1">
                  <div className="text-white font-medium truncate">{item.display_name.split(',')[0]}</div>
                  <div className="text-[10px] text-neutral-500 truncate">{item.display_name}</div>
                </div>
                {item.type && (
                  <span className="px-1.5 py-0.5 rounded text-[9px] bg-neutral-900 text-neutral-400 border border-neutral-800 uppercase flex-shrink-0">
                    {item.type}
                  </span>
                )}
              </button>
            ))}
          </div>
        )}

        {/* Quick-Jump Region Chips */}
        <div className="flex items-center space-x-1.5 overflow-x-auto no-scrollbar py-0.5">
          <span className="text-[10px] font-mono text-neutral-400 flex items-center gap-1 flex-shrink-0 bg-neutral-950/80 px-2 py-0.5 rounded-md border border-neutral-850">
            <Compass className="w-3 h-3 text-red-400" />
            Quick:
          </span>
          {QUICK_REGIONS.map((reg) => (
            <button
              key={reg.name}
              onClick={() => handleQuickRegionJump(reg)}
              className="px-2 py-0.5 bg-neutral-950/85 hover:bg-neutral-900 border border-neutral-800 hover:border-red-500/50 text-neutral-300 hover:text-white rounded-md text-[10px] font-mono transition-all flex-shrink-0 backdrop-blur-sm"
            >
              {reg.name}
            </button>
          ))}
        </div>
      </div>

      {/* ─── LEAFLET MAP CONTAINER ─── */}
      <div className="flex-1 w-full h-full">
        <MapContainer
          center={defaultCenter}
          zoom={defaultZoom}
          className="w-full h-full"
          style={{ height: '100%', width: '100%', background: '#09090b' }}
          zoomControl={true}
        >
          {/* Esri World Imagery Satellite Basemap */}
          <TileLayer
            url={ESRI_WORLD_IMAGERY_URL}
            attribution={ESRI_ATTRIBUTION}
            maxZoom={19}
          />

          {/* Drawing Controls for BBOX */}
          <DrawControl onBboxDrawn={handleBboxDrawn} />

          {/* Map Event Controller & Coordinate Tracker */}
          <MapController
            onCoordsUpdate={setCoords}
            searchTarget={searchTarget}
            defaultCenter={defaultCenter}
            defaultZoom={defaultZoom}
          />

          {/* Searched Location Target Pin Marker */}
          {searchTarget && searchTarget.lat && searchTarget.lon && (
            <Marker
              position={[parseFloat(searchTarget.lat), parseFloat(searchTarget.lon)]}
              icon={searchPinIcon}
            >
              <Popup>
                <div style={{ fontFamily: 'Inter, sans-serif', padding: '2px 4px' }}>
                  <strong style={{ fontSize: '12px', color: '#ef4444' }}>{selectedPlaceName || 'Searched Location'}</strong>
                  <div style={{ fontSize: '10px', color: '#a1a1aa', marginTop: '2px' }}>
                    {formatCoord(parseFloat(searchTarget.lat), true)}, {formatCoord(parseFloat(searchTarget.lon), false)}
                  </div>
                </div>
              </Popup>
            </Marker>
          )}

          {/* GeoJSON Result Overlay with Dynamic Category Highlighting */}
          {geojsonData && geojsonData.features && geojsonData.features.length > 0 && (
            <>
              <GeoJSON
                key={`${geojsonKey}-${activeCategory || 'all'}`}
                data={geojsonData}
                style={(feature) => getFeatureStyle(feature, activeCategory)}
                onEachFeature={onEachFeature}
              />
              <FitBoundsToGeoJSON geojson={geojsonData} />
            </>
          )}
        </MapContainer>
      </div>

      {/* ─── BOTTOM COORDINATES HUD BAR ─── */}
      <div className="absolute bottom-3 left-3 right-3 z-[1000] pointer-events-auto flex items-center justify-between bg-neutral-950/90 backdrop-blur-md border border-neutral-800/90 px-3.5 py-1.5 rounded-xl text-[11px] font-mono text-neutral-300 shadow-2xl">
        {/* Cursor & Center Coordinates */}
        <div className="flex items-center space-x-4">
          <div className="flex items-center space-x-1.5">
            <Crosshair className="w-3.5 h-3.5 text-red-500 animate-pulse" />
            <span className="text-neutral-500">CURSOR:</span>
            {coords.cursor ? (
              <span className="text-emerald-400 font-bold">
                {formatCoord(coords.cursor.lat, true)} , {formatCoord(coords.cursor.lng, false)}
              </span>
            ) : (
              <span className="text-neutral-500 italic">Hover map for coords</span>
            )}
          </div>

          <div className="hidden md:flex items-center space-x-1.5 border-l border-neutral-800 pl-4">
            <Globe className="w-3.5 h-3.5 text-sky-400" />
            <span className="text-neutral-500">CENTER:</span>
            <span className="text-white font-medium">
              {formatCoord(coords.center.lat, true)} , {formatCoord(coords.center.lng, false)}
            </span>
          </div>
        </div>

        {/* Zoom Level & Spatial System */}
        <div className="flex items-center space-x-3 text-[10px]">
          <div className="flex items-center space-x-1 bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-300">
            <span className="text-neutral-500">ZOOM:</span>
            <span className="text-white font-bold">{coords.zoom}x</span>
          </div>

          <div className="hidden sm:flex items-center space-x-1 bg-neutral-900 px-2 py-0.5 rounded border border-neutral-800 text-neutral-400">
            <span>EPSG:4326 (WGS84)</span>
          </div>
        </div>
      </div>

    </div>
  );
}
