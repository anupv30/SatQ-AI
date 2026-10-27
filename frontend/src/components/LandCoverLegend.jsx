import React, { useState, useMemo } from 'react';
import {
  Layers,
  ChevronDown,
  ChevronUp,
  RotateCcw,
  Sparkles,
  Check,
  Eye,
  EyeOff
} from 'lucide-react';

/**
 * Standard Land Cover Categories and their Theme Configs
 */
export const LAND_COVER_CATEGORIES = [
  {
    id: 'water',
    name: 'Water Bodies',
    color: '#3b82f6',
    glowColor: 'rgba(59, 130, 246, 0.4)',
    bgBadge: 'bg-blue-500/15 text-blue-400 border-blue-500/30',
    activeBg: 'bg-blue-950/40 border-blue-500/80 shadow-blue-500/10',
    dotBg: 'bg-blue-500',
    defaultPct: 20.2
  },
  {
    id: 'vegetation',
    name: 'Vegetation / Forest',
    color: '#22c55e',
    glowColor: 'rgba(34, 197, 94, 0.4)',
    bgBadge: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
    activeBg: 'bg-emerald-950/40 border-emerald-500/80 shadow-emerald-500/10',
    dotBg: 'bg-emerald-500',
    defaultPct: 32.4
  },
  {
    id: 'urban',
    name: 'Built-up / Urban',
    color: '#a855f7',
    glowColor: 'rgba(168, 85, 247, 0.4)',
    bgBadge: 'bg-purple-500/15 text-purple-400 border-purple-500/30',
    activeBg: 'bg-purple-950/40 border-purple-500/80 shadow-purple-500/10',
    dotBg: 'bg-purple-500',
    defaultPct: 24.1
  },
  {
    id: 'agriculture',
    name: 'Agriculture / Crops',
    color: '#eab308',
    glowColor: 'rgba(234, 179, 8, 0.4)',
    bgBadge: 'bg-yellow-500/15 text-yellow-400 border-yellow-500/30',
    activeBg: 'bg-yellow-950/40 border-yellow-500/80 shadow-yellow-500/10',
    dotBg: 'bg-yellow-500',
    defaultPct: 15.3
  },
  {
    id: 'soil',
    name: 'Bare Soil / Barren',
    color: '#f97316',
    glowColor: 'rgba(249, 115, 22, 0.4)',
    bgBadge: 'bg-orange-500/15 text-orange-400 border-orange-500/30',
    activeBg: 'bg-orange-950/40 border-orange-500/80 shadow-orange-500/10',
    dotBg: 'bg-orange-500',
    defaultPct: 8.0
  }
];

/**
 * Match a label, class name, or feature description to one of the standard category IDs
 */
export function matchCategory(labelOrClass) {
  if (!labelOrClass) return 'other';
  const s = String(labelOrClass).toLowerCase();

  if (
    s.includes('water') ||
    s.includes('river') ||
    s.includes('lake') ||
    s.includes('ocean') ||
    s.includes('sea') ||
    s.includes('bay') ||
    s.includes('hydro') ||
    s.includes('reservoir') ||
    s.includes('inlet') ||
    s.includes('estuary') ||
    s.includes('flood')
  ) {
    return 'water';
  }

  if (
    s.includes('vegetation') ||
    s.includes('forest') ||
    s.includes('canopy') ||
    s.includes('tree') ||
    s.includes('green') ||
    s.includes('woodland') ||
    s.includes('jungle')
  ) {
    return 'vegetation';
  }

  if (
    s.includes('urban') ||
    s.includes('built') ||
    s.includes('building') ||
    s.includes('city') ||
    s.includes('infrastructure') ||
    s.includes('road') ||
    s.includes('settlement') ||
    s.includes('commercial') ||
    s.includes('residential') ||
    s.includes('solar') ||
    s.includes('photovoltaic') ||
    s.includes('construction') ||
    s.includes('corridor')
  ) {
    return 'urban';
  }

  if (
    s.includes('agri') ||
    s.includes('crop') ||
    s.includes('farm') ||
    s.includes('field') ||
    s.includes('pasture') ||
    s.includes('cultivat')
  ) {
    return 'agriculture';
  }

  if (
    s.includes('soil') ||
    s.includes('bare') ||
    s.includes('barren') ||
    s.includes('sand') ||
    s.includes('rock') ||
    s.includes('ground') ||
    s.includes('clearance') ||
    s.includes('dirt')
  ) {
    return 'soil';
  }

  return 'other';
}

/**
 * Computes live category coverage percentages from GeoJSON features, bounding boxes, or text answer stats
 */
export function computeCategoryPercentages(geojsonData, visualEvidence, answerText) {
  const stats = {
    water: 0,
    vegetation: 0,
    urban: 0,
    agriculture: 0,
    soil: 0
  };

  let hasExplicitStats = false;

  // 1. Try extracting explicit percentages from answer text (e.g., LULC summary)
  if (answerText && typeof answerText === 'string') {
    const patterns = [
      { id: 'water', regex: /(?:water(?:\s+bodies)?|hydro|ocean|sea|lake|river)[^:\d%]*[:\s]+(\d+(?:\.\d+)?)\s*%/i },
      { id: 'vegetation', regex: /(?:vegetation|forest|canopy|tree|green)[^:\d%]*[:\s]+(\d+(?:\.\d+)?)\s*%/i },
      { id: 'urban', regex: /(?:built-up|urban|infrastructure|building)[^:\d%]*[:\s]+(\d+(?:\.\d+)?)\s*%/i },
      { id: 'agriculture', regex: /(?:agriculture|agricultural|crops?|cropland|farm)[^:\d%]*[:\s]+(\d+(?:\.\d+)?)\s*%/i },
      { id: 'soil', regex: /(?:bare\s+soil|soil|barren|sand|ground)[^:\d%]*[:\s]+(\d+(?:\.\d+)?)\s*%/i }
    ];

    patterns.forEach(({ id, regex }) => {
      const m = answerText.match(regex);
      if (m && m[1]) {
        stats[id] = parseFloat(m[1]);
        hasExplicitStats = true;
      }
    });
  }

  // 2. If no explicit text stats, calculate dynamically from GeoJSON feature areas
  if (!hasExplicitStats && geojsonData?.features && geojsonData.features.length > 0) {
    let totalArea = 0;
    const catAreas = { water: 0, vegetation: 0, urban: 0, agriculture: 0, soil: 0 };

    geojsonData.features.forEach((feat) => {
      const catId = matchCategory(feat.properties?.class || feat.properties?.label || '');
      const area = parseFloat(feat.properties?.area_km2 || feat.properties?.area_hectares || 1);
      if (catId in catAreas) {
        catAreas[catId] += area;
        totalArea += area;
      }
    });

    if (totalArea > 0) {
      Object.keys(catAreas).forEach((id) => {
        stats[id] = Math.round((catAreas[id] / totalArea) * 1000) / 10;
      });
      hasExplicitStats = true;
    }
  }

  // 3. Calculate dynamically from VisualEvidence bounding boxes (for Single Image GeoTIFF)
  if (!hasExplicitStats && visualEvidence?.bounding_boxes && visualEvidence.bounding_boxes.length > 0) {
    let totalBoxArea = 0;
    const catBoxAreas = { water: 0, vegetation: 0, urban: 0, agriculture: 0, soil: 0 };

    visualEvidence.bounding_boxes.forEach((boxItem) => {
      const catId = matchCategory(boxItem.label);
      const [x1, y1, x2, y2] = boxItem.box || [0, 0, 100, 100];
      const boxArea = Math.max(1, Math.abs(x2 - x1) * Math.abs(y2 - y1));
      if (catId in catBoxAreas) {
        catBoxAreas[catId] += boxArea;
        totalBoxArea += boxArea;
      }
    });

    if (totalBoxArea > 0) {
      Object.keys(catBoxAreas).forEach((id) => {
        stats[id] = Math.round((catBoxAreas[id] / totalBoxArea) * 1000) / 10;
      });
      hasExplicitStats = true;
    }
  }

  // 4. Default baseline distribution if no active segmentation is loaded yet
  if (!hasExplicitStats) {
    LAND_COVER_CATEGORIES.forEach((cat) => {
      stats[cat.id] = cat.defaultPct;
    });
  }

  return stats;
}

/**
 * Interactive Land Cover Classification Legend Component
 *
 * Provides:
 * - Real-time dynamically calculated coverage % per land-cover class
 * - Click-to-highlight filter callback with active state styling
 * - Smooth transition effects & clear reset ("Show All") button
 * - Collapsible card mode for responsive map views
 */
export default function LandCoverLegend({
  selectedCategory = null,
  onSelectCategory,
  geojsonData = null,
  visualEvidence = null,
  answerText = '',
  className = '',
  collapsible = true,
  title = 'Land Cover Classification'
}) {
  const [isOpen, setIsOpen] = useState(true);

  // Compute live dynamic percentages
  const percentages = useMemo(() => {
    return computeCategoryPercentages(geojsonData, visualEvidence, answerText);
  }, [geojsonData, visualEvidence, answerText]);

  const handleRowClick = (catId) => {
    if (!onSelectCategory) return;
    if (selectedCategory === catId) {
      // Toggle off / reset to Show All
      onSelectCategory(null);
    } else {
      onSelectCategory(catId);
    }
  };

  const handleResetAll = (e) => {
    e.stopPropagation();
    if (onSelectCategory) {
      onSelectCategory(null);
    }
  };

  return (
    <div
      className={`land-cover-legend-panel rounded-xl border border-neutral-800 bg-neutral-950/90 backdrop-blur-md text-white shadow-2xl transition-all duration-300 select-none ${className}`}
    >
      {/* ─── HEADER ─── */}
      <div
        className="flex items-center justify-between p-3 border-b border-neutral-850 cursor-pointer"
        onClick={() => collapsible && setIsOpen(!isOpen)}
      >
        <div className="flex items-center space-x-2 min-w-0">
          <div className="p-1 rounded bg-neutral-900 border border-neutral-800 text-red-400">
            <Layers className="w-3.5 h-3.5" />
          </div>
          <div>
            <h3 className="font-hud font-bold text-xs text-white uppercase tracking-wider truncate">
              {title}
            </h3>
            <span className="text-[9px] font-mono text-neutral-400 flex items-center gap-1">
              <Sparkles className="w-2.5 h-2.5 text-red-400" />
              {selectedCategory ? 'Filtering Active Class' : 'Interactive Filter'}
            </span>
          </div>
        </div>

        <div className="flex items-center space-x-1.5 flex-shrink-0">
          {/* Reset / Show All Button */}
          {selectedCategory && (
            <button
              onClick={handleResetAll}
              className="px-2 py-0.5 bg-neutral-900 hover:bg-neutral-800 text-neutral-300 hover:text-white rounded text-[10px] font-mono border border-neutral-700 flex items-center space-x-1 transition-all shadow-sm"
              title="Reset filter & show all land cover masks"
            >
              <RotateCcw className="w-2.5 h-2.5 text-neutral-400" />
              <span>Show All</span>
            </button>
          )}

          {collapsible && (
            <button
              className="p-1 hover:bg-neutral-900 text-neutral-400 hover:text-white rounded transition-colors"
              title={isOpen ? 'Collapse Legend' : 'Expand Legend'}
            >
              {isOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>
          )}
        </div>
      </div>

      {/* ─── LEGEND CATEGORIES LIST ─── */}
      {isOpen && (
        <div className="p-2.5 space-y-1.5 transition-all duration-300">
          <div className="text-[10px] font-mono text-neutral-500 uppercase px-1 pb-1 flex items-center justify-between">
            <span>Category</span>
            <span>Coverage %</span>
          </div>

          <div className="space-y-1">
            {LAND_COVER_CATEGORIES.map((cat) => {
              const isSelected = selectedCategory === cat.id;
              const isAnySelected = Boolean(selectedCategory);
              const isDimmed = isAnySelected && !isSelected;
              const pctValue = percentages[cat.id] ?? cat.defaultPct;

              return (
                <div
                  key={cat.id}
                  onClick={() => handleRowClick(cat.id)}
                  className={`group relative flex items-center justify-between px-2.5 py-2 rounded-lg border transition-all duration-200 cursor-pointer ${
                    isSelected
                      ? `${cat.activeBg} ring-1 ring-white/20 shadow-md scale-[1.02]`
                      : isDimmed
                      ? 'border-neutral-900 bg-neutral-950/40 opacity-40 hover:opacity-90 hover:border-neutral-800'
                      : 'border-neutral-850 bg-neutral-900/60 hover:bg-neutral-900 hover:border-neutral-750'
                  }`}
                  style={{
                    boxShadow: isSelected ? `0 0 16px ${cat.glowColor}` : undefined
                  }}
                  title={`Click to filter & highlight only ${cat.name}`}
                >
                  {/* Left: Color Box & Name */}
                  <div className="flex items-center space-x-2.5 min-w-0">
                    <div
                      className="w-3.5 h-3.5 rounded-md flex-shrink-0 flex items-center justify-center transition-transform group-hover:scale-110 shadow-sm"
                      style={{
                        backgroundColor: cat.color,
                        boxShadow: `0 0 8px ${cat.color}`
                      }}
                    >
                      {isSelected && <Check className="w-2.5 h-2.5 text-black stroke-[3]" />}
                    </div>

                    <span
                      className={`text-xs font-medium truncate transition-colors ${
                        isSelected ? 'text-white font-bold' : 'text-neutral-300 group-hover:text-white'
                      }`}
                    >
                      {cat.name}
                    </span>
                  </div>

                  {/* Right: Percentage Badge */}
                  <div className="flex items-center space-x-1.5 flex-shrink-0">
                    <span
                      className={`px-2 py-0.5 rounded-md text-[11px] font-mono font-bold border transition-all ${
                        isSelected
                          ? `${cat.bgBadge} font-extrabold shadow-sm`
                          : isDimmed
                          ? 'bg-neutral-900 text-neutral-500 border-neutral-800'
                          : 'bg-neutral-950 text-neutral-300 border-neutral-800 group-hover:border-neutral-700'
                      }`}
                    >
                      {pctValue.toFixed(1)}%
                    </span>

                    {/* Active highlight indicator */}
                    <span className="w-3 flex items-center justify-center">
                      {isSelected ? (
                        <Eye className="w-3 h-3 text-white animate-pulse" />
                      ) : isDimmed ? (
                        <EyeOff className="w-3 h-3 text-neutral-600" />
                      ) : null}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Helper hint */}
          <div className="pt-1.5 px-1 flex items-center justify-between text-[9px] font-mono text-neutral-400 border-t border-neutral-900">
            <span>Click category to isolate mask</span>
            {selectedCategory && (
              <span className="text-emerald-400 font-semibold">Active Filter</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
