import React, { useState, useRef, useEffect, useCallback } from 'react';
import { 
  ZoomIn, 
  ZoomOut, 
  RotateCcw, 
  Eye, 
  EyeOff, 
  Crosshair, 
  Layers, 
  MapPin, 
  FileJson, 
  Split, 
  Columns, 
  SlidersHorizontal,
  Cpu,
  Sparkles,
  MoveHorizontal
} from 'lucide-react';
import LandCoverLegend, { matchCategory, LAND_COVER_CATEGORIES } from './LandCoverLegend';

export default function CanvasViewport({ 
  images, 
  imageCount, 
  visualEvidence, 
  task, 
  isAnalyzing,
  pytorchWeightsLoaded = true,
  selectedCategory = null,
  onSelectCategory = null,
  answerText = ''
}) {
  const [zoom, setZoom] = useState(1);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showMask, setShowMask] = useState(true);
  const [showGrid, setShowGrid] = useState(true);
  const [showLegend, setShowLegend] = useState(true);
  const [internalCategory, setInternalCategory] = useState(null);
  const activeCategory = onSelectCategory ? selectedCategory : internalCategory;
  const handleCategoryChange = onSelectCategory || setInternalCategory;

  const [activeImageTab, setActiveImageTab] = useState('imgA'); // 'imgA' | 'imgB' | 'split-slider' | 'split-side'
  const [splitPos, setSplitPos] = useState(50); // 0 to 100 percentage
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const [mousePos, setMousePos] = useState({ x: 50, y: 50 });

  const containerRef = useRef(null);
  const sliderContainerRef = useRef(null);
  const canvasRef = useRef(null);

  // Dynamic Pixel-level Canvas Mask Filtering
  useEffect(() => {
    if (!showMask || !visualEvidence?.mask_url) return;

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      canvas.width = img.naturalWidth || img.width || 600;
      canvas.height = img.naturalHeight || img.height || 400;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (activeCategory) {
        try {
          const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
          const data = imgData.data;

          for (let i = 0; i < data.length; i += 4) {
            const r = data[i];
            const g = data[i + 1];
            const b = data[i + 2];
            const a = data[i + 3];

            if (a === 0) continue;

            let pixelCat = 'other';

            // 1. Built-up / Urban (Purple/Violet: high red & high blue, r > g):
            // e.g. [168, 85, 247]
            if (r > 120 && b > 170 && r > g) {
              pixelCat = 'urban';
            }
            // 2. Water Bodies (Blue: [59, 130, 246] or standalone Alert Red [239, 68, 68]):
            else if ((b > 180 && r < 110) || (b > 140 && b > r + 30 && g > r) || (r > 180 && g < 90 && b < 90)) {
              pixelCat = 'water';
            }
            // 3. Vegetation / Forest (Green: [34, 197, 94]):
            else if (g > 130 && g > r + 20 && g > b + 20) {
              pixelCat = 'vegetation';
            }
            // 4. Agriculture / Crops (Yellow: [234, 179, 8]):
            else if (r > 150 && g > 130 && b < 80) {
              pixelCat = 'agriculture';
            }
            // 5. Bare Soil / Barren (Orange: [249, 115, 22]):
            else if (r > 150 && g <= 130 && b < 80) {
              pixelCat = 'soil';
            }

            if (pixelCat === activeCategory) {
              // Highlight selected category clearly
              data[i + 3] = Math.min(255, Math.max(180, Math.round(a * 1.3)));
            } else {
              // Dim non-selected categories to near invisible
              data[i + 3] = Math.round(a * 0.05);
            }
          }
          ctx.putImageData(imgData, 0, 0);
        } catch (err) {
          console.warn('Canvas mask filtering fallback:', err);
        }
      }
    };
    img.src = visualEvidence.mask_url;
  }, [visualEvidence?.mask_url, activeCategory, showMask]);

  // Automatically switch to split-slider if 2 images are present and task is CHANGE_DETECTION
  useEffect(() => {
    if (imageCount >= 2 && task === 'CHANGE_DETECTION') {
      setActiveImageTab('split-slider');
    }
  }, [imageCount, task]);

  const handleMouseMove = (e) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.round(((e.clientX - rect.left) / rect.width) * 100);
    const y = Math.round(((e.clientY - rect.top) / rect.height) * 100);
    setMousePos({ x, y });

    if (isDraggingSplit && sliderContainerRef.current) {
      const sRect = sliderContainerRef.current.getBoundingClientRect();
      const pos = Math.round(((e.clientX - sRect.left) / sRect.width) * 100);
      setSplitPos(Math.min(Math.max(pos, 5), 95));
    }
  };

  const handleMouseUp = useCallback(() => {
    if (isDraggingSplit) {
      setIsDraggingSplit(false);
    }
  }, [isDraggingSplit]);

  useEffect(() => {
    window.addEventListener('mouseup', handleMouseUp);
    return () => window.removeEventListener('mouseup', handleMouseUp);
  }, [handleMouseUp]);

  const currentDisplayImg = activeImageTab === 'imgB' && images.imgB ? images.imgB : images.imgA;

  // Export GeoJSON Handler
  const handleExportGeoJSON = () => {
    const boxes = visualEvidence?.bounding_boxes || [];
    const originLon = -122.4194;
    const originLat = 37.7749;
    const lonSpan = 0.02;
    const latSpan = 0.02;

    const features = boxes.map((boxItem, idx) => {
      const [x1, y1, x2, y2] = boxItem.box;
      const scale = (x2 > 100 || y2 > 100 || x1 > 100 || y1 > 100) ? 1000 : 100;
      const nx1 = x1 / scale;
      const ny1 = y1 / scale;
      const nx2 = x2 / scale;
      const ny2 = y2 / scale;

      const minLon = Number((originLon + nx1 * lonSpan).toFixed(6));
      const maxLon = Number((originLon + nx2 * lonSpan).toFixed(6));
      const maxLat = Number((originLat - ny1 * latSpan).toFixed(6));
      const minLat = Number((originLat - ny2 * latSpan).toFixed(6));

      return {
        type: "Feature",
        id: `satq-feature-${idx + 1}`,
        properties: {
          label: boxItem.label,
          confidence: boxItem.confidence || 0.95,
          task: task || "GEOSPATIAL_ANALYSIS",
          timestamp: new Date().toISOString(),
          sensor: "WorldView-3 / Multispectral",
          crs: "EPSG:4326"
        },
        geometry: {
          type: "Polygon",
          coordinates: [[
            [minLon, minLat],
            [maxLon, minLat],
            [maxLon, maxLat],
            [minLon, maxLat],
            [minLon, minLat]
          ]]
        }
      };
    });

    const geoJsonData = {
      type: "FeatureCollection",
      crs: {
        type: "name",
        properties: { name: "urn:ogc:def:crs:OGC:1.3:CRS84" }
      },
      features: features
    };

    const blob = new Blob([JSON.stringify(geoJsonData, null, 2)], { type: "application/geo+json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `satq_${(task || 'analysis').toLowerCase()}_${Date.now()}.geojson`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // Helper renderer for bounding boxes SVG overlay
  const renderBoundingBoxes = () => {
    if (!showBoxes || !visualEvidence?.bounding_boxes?.length || (!images?.imgA && !images?.imgB)) return null;

    return (
      <svg className="absolute inset-0 w-full h-full pointer-events-none z-10">
        {visualEvidence.bounding_boxes.map((boxItem, idx) => {
          const [x1, y1, x2, y2] = boxItem.box;
          const scale = (x2 > 100 || y2 > 100 || x1 > 100 || y1 > 100) ? 1000 : 100;
          const leftPct = (x1 / scale) * 100;
          const topPct = (y1 / scale) * 100;
          const widthPct = ((x2 - x1) / scale) * 100;
          const heightPct = ((y2 - y1) / scale) * 100;

          const lbl = (boxItem.label || '').toLowerCase();
          const catId = matchCategory(lbl);
          const isSelectedCat = activeCategory ? catId === activeCategory : true;
          const isDimmed = activeCategory && !isSelectedCat;

          let styleConfig = {
            border: '#dc2626',
            bg: 'rgba(220, 38, 38, 0.22)',
            badgeClass: 'bg-red-950/95 text-red-100 border-red-700',
            iconClass: 'text-red-400'
          };

          if (catId === 'water') {
            styleConfig = {
              border: '#3b82f6',
              bg: 'rgba(59, 130, 246, 0.28)',
              badgeClass: 'bg-blue-950/95 text-blue-100 border-blue-600',
              iconClass: 'text-blue-400'
            };
          } else if (catId === 'vegetation') {
            styleConfig = {
              border: '#22c55e',
              bg: 'rgba(34, 197, 94, 0.25)',
              badgeClass: 'bg-emerald-950/95 text-emerald-100 border-emerald-600',
              iconClass: 'text-emerald-400'
            };
          } else if (catId === 'urban') {
            styleConfig = {
              border: '#a855f7',
              bg: 'rgba(168, 85, 247, 0.25)',
              badgeClass: 'bg-purple-950/95 text-purple-100 border-purple-600',
              iconClass: 'text-purple-400'
            };
          } else if (catId === 'agriculture') {
            styleConfig = {
              border: '#eab308',
              bg: 'rgba(234, 179, 8, 0.25)',
              badgeClass: 'bg-yellow-950/95 text-yellow-100 border-yellow-600',
              iconClass: 'text-yellow-400'
            };
          } else if (catId === 'soil') {
            styleConfig = {
              border: '#f97316',
              bg: 'rgba(249, 115, 22, 0.25)',
              badgeClass: 'bg-orange-950/95 text-orange-100 border-orange-600',
              iconClass: 'text-orange-400'
            };
          }

          return (
            <g 
              key={idx}
              className={`transition-all duration-300 ${isDimmed ? 'opacity-15' : 'opacity-100'}`}
            >
              <rect
                x={`${leftPct}%`}
                y={`${topPct}%`}
                width={`${widthPct}%`}
                height={`${heightPct}%`}
                fill={isDimmed ? 'rgba(0,0,0,0.05)' : styleConfig.bg}
                stroke={isDimmed ? '#52525b' : styleConfig.border}
                strokeWidth={isSelectedCat && activeCategory ? "3.5" : "2.5"}
                strokeDasharray="4 2"
                className={isSelectedCat ? "animate-pulse" : ""}
              />
              {/* Box Label Tag */}
              <foreignObject
                x={`${leftPct}%`}
                y={`${Math.max(topPct - 6, 0)}%`}
                width="320"
                height="28"
              >
                <div 
                  className={`inline-flex items-center space-x-1 px-2 py-0.5 rounded text-[10px] font-mono font-bold border shadow-md backdrop-blur-md transition-all ${
                    isDimmed
                      ? 'bg-neutral-900/80 text-neutral-500 border-neutral-800'
                      : styleConfig.badgeClass
                  }`}
                >
                  <MapPin className={`w-2.5 h-2.5 flex-shrink-0 ${isDimmed ? 'text-neutral-500' : styleConfig.iconClass}`} />
                  <span className="truncate">{boxItem.label}</span>
                </div>
              </foreignObject>
            </g>
          );
        })}
      </svg>
    );
  };

  const hasImages = Boolean(images?.imgA || images?.imgB);

  return (
    <div className="glass-panel-glow rounded-xl p-3 flex flex-col h-full overflow-hidden relative border border-slate-200 dark:border-neutral-850 shadow-xs dark:shadow-2xl bg-white/95 dark:bg-neutral-950/90 transition-colors">
      {/* Top HUD Bar */}
      <div className="flex flex-wrap items-center justify-between pb-2 border-b border-slate-200 dark:border-neutral-850 text-xs z-20 bg-slate-50/90 dark:bg-neutral-900/90 backdrop-blur-md px-3 py-1.5 rounded-lg border border-slate-200 dark:border-neutral-800 mb-2 gap-2 shadow-2xs">
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-1.5 text-slate-900 dark:text-white font-hud font-bold uppercase tracking-wider">
            <Layers className="w-4 h-4 text-slate-800 dark:text-white" />
            <span>Geospatial Canvas</span>
          </div>

          {/* Model Weights Badge */}
          <div className={`flex items-center space-x-1 px-2 py-0.5 rounded-md text-[10px] font-mono font-bold border transition-all ${
            pytorchWeightsLoaded
              ? 'bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-200 dark:border-emerald-500/30'
              : 'bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-200 dark:border-amber-500/30'
          }`}>
            <Cpu className="w-3 h-3" />
            <span>{pytorchWeightsLoaded ? 'Weights: Live Model' : 'Weights: Fallback Mode'}</span>
          </div>

          {task && (
            <span className="px-2 py-0.5 rounded-md text-[10px] font-mono font-bold uppercase tracking-wide bg-slate-200 dark:bg-neutral-800 text-slate-900 dark:text-white border border-slate-300 dark:border-neutral-700">
              Task: {task}
            </span>
          )}

          {hasImages && imageCount === 2 && images.imgA && images.imgB && (
            <div className="flex space-x-1 bg-slate-100 dark:bg-neutral-900 p-0.5 rounded border border-slate-200 dark:border-neutral-800 text-[10px]">
              <button 
                onClick={() => setActiveImageTab('imgA')}
                className={`px-2 py-0.5 rounded font-mono transition-colors ${activeImageTab === 'imgA' ? 'bg-slate-900 dark:bg-white text-white dark:text-black font-bold shadow-2xs' : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'}`}
              >
                T1 Baseline
              </button>
              <button 
                onClick={() => setActiveImageTab('imgB')}
                className={`px-2 py-0.5 rounded font-mono transition-colors ${activeImageTab === 'imgB' ? 'bg-slate-900 dark:bg-white text-white dark:text-black font-bold shadow-2xs' : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'}`}
              >
                T2 Target
              </button>
              <button 
                onClick={() => setActiveImageTab('split-slider')}
                className={`px-2 py-0.5 rounded font-mono flex items-center space-x-1 transition-colors ${activeImageTab === 'split-slider' ? 'bg-slate-900 dark:bg-white text-white dark:text-black font-bold shadow-2xs' : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'}`}
                title="Interactive Swipe Split Slider"
              >
                <Split className="w-3 h-3" />
                <span>Split Slider</span>
              </button>
              <button 
                onClick={() => setActiveImageTab('split-side')}
                className={`px-2 py-0.5 rounded font-mono flex items-center space-x-1 transition-colors ${activeImageTab === 'split-side' ? 'bg-slate-900 dark:bg-white text-white dark:text-black font-bold shadow-2xs' : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'}`}
                title="Side-by-Side Dual View"
              >
                <Columns className="w-3 h-3" />
                <span>Dual View</span>
              </button>
            </div>
          )}
        </div>

        {/* HUD Overlay Controls */}
        <div className="flex items-center space-x-2 text-xs">
          {/* Export GeoJSON Button */}
          <button
            onClick={handleExportGeoJSON}
            disabled={!visualEvidence?.bounding_boxes?.length}
            className="px-2.5 py-1 bg-white dark:bg-neutral-900 hover:bg-slate-100 dark:hover:bg-neutral-800 border border-slate-200 dark:border-neutral-800 text-slate-700 dark:text-neutral-300 hover:text-slate-900 dark:hover:text-white rounded flex items-center space-x-1.5 transition-all disabled:opacity-40 disabled:cursor-not-allowed text-[11px] font-mono shadow-2xs"
            title="Export detected objects and bounds to standard GeoJSON"
          >
            <FileJson className="w-3.5 h-3.5 text-slate-700 dark:text-neutral-300" />
            <span>Export GeoJSON</span>
          </button>

          <div className="h-4 w-px bg-slate-200 dark:bg-neutral-800 mx-0.5" />

          <button 
            onClick={() => setShowBoxes(!showBoxes)}
            className={`px-2 py-1 rounded flex items-center space-x-1 transition-all ${
              showBoxes 
                ? 'bg-slate-900 dark:bg-white text-white dark:text-black border border-slate-900 dark:border-white shadow-2xs font-semibold' 
                : 'bg-white dark:bg-neutral-900 text-slate-500 dark:text-neutral-400 border border-slate-200 dark:border-neutral-800 hover:bg-slate-50 dark:hover:bg-neutral-850'
            }`}
            title="Toggle Grounding Boxes"
          >
            {showBoxes ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span className="font-mono text-[10px]">Boxes</span>
          </button>

          <button 
            onClick={() => setShowMask(!showMask)}
            className={`px-2 py-1 rounded flex items-center space-x-1 transition-all ${
              showMask 
                ? 'bg-red-500 text-white border border-red-600 shadow-2xs font-semibold' 
                : 'bg-white dark:bg-neutral-900 text-slate-500 dark:text-neutral-400 border border-slate-200 dark:border-neutral-800 hover:bg-slate-50 dark:hover:bg-neutral-850'
            }`}
            title="Toggle Heatmap / LULC Mask Overlay"
          >
            {showMask ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span className="font-mono text-[10px]">Heatmap</span>
          </button>

          <button 
            onClick={() => setShowGrid(!showGrid)}
            className={`px-2 py-1 rounded flex items-center space-x-1 transition-all ${
              showGrid 
                ? 'bg-slate-200 dark:bg-neutral-700 text-slate-900 dark:text-white border border-slate-300 dark:border-neutral-600 font-semibold shadow-2xs' 
                : 'bg-white dark:bg-neutral-900 text-slate-500 dark:text-neutral-400 border border-slate-200 dark:border-neutral-800 hover:bg-slate-50 dark:hover:bg-neutral-850'
            }`}
            title="Toggle Target Grid Lines"
          >
            <Crosshair className="w-3.5 h-3.5 text-slate-700 dark:text-neutral-300" />
            <span className="font-mono text-[10px]">Grid</span>
          </button>

          <div className="h-4 w-px bg-slate-200 dark:bg-neutral-800 mx-0.5" />

          {/* Zoom Actions */}
          <button 
            onClick={() => setZoom(prev => Math.min(prev + 0.25, 3))}
            className="p-1 bg-white dark:bg-neutral-900 hover:bg-slate-100 dark:hover:bg-neutral-800 border border-slate-200 dark:border-neutral-800 rounded text-slate-600 dark:text-neutral-300 hover:text-slate-900 dark:hover:text-white transition-colors shadow-2xs"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button 
            onClick={() => setZoom(prev => Math.max(prev - 0.25, 0.75))}
            className="p-1 bg-white dark:bg-neutral-900 hover:bg-slate-100 dark:hover:bg-neutral-800 border border-slate-200 dark:border-neutral-800 rounded text-slate-600 dark:text-neutral-300 hover:text-slate-900 dark:hover:text-white transition-colors shadow-2xs"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button 
            onClick={() => setZoom(1)}
            className="p-1 bg-white dark:bg-neutral-900 hover:bg-slate-100 dark:hover:bg-neutral-800 border border-slate-200 dark:border-neutral-800 rounded text-slate-600 dark:text-neutral-300 hover:text-slate-900 dark:hover:text-white transition-colors shadow-2xs"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Canvas Viewport Body */}
      <div 
        ref={containerRef}
        onMouseMove={handleMouseMove}
        className={`flex-1 relative rounded-lg overflow-hidden bg-slate-950 dark:bg-black flex items-center justify-center border border-slate-300 dark:border-neutral-850 select-none shadow-inner ${
          showGrid ? 'bg-grid-pattern' : ''
        }`}
      >
        {/* Analyzing Radar Effect */}
        {isAnalyzing && (
          <div className="absolute inset-0 z-30 pointer-events-none flex flex-col items-center justify-center bg-slate-900/60 backdrop-blur-xs">
            <div className="radar-sweep" />
            <div className="bg-white dark:bg-neutral-950 border border-slate-300 dark:border-neutral-800 p-4 rounded-xl shadow-2xl flex flex-col items-center space-y-2 z-40">
              <Sparkles className="w-8 h-8 text-slate-900 dark:text-white animate-spin" />
              <span className="font-hud font-bold text-slate-900 dark:text-white text-sm tracking-wider uppercase">
                Specialist Vision Inference Active...
              </span>
              <span className="text-xs font-mono text-slate-600 dark:text-neutral-400">
                Running Siam-Swin & Prithvi Feature Extraction
              </span>
            </div>
          </div>
        )}

        {/* Viewport Image Render */}
        <div 
          className="relative transition-transform duration-200 ease-out max-w-full max-h-full flex items-center justify-center"
          style={{ transform: `scale(${zoom})` }}
        >
          {!hasImages ? (
            /* Empty State when no image has been uploaded yet */
            <div className="flex flex-col items-center justify-center text-center p-8 space-y-3 z-10 pointer-events-none">
              <div className="p-4 rounded-2xl bg-neutral-900/90 border border-neutral-800 text-neutral-400 shadow-xl">
                <Layers className="w-10 h-10 text-neutral-500 animate-pulse" />
              </div>
              <div className="space-y-1">
                <h3 className="font-hud font-bold text-sm text-neutral-200 uppercase tracking-wider">
                  No Satellite Imagery Ingested
                </h3>
                <p className="text-xs font-mono text-neutral-500 max-w-xs">
                  Upload a GeoTIFF / satellite raster or select a preset sample from the left panel to begin.
                </p>
              </div>
            </div>
          ) : activeImageTab === 'split-slider' && images.imgA && images.imgB ? (
            /* 1. Interactive Swipe Split-Slider Mode */
            <div 
              ref={sliderContainerRef}
              className="relative inline-block max-w-full max-h-[520px] overflow-hidden rounded border border-slate-700 shadow-2xl cursor-col-resize select-none"
              onMouseDown={() => setIsDraggingSplit(true)}
            >
              {/* Layer 1: T1 Baseline (Bottom) */}
              <img 
                src={images.imgA} 
                alt="T1 Baseline" 
                className="max-h-[520px] w-auto object-contain block pointer-events-none" 
              />

              {/* Layer 2: T2 Target (Top clipped layer) */}
              <div 
                className="absolute inset-0 overflow-hidden pointer-events-none"
                style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
              >
                <img 
                  src={images.imgB} 
                  alt="T2 Target" 
                  className="w-full h-full object-contain block pointer-events-none" 
                />
              </div>

              {/* Heatmap Overlay Layer across both T1 and T2 */}
              {showMask && visualEvidence?.mask_url && (
                <img 
                  src={visualEvidence.mask_url} 
                  alt="Change Heatmap Overlay" 
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none opacity-85 transition-opacity z-[5]"
                />
              )}

              {/* Bounding Boxes Layer */}
              {renderBoundingBoxes()}

              {/* Draggable Divider Bar */}
              <div 
                className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_12px_rgba(255,255,255,0.8)] z-20 pointer-events-none"
                style={{ left: `${splitPos}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-7 h-7 rounded-full bg-white dark:bg-black border-2 border-slate-900 dark:border-white shadow-lg flex items-center justify-center">
                  <MoveHorizontal className="w-4 h-4 text-slate-900 dark:text-white" />
                </div>
              </div>

              {/* Tags on Canvas */}
              <span className="absolute top-2 left-2 z-20 bg-white/95 dark:bg-black/90 px-2 py-0.5 rounded text-[10px] font-mono text-slate-900 dark:text-white border border-slate-300 dark:border-neutral-700 font-bold shadow-xs">
                ◀ T1 Baseline ({splitPos}%)
              </span>
              <span className="absolute top-2 right-2 z-20 bg-white/95 dark:bg-black/90 px-2 py-0.5 rounded text-[10px] font-mono text-slate-900 dark:text-white border border-slate-300 dark:border-neutral-700 font-bold shadow-xs">
                T2 Target ({100 - splitPos}%) ▶
              </span>
            </div>
          ) : activeImageTab === 'split-side' && images.imgA && images.imgB ? (
            /* 2. Side-by-Side Dual View Mode */
            <div className="grid grid-cols-2 gap-2 max-w-full max-h-[500px]">
              {/* T1 Baseline Box */}
              <div className="relative border border-slate-700 rounded overflow-hidden">
                <img src={images.imgA} alt="T1 Baseline" className="w-full h-full object-contain" />
                <span className="absolute top-2 left-2 bg-white/95 dark:bg-black/90 px-2 py-0.5 rounded text-[10px] font-mono text-slate-900 dark:text-white border border-slate-300 dark:border-neutral-700 font-bold z-20 shadow-xs">
                  T1 Baseline
                </span>
                {showMask && visualEvidence?.mask_url && (
                  <img 
                    src={visualEvidence.mask_url} 
                    alt="Mask Overlay" 
                    className="absolute inset-0 w-full h-full object-contain pointer-events-none opacity-75 z-[5]"
                  />
                )}
                {renderBoundingBoxes()}
              </div>

              {/* T2 Target Box */}
              <div className="relative border border-slate-700 rounded overflow-hidden">
                <img src={images.imgB} alt="T2 Target" className="w-full h-full object-contain" />
                <span className="absolute top-2 left-2 bg-white/95 dark:bg-black/90 px-2 py-0.5 rounded text-[10px] font-mono text-slate-900 dark:text-white border border-slate-300 dark:border-neutral-700 font-bold z-20 shadow-xs">
                  T2 Target
                </span>
                {showMask && visualEvidence?.mask_url && (
                  <img 
                    src={visualEvidence.mask_url} 
                    alt="Mask Overlay" 
                    className="absolute inset-0 w-full h-full object-contain pointer-events-none opacity-85 z-[5]"
                  />
                )}
                {renderBoundingBoxes()}
              </div>
            </div>
          ) : (
            /* 3. Single Scene Viewport */
            <div className="relative inline-block max-w-full max-h-[520px] overflow-hidden rounded">
              <img 
                src={currentDisplayImg} 
                alt="Satellite Canvas Scene" 
                className="max-h-[520px] w-auto object-contain rounded"
              />

              {/* Mask / Change Detection Overlay with Dynamic Category Filter */}
              {showMask && visualEvidence?.mask_url && (
                <canvas 
                  ref={canvasRef}
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none opacity-90 transition-all duration-300 z-[5]"
                />
              )}

              {/* Bounding Boxes Layer */}
              {renderBoundingBoxes()}
            </div>
          )}
        </div>

        {/* Live Coordinate HUD Overlay */}
        <div className="absolute bottom-2 left-2 z-20 bg-white/90 dark:bg-black/85 backdrop-blur-md px-2.5 py-1 rounded-md border border-slate-200 dark:border-neutral-800 text-[10px] font-mono text-slate-700 dark:text-neutral-300 flex items-center space-x-2 shadow-xs">
          <Crosshair className="w-3 h-3 text-slate-800 dark:text-white" />
          <span>LAT: 37.7749° N</span>
          <span>LON: -122.4194° W</span>
          <span className="text-slate-300 dark:text-neutral-700">|</span>
          <span className="text-slate-900 dark:text-white font-semibold">POS: {mousePos.x}%, {mousePos.y}%</span>
        </div>

        <div className="absolute bottom-2 right-2 z-20 bg-white/90 dark:bg-black/85 backdrop-blur-md px-2.5 py-1 rounded-md border border-slate-200 dark:border-neutral-800 text-[10px] font-mono text-slate-600 dark:text-neutral-400 shadow-xs">
          MAG: <span className="text-slate-900 dark:text-white font-bold">{Math.round(zoom * 100)}%</span>
        </div>
      </div>
    </div>
  );
}
