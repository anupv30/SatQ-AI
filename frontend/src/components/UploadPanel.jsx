import React, { useState } from 'react';
import { 
  Upload, 
  Sparkles,
  CheckCircle2, 
  X, 
  FileText,
  Image as ImageIcon
} from 'lucide-react';

const PRESET_SAMPLES = [
  {
    id: 'change',
    name: 'Bi-Temporal Urban Change',
    count: 2,
    imgA: 'https://images.unsplash.com/photo-1526778548025-fa2f459cd5c1?auto=format&fit=crop&w=1000&q=80',
    imgB: 'https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1000&q=80',
    desc: 'T1 Baseline vs T2 Target (Urban Expansion & Clearance)'
  },
  {
    id: 'solar',
    name: 'Photovoltaic Solar Farm',
    count: 1,
    imgA: 'https://images.unsplash.com/photo-1509391365360-2e959784a276?auto=format&fit=crop&w=1000&q=80',
    imgB: null,
    desc: 'High-Res Optical Grounding of Solar Panels'
  },
  {
    id: 'water',
    name: 'Coastal Reservoir & Port',
    count: 1,
    imgA: 'https://images.unsplash.com/photo-1544551763-46a013bb70d5?auto=format&fit=crop&w=1000&q=80',
    imgB: null,
    desc: 'Water Body Detection & Port Infrastructure'
  },
  {
    id: 'lulc',
    name: 'Multispectral Forest & Farm',
    count: 1,
    imgA: 'https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1000&q=80',
    imgB: null,
    desc: 'Land Cover Segmentation (Prithvi-EO-2.0)'
  }
];

export default function UploadPanel({ 
  images, 
  setImages, 
  imageCount, 
  setImageCount, 
  metadata, 
  setMetadata 
}) {
  const [activeTab, setActiveTab] = useState('upload'); // 'upload' | 'preset' | 'meta'

  const handleFileUpload = async (e, slot) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Send file to FastAPI /api/upload endpoint for real metadata extraction
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('http://localhost:8000/api/upload', {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        const data = await res.json();
        if (data.metadata) {
          setMetadata(data.metadata);
        }
        if (data.preview_url) {
          if (slot === 'A') {
            setImages(prev => ({ ...prev, imgA: data.preview_url }));
          } else {
            setImages(prev => ({ ...prev, imgB: data.preview_url }));
            setImageCount(2);
          }
          return;
        }
      }
    } catch (err) {
      console.warn('Upload endpoint error, using local data URL:', err);
    }

    // Client fallback
    const reader = new FileReader();
    reader.onload = (event) => {
      const dataUrl = event.target.result;
      if (slot === 'A') {
        setImages(prev => ({ ...prev, imgA: dataUrl }));
      } else {
        setImages(prev => ({ ...prev, imgB: dataUrl }));
        setImageCount(2);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSelectPreset = (preset) => {
    setImages({ imgA: preset.imgA, imgB: preset.imgB });
    setImageCount(preset.count);
  };

  const clearImage = (slot) => {
    if (slot === 'A') {
      setImages(prev => ({ ...prev, imgA: null }));
    } else {
      setImages(prev => ({ ...prev, imgB: null }));
      setImageCount(1);
    }
  };

  return (
    <div className="glass-panel rounded-xl p-4 flex flex-col h-full overflow-hidden border border-slate-200 dark:border-neutral-850 shadow-xs dark:shadow-xl bg-white/90 dark:bg-neutral-950/80 transition-colors">
      {/* Header Tabs */}
      <div className="flex items-center justify-between pb-3 border-b border-slate-200 dark:border-neutral-850 mb-3">
        <div className="flex space-x-1 w-full bg-slate-100 dark:bg-neutral-900 p-1 rounded-lg border border-slate-200 dark:border-neutral-800 text-xs">
          <button 
            onClick={() => setActiveTab('upload')}
            className={`flex-1 py-1.5 rounded-md transition-all font-medium flex items-center justify-center space-x-1.5 ${
              activeTab === 'upload' 
                ? 'bg-slate-900 dark:bg-white text-white dark:text-black shadow-xs font-semibold' 
                : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'
            }`}
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload</span>
          </button>

          <button 
            onClick={() => setActiveTab('preset')}
            className={`flex-1 py-1.5 rounded-md transition-all font-medium flex items-center justify-center space-x-1.5 ${
              activeTab === 'preset' 
                ? 'bg-slate-900 dark:bg-white text-white dark:text-black shadow-xs font-semibold' 
                : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Presets</span>
          </button>

          <button 
            onClick={() => setActiveTab('meta')}
            className={`flex-1 py-1.5 rounded-md transition-all font-medium flex items-center justify-center space-x-1.5 ${
              activeTab === 'meta' 
                ? 'bg-slate-900 dark:bg-white text-white dark:text-black shadow-xs font-semibold' 
                : 'text-slate-600 dark:text-neutral-400 hover:text-slate-900 dark:hover:text-white'
            }`}
          >
            <FileText className="w-3.5 h-3.5" />
            <span>Metadata</span>
          </button>
        </div>
      </div>

      {/* Main Content Area */}
      <div className="flex-1 overflow-y-auto space-y-4 pr-1">
        {activeTab === 'upload' && (
          <div className="space-y-4">
            {/* Mode Selector */}
            <div className="flex items-center justify-between bg-slate-50 dark:bg-neutral-900 p-2 rounded-lg border border-slate-200 dark:border-neutral-800 text-xs">
              <span className="text-slate-600 dark:text-neutral-400 font-hud">Temporal Analysis Mode:</span>
              <div className="flex space-x-2">
                <button
                  onClick={() => { setImageCount(1); setImages(prev => ({ ...prev, imgB: null })); }}
                  className={`px-3 py-1 rounded-md text-xs font-semibold transition-all ${
                    imageCount === 1 
                      ? 'bg-slate-900 text-white dark:bg-white dark:text-black shadow-xs font-bold' 
                      : 'bg-white dark:bg-neutral-950 text-slate-600 dark:text-neutral-400 border border-slate-200 dark:border-neutral-800 hover:bg-slate-100 dark:hover:bg-neutral-900'
                  }`}
                >
                  Single Scene
                </button>
                <button
                  onClick={() => setImageCount(2)}
                  className={`px-3 py-1 rounded-md text-xs font-semibold transition-all ${
                    imageCount === 2 
                      ? 'bg-slate-900 text-white dark:bg-white dark:text-black shadow-xs font-bold' 
                      : 'bg-white dark:bg-neutral-950 text-slate-600 dark:text-neutral-400 border border-slate-200 dark:border-neutral-800 hover:bg-slate-100 dark:hover:bg-neutral-900'
                  }`}
                >
                  Bi-Temporal Pair
                </button>
              </div>
            </div>

            {/* Slots Grid */}
            <div className={`grid gap-3 ${imageCount === 2 ? 'grid-cols-2' : 'grid-cols-1'}`}>
              {/* Slot Image A */}
              <div className="relative flex flex-col items-center justify-center border-2 border-dashed border-slate-300 dark:border-neutral-800 hover:border-slate-500 dark:hover:border-neutral-600 rounded-xl p-3 bg-slate-50/50 dark:bg-neutral-950/60 hover:bg-slate-100/60 dark:hover:bg-neutral-900/80 transition-all group min-h-[160px]">
                {images.imgA ? (
                  <div className="relative w-full h-36 rounded-lg overflow-hidden border border-slate-200 dark:border-neutral-800 group shadow-sm bg-white dark:bg-black">
                    <img src={images.imgA} alt="Satellite A" className="w-full h-full object-cover" />
                    <div className="absolute top-2 left-2 bg-white/90 dark:bg-black/90 backdrop-blur-sm px-2 py-0.5 rounded text-[10px] font-mono text-slate-900 dark:text-white border border-slate-200 dark:border-neutral-800 font-bold shadow-xs">
                      Image A (T1 Baseline)
                    </div>
                    <button 
                      onClick={() => clearImage('A')}
                      className="absolute top-2 right-2 p-1 bg-white/90 dark:bg-black/90 hover:bg-red-500 text-slate-600 dark:text-neutral-400 hover:text-white rounded-full transition-all shadow-xs"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ) : (
                  <label className="flex flex-col items-center justify-center cursor-pointer w-full h-full text-center py-4">
                    <Upload className="w-7 h-7 text-slate-500 dark:text-neutral-400 group-hover:scale-110 group-hover:text-slate-800 dark:group-hover:text-white transition-all mb-2" />
                    <span className="text-xs font-semibold text-slate-800 dark:text-neutral-100">
                      {imageCount === 2 ? 'Upload Image A (T1 Baseline)' : 'Upload Satellite Image'}
                    </span>
                    <span className="text-[10px] text-slate-500 dark:text-neutral-500 mt-1">GeoTIFF, PNG, JPG (RGB + NIR)</span>
                    <input 
                      type="file" 
                      accept="image/*" 
                      onChange={(e) => handleFileUpload(e, 'A')} 
                      className="hidden" 
                    />
                  </label>
                )}
              </div>

              {/* Slot Image B (If Bi-Temporal) */}
              {imageCount === 2 && (
                <div className="relative flex flex-col items-center justify-center border-2 border-dashed border-slate-300 dark:border-neutral-800 hover:border-slate-500 dark:hover:border-neutral-600 rounded-xl p-3 bg-slate-50/50 dark:bg-neutral-950/60 hover:bg-slate-100/60 dark:hover:bg-neutral-900/80 transition-all group min-h-[160px]">
                  {images.imgB ? (
                    <div className="relative w-full h-36 rounded-lg overflow-hidden border border-slate-200 dark:border-neutral-800 group shadow-sm bg-white dark:bg-black">
                      <img src={images.imgB} alt="Satellite B" className="w-full h-full object-cover" />
                      <div className="absolute top-2 left-2 bg-white/90 dark:bg-black/90 backdrop-blur-sm px-2 py-0.5 rounded text-[10px] font-mono text-slate-900 dark:text-white border border-slate-200 dark:border-neutral-800 font-bold shadow-xs">
                        Image B (T2 Target)
                      </div>
                      <button 
                        onClick={() => clearImage('B')}
                        className="absolute top-2 right-2 p-1 bg-white/90 dark:bg-black/90 hover:bg-red-500 text-slate-600 dark:text-neutral-400 hover:text-white rounded-full transition-all shadow-xs"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ) : (
                    <label className="flex flex-col items-center justify-center cursor-pointer w-full h-full text-center py-4">
                      <Upload className="w-7 h-7 text-slate-500 dark:text-neutral-400 group-hover:scale-110 group-hover:text-slate-800 dark:group-hover:text-white transition-all mb-2" />
                      <span className="text-xs font-semibold text-slate-800 dark:text-neutral-100">
                        Upload Image B (T2 Target)
                      </span>
                      <span className="text-[10px] text-slate-500 dark:text-neutral-500 mt-1">Bi-Temporal Pair Image</span>
                      <input 
                        type="file" 
                        accept="image/*" 
                        onChange={(e) => handleFileUpload(e, 'B')} 
                        className="hidden" 
                      />
                    </label>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'preset' && (
          <div className="grid grid-cols-1 gap-2.5">
            {PRESET_SAMPLES.map((sample) => (
              <div
                key={sample.id}
                onClick={() => handleSelectPreset(sample)}
                className="flex items-center space-x-3 p-2.5 bg-white dark:bg-neutral-950 hover:bg-slate-50 dark:hover:bg-neutral-900 border border-slate-200 dark:border-neutral-800 rounded-xl cursor-pointer transition-all group shadow-xs"
              >
                <div className="relative w-14 h-14 rounded-lg overflow-hidden flex-shrink-0 border border-slate-200 dark:border-neutral-800">
                  <img src={sample.imgA} alt={sample.name} className="w-full h-full object-cover group-hover:scale-105 transition-transform" />
                  {sample.count === 2 && (
                    <span className="absolute bottom-0 right-0 bg-slate-900 dark:bg-white text-white dark:text-black font-mono text-[9px] px-1 font-bold">
                      2x
                    </span>
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-semibold text-slate-900 dark:text-white group-hover:underline truncate">
                      {sample.name}
                    </h3>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 dark:bg-neutral-900 text-slate-600 dark:text-neutral-400 border border-slate-200 dark:border-neutral-800">
                      {sample.count === 2 ? 'Bi-Temporal' : 'Single Scene'}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-500 dark:text-neutral-400 truncate mt-0.5">{sample.desc}</p>
                </div>
              </div>
            ))}
          </div>
        )}

        {activeTab === 'meta' && (
          <div className="bg-slate-50 dark:bg-black/80 rounded-xl p-3 border border-slate-200 dark:border-neutral-800 font-mono text-xs space-y-2 text-slate-700 dark:text-neutral-300">
            <div className="flex justify-between border-b border-slate-200 dark:border-neutral-850 pb-1.5">
              <span className="text-slate-500 dark:text-neutral-500">CRS:</span>
              <span className="text-slate-900 dark:text-white font-semibold">{metadata.crs}</span>
            </div>
            <div className="flex justify-between border-b border-slate-200 dark:border-neutral-850 pb-1.5">
              <span className="text-slate-500 dark:text-neutral-500">Spatial Resolution:</span>
              <span className="text-slate-900 dark:text-white font-semibold">{metadata.spatial_resolution}</span>
            </div>
            <div className="flex justify-between border-b border-slate-200 dark:border-neutral-850 pb-1.5">
              <span className="text-slate-500 dark:text-neutral-500">Sensor Constellation:</span>
              <span className="text-slate-900 dark:text-white font-medium">{metadata.sensor}</span>
            </div>
            <div className="flex justify-between border-b border-slate-200 dark:border-neutral-850 pb-1.5">
              <span className="text-slate-500 dark:text-neutral-500">Bands:</span>
              <span className="text-slate-800 dark:text-neutral-300 text-[10px]">{metadata.bands.join(', ')}</span>
            </div>
            <div className="flex justify-between border-b border-slate-200 dark:border-neutral-850 pb-1.5">
              <span className="text-slate-500 dark:text-neutral-500">Dimensions:</span>
              <span className="text-slate-900 dark:text-white font-medium">{metadata.dimensions.width} x {metadata.dimensions.height} px</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500 dark:text-neutral-500">Cloud Cover:</span>
              <span className="text-slate-900 dark:text-white font-semibold">{metadata.cloud_cover}</span>
            </div>
          </div>
        )}
      </div>

      {/* Footer Status */}
      <div className="mt-3 pt-2 border-t border-slate-200 dark:border-neutral-850 flex items-center justify-between text-[11px] font-mono text-slate-500 dark:text-neutral-400">
        <div className="flex items-center space-x-1.5">
          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
          <span>Active Layer: {imageCount === 2 ? 'Bi-Temporal (T1/T2)' : 'Single GeoTIFF'}</span>
        </div>
        <span className="text-slate-800 dark:text-white font-hud font-bold">SAT-EO v2</span>
      </div>
    </div>
  );
}
