import React, { useState, useEffect } from 'react';
import { Routes, Route, NavLink, Navigate } from 'react-router-dom';
import { 
  Globe2, 
  Radio,
  Upload,
  Map,
} from 'lucide-react';
import SingleImagePage from './pages/SingleImagePage';
import MapAnalysisPage from './pages/MapAnalysisPage';

const BACKEND_URL = 'http://localhost:8000';

export default function App() {
  const [backendStatus, setBackendStatus] = useState('checking');

  // Health check on initial render
  useEffect(() => {
    fetch(`${BACKEND_URL}/api/health`)
      .then(res => res.json())
      .then(data => {
        if (data.status === 'healthy') {
          setBackendStatus('connected');
        }
      })
      .catch(() => {
        setBackendStatus('disconnected');
      });
  }, []);

  return (
    <div className="flex flex-col h-screen w-screen bg-black text-white overflow-hidden">
      {/* SatQ AI Top Application Header */}
      <header className="h-14 border-b border-neutral-900 bg-black/90 backdrop-blur-md px-5 flex items-center justify-between z-30 flex-shrink-0 shadow-md">
        <div className="flex items-center space-x-3">
          <div className="p-2 rounded-xl bg-gradient-to-br from-neutral-800 to-neutral-950 border border-neutral-800 shadow-md">
            <Globe2 className="w-5 h-5 text-white font-bold" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="font-hud font-bold text-lg text-white tracking-wider">
                SatQ <span className="font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-white to-neutral-400">AI</span>
              </h1>
            </div>
            <p className="text-[11px] text-neutral-400 font-mono hidden sm:block">
              Agentic Remote-Sensing VQA, Grounding & Change Detection
            </p>
          </div>
        </div>

        {/* Navigation Tabs + API Status */}
        <div className="flex items-center space-x-2">
          {/* Page Navigation Tabs */}
          <nav className="hidden md:flex items-center bg-neutral-950 rounded-lg border border-neutral-800 p-0.5 mr-3">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                `flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-neutral-800 text-white shadow-sm'
                    : 'text-neutral-500 hover:text-neutral-300'
                }`
              }
            >
              <Upload className="w-3.5 h-3.5" />
              <span>GeoTIFF File Upload Analysis</span>
            </NavLink>
            <NavLink
              to="/map-analysis"
              className={({ isActive }) =>
                `flex items-center gap-2 px-3.5 py-1.5 rounded-md text-xs font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-neutral-800 text-white shadow-sm'
                    : 'text-neutral-500 hover:text-neutral-300'
                }`
              }
            >
              <Map className="w-3.5 h-3.5" />
              <span>Dynamic Map ROI Analysis</span>
            </NavLink>
          </nav>

          {/* Mobile Navigation (visible on small screens) */}
          <nav className="flex md:hidden items-center bg-neutral-950 rounded-lg border border-neutral-800 p-0.5 mr-2">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                `flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-[10px] font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-neutral-800 text-white shadow-sm'
                    : 'text-neutral-500 hover:text-neutral-300'
                }`
              }
            >
              <Upload className="w-3 h-3" />
              <span>Upload</span>
            </NavLink>
            <NavLink
              to="/map-analysis"
              className={({ isActive }) =>
                `flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-[10px] font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-neutral-800 text-white shadow-sm'
                    : 'text-neutral-500 hover:text-neutral-300'
                }`
              }
            >
              <Map className="w-3 h-3" />
              <span>Map ROI</span>
            </NavLink>
          </nav>

          {/* Backend Connection Status Badge */}
          <div className="flex items-center space-x-2 bg-neutral-950 px-3 py-1.5 rounded-lg border border-neutral-800 shadow-2xs">
            <Radio className={`w-3.5 h-3.5 ${backendStatus === 'connected' ? 'text-emerald-500 animate-pulse' : 'text-amber-500'}`} />
            <span className="text-neutral-400 text-xs font-mono">API:</span>
            <span className={`text-xs font-mono ${backendStatus === 'connected' ? 'text-emerald-400 font-bold' : 'text-amber-400 font-bold'}`}>
              {backendStatus === 'connected' ? 'FastAPI 8000' : 'Mock Server Active'}
            </span>
          </div>
        </div>
      </header>

      {/* Route-based Page Content */}
      <Routes>
        <Route path="/" element={<SingleImagePage />} />
        <Route path="/map-analysis" element={<MapAnalysisPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}
