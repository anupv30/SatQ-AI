import React, { useState } from 'react';
import { 
  Send, 
  Sparkles, 
  Terminal, 
  RotateCcw,
  Mic,
  Compass
} from 'lucide-react';

const SUGGESTION_CHIPS = [
  { label: 'What changed between these images?', task: 'CHANGE_DETECTION' },
  { label: 'Detect water bodies', task: 'GROUNDING' },
  { label: 'Classify land cover', task: 'LAND_CLASSIFICATION' },
  { label: 'Locate solar panels and industrial structures', task: 'GROUNDING' },
];

export default function QueryBar({ 
  onSendQuery, 
  isAnalyzing, 
  imageCount 
}) {
  const [queryText, setQueryText] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!queryText.trim() || isAnalyzing) return;
    onSendQuery(queryText.trim());
  };

  const handleChipClick = (chipText) => {
    setQueryText(chipText);
    onSendQuery(chipText);
  };

  return (
    <div className="glass-panel-glow rounded-xl p-3 border border-slate-200 dark:border-neutral-850 shadow-xs dark:shadow-2xl flex flex-col space-y-2.5 bg-white/95 dark:bg-neutral-950/90 transition-colors">
      {/* Clickable Suggestion Chips */}
      <div className="flex items-center space-x-2 overflow-x-auto pb-1 scrollbar-none">
        <div className="flex items-center space-x-1 text-[11px] font-hud font-bold text-slate-800 dark:text-white uppercase tracking-wider flex-shrink-0 pr-1">
          <Compass className="w-3.5 h-3.5 text-slate-800 dark:text-white" />
          <span>Quick Queries:</span>
        </div>

        {SUGGESTION_CHIPS.map((chip, idx) => (
          <button
            key={idx}
            onClick={() => handleChipClick(chip.label)}
            disabled={isAnalyzing}
            className="flex-shrink-0 px-3 py-1 bg-white dark:bg-neutral-900 hover:bg-slate-100 dark:hover:bg-neutral-800 border border-slate-200 dark:border-neutral-800 text-slate-700 dark:text-neutral-300 hover:text-slate-900 dark:hover:text-white rounded-full text-xs font-medium transition-all duration-150 flex items-center space-x-1.5 disabled:opacity-50 shadow-2xs"
          >
            <Sparkles className="w-3 h-3 text-slate-600 dark:text-neutral-400" />
            <span>{chip.label}</span>
          </button>
        ))}
      </div>

      {/* Main Chat Input Bar */}
      <form onSubmit={handleSubmit} className="flex items-center space-x-2 relative">
        <div className="relative flex-1 flex items-center">
          <div className="absolute left-3 text-slate-700 dark:text-neutral-300 flex items-center space-x-1">
            <Terminal className="w-4 h-4" />
          </div>
          
          <input
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            disabled={isAnalyzing}
            placeholder={
              imageCount === 2 
                ? "Ask bi-temporal questions e.g. 'What changed between T1 and T2?'" 
                : "Ask visual VQA, grounding, or land cover questions e.g. 'Locate solar panels'..."
            }
            className="w-full pl-9 pr-12 py-2.5 bg-slate-50 dark:bg-black hover:bg-white dark:hover:bg-black focus:bg-white dark:focus:bg-black border border-slate-200 dark:border-neutral-800 rounded-xl text-slate-900 dark:text-white placeholder-slate-400 dark:placeholder-neutral-500 text-sm focus:outline-none focus:border-slate-500 dark:focus:border-neutral-500 focus:ring-1 focus:ring-slate-400 dark:focus:ring-neutral-600 transition-all font-sans shadow-inner"
          />

          <button
            type="button"
            className="absolute right-3 text-slate-400 dark:text-neutral-500 hover:text-slate-900 dark:hover:text-white transition-colors"
            title="Voice Command Mode"
          >
            <Mic className="w-4 h-4" />
          </button>
        </div>

        {/* Submit Action Button */}
        <button
          type="submit"
          disabled={!queryText.trim() || isAnalyzing}
          className="px-5 py-2.5 bg-slate-900 hover:bg-black dark:bg-white dark:hover:bg-neutral-200 text-white dark:text-black font-hud font-bold text-sm rounded-xl transition-all shadow-md flex items-center space-x-2 disabled:opacity-50 disabled:cursor-not-allowed flex-shrink-0 cursor-pointer"
        >
          {isAnalyzing ? (
            <>
              <RotateCcw className="w-4 h-4 animate-spin" />
              <span>Analyzing...</span>
            </>
          ) : (
            <>
              <span>Execute Copilot</span>
              <Send className="w-4 h-4" />
            </>
          )}
        </button>
      </form>
    </div>
  );
}
