import React, { useState } from 'react'
import { AlertTriangle, CheckCircle2, Loader2, Search, ShieldAlert } from 'lucide-react'
import type { AnalysisResponse } from '../types'
import { usePersistedState } from '../utils/usePersistedState'

interface Props {
  onAnalyzed: (res: AnalysisResponse) => void
  lastResult: AnalysisResponse | null
  darkMode: boolean
}

const EXAMPLES = [
  {
    label: 'English (Critical Safety)',
    text: 'Exposed high-voltage electrical wire has fallen near Government Primary School gate in Indiranagar since morning.',
    location: 'Indiranagar',
  },
  {
    label: 'Hindi Devanagari (Water)',
    text: 'गांधी नगर बस स्टॉप के पास पानी की मुख्य पाइपलाइन पिछले 3 दिनों से लीक हो रही है और सड़क पर पानी भर गया है।',
    location: 'Gandhi Nagar Bus Stop',
  },
  {
    label: 'Hinglish (Code-Mixed)',
    text: 'Koramangala 4th Block me streetlight 2 din se band hai, raat ko andhera rehta hai.',
    location: 'Koramangala 4th Block',
  },
  {
    label: 'Negation Test',
    text: 'There is no fire anymore in the transformer box at Sector 4 market, but the burnt equipment needs replacement.',
    location: 'Sector 4 Market',
  },
]

const URGENCY_BADGE: Record<string, string> = {
  Critical: 'bg-rose-600 text-white',
  High: 'bg-orange-500 text-white',
  Medium: 'bg-amber-400 text-slate-900',
  Low: 'bg-emerald-600 text-white',
}

export const AnalyzePage: React.FC<Props> = ({ onAnalyzed, lastResult, darkMode }) => {
  const [text, setText] = usePersistedState('civiclens_analyze_text_v2', '')
  const [location, setLocation] = usePersistedState('civiclens_analyze_location_v2', '')
  const [includeCF, setIncludeCF] = usePersistedState('civiclens_analyze_cf', true)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'
  const inputCls = darkMode
    ? 'bg-slate-900 border-slate-700 text-slate-100'
    : 'bg-white border-slate-300 text-slate-900'

  const runAnalysis = async () => {
    if (!text.trim()) return
    setLoading(true)
    setError(null)
    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, location: location || null, include_counterfactuals: includeCF }),
      })
      if (!res.ok) throw new Error(await res.text())
      const data: AnalysisResponse = await res.json()
      onAnalyzed(data)
    } catch (e: any) {
      setError(e.message || 'Analysis failed')
    } finally {
      setLoading(false)
    }
  }

  const renderHighlightedEntities = (r: AnalysisResponse) => {
    if (!r.entities.length) return <span>{r.text}</span>
    const spans = [...r.entities].sort((a, b) => a.start - b.start)
    const parts: React.ReactNode[] = []
    let cursor = 0
    spans.forEach((e, idx) => {
      if (e.start > cursor) parts.push(<span key={`t-${idx}`}>{r.text.slice(cursor, e.start)}</span>)
      parts.push(
        <mark
          key={`e-${idx}`}
          style={{ backgroundColor: `${e.color}25`, borderBottom: `2px solid ${e.color}`, color: 'inherit' }}
          className="px-1 py-0.5 rounded mx-0.5 font-medium"
          title={`${e.label} (${e.source})`}
        >
          {r.text.slice(e.start, e.end)}
          <span className="ml-1 text-[10px] uppercase font-bold opacity-80">{e.label}</span>
        </mark>
      )
      cursor = e.end
    })
    if (cursor < r.text.length) parts.push(<span key="tail">{r.text.slice(cursor)}</span>)
    return parts
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Analyse Complaint</h2>
        <p className="text-sm opacity-75">Real-time multilingual classification, context-aware urgency, NER, explainability, and duplicate detection.</p>
      </div>

      <div className={`p-5 rounded-xl border ${card} space-y-4`}>
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              onClick={() => {
                setText(ex.text)
                setLocation(ex.location)
              }}
              className="px-3 py-1.5 text-xs font-medium rounded-lg border border-blue-500/40 text-blue-600 dark:text-blue-300 hover:bg-blue-50 dark:hover:bg-blue-900/30"
            >
              {ex.label}
            </button>
          ))}
        </div>

        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter citizen complaint in English, Hindi (Devanagari), or Hinglish..."
          className={`w-full p-3 rounded-lg border text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 ${inputCls}`}
        />

        <div className="flex flex-wrap items-center gap-4">
          <input
            type="text"
            value={location}
            onChange={(e) => setLocation(e.target.value)}
            placeholder="Optional location / ward (e.g. Indiranagar)"
            className={`flex-1 min-w-[220px] px-3 py-2 rounded-lg border text-sm ${inputCls}`}
          />
          <label className="flex items-center gap-2 text-xs cursor-pointer">
            <input type="checkbox" checked={includeCF} onChange={(e) => setIncludeCF(e.target.checked)} />
            Compute Counterfactuals
          </label>
          <button
            onClick={runAnalysis}
            disabled={loading}
            className="px-5 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white font-medium text-sm flex items-center gap-2 disabled:opacity-50"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
            Run CivicLens Analysis
          </button>
        </div>

        {error && <div className="p-3 rounded-lg bg-rose-500/10 text-rose-500 text-sm">{error}</div>}
      </div>

      {lastResult && (
        <div className="space-y-6">
          {/* Review Banner */}
          <div
            className={`p-4 rounded-xl border flex items-center justify-between ${
              lastResult.requires_human_review
                ? 'bg-rose-500/10 border-rose-500/40 text-rose-600 dark:text-rose-300'
                : 'bg-emerald-500/10 border-emerald-500/40 text-emerald-700 dark:text-emerald-300'
            }`}
          >
            <div className="flex items-center gap-3">
              {lastResult.requires_human_review ? <ShieldAlert className="w-5 h-5" /> : <CheckCircle2 className="w-5 h-5" />}
              <div>
                <div className="font-semibold text-sm">{lastResult.review_status_label}</div>
                <div className="text-xs opacity-80">
                  {lastResult.uncertainty.reasons.length
                    ? lastResult.uncertainty.reasons.join(' • ')
                    : 'Calibrated confidence exceeds threshold with no safety override.'}
                </div>
              </div>
            </div>
            <span className="text-xs font-mono opacity-75">{lastResult.complaint_id}</span>
          </div>

          {/* Summary Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className={`p-4 rounded-xl border ${card}`}>
              <div className="text-xs opacity-70">Predicted Department</div>
              <div className="text-lg font-bold mt-1">{lastResult.predicted_category}</div>
              <div className="text-xs text-blue-500 mt-1">
                Calibrated Conf: {(lastResult.calibrated_confidence * 100).toFixed(1)}%
              </div>
            </div>
            <div className={`p-4 rounded-xl border ${card}`}>
              <div className="text-xs opacity-70">Urgency Level</div>
              <div className="mt-1.5">
                <span className={`px-3 py-1 rounded-full text-xs font-bold ${URGENCY_BADGE[lastResult.predicted_urgency] || ''}`}>
                  {lastResult.predicted_urgency}
                </span>
              </div>
              <div className="text-xs opacity-70 mt-2">
                Negations: {lastResult.pipeline_trace.negations_found.join(', ') || 'None'}
              </div>
            </div>
            <div className={`p-4 rounded-xl border ${card}`}>
              <div className="text-xs opacity-70">Language & Script</div>
              <div className="text-lg font-bold mt-1 uppercase">{lastResult.detected_language}</div>
              <div className="text-xs opacity-70 mt-1">Script: {lastResult.script}</div>
            </div>
            <div className={`p-4 rounded-xl border ${card}`}>
              <div className="text-xs opacity-70">Extracted Location</div>
              <div className="text-lg font-bold mt-1">{lastResult.extracted_location || 'Missing'}</div>
              <div className="text-xs opacity-70 mt-1">
                Entropy: {lastResult.uncertainty.entropy.toFixed(2)}
              </div>
            </div>
          </div>

          {/* NER Highlighted Text */}
          <div className={`p-5 rounded-xl border ${card}`}>
            <h3 className="font-semibold mb-2 text-sm">Named Entity Recognition (Rules + Gazetteers + CRF)</h3>
            <div className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 leading-relaxed text-sm">
              {renderHighlightedEntities(lastResult)}
            </div>
          </div>

          {/* Explainability & Alternatives */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className={`p-5 rounded-xl border ${card}`}>
              <h3 className="font-semibold mb-3 text-sm">Important Words & Feature Attribution</h3>
              <div className="space-y-2">
                {(lastResult.explanation.important_terms || []).map((t, i) => (
                  <div key={i} className="flex items-center justify-between text-xs">
                    <span className="font-mono">{t.term}</span>
                    <span className={t.weight >= 0 ? 'text-emerald-500 font-semibold' : 'text-rose-500 font-semibold'}>
                      {t.weight >= 0 ? `+${t.weight}` : t.weight}
                    </span>
                  </div>
                ))}
              </div>
              {lastResult.counterfactuals.length > 0 && (
                <div className="mt-4 pt-3 border-t border-slate-200 dark:border-slate-700">
                  <div className="text-xs font-semibold mb-2">Counterfactual Leave-One-Out Sensitivity</div>
                  <div className="flex flex-wrap gap-1.5">
                    {lastResult.counterfactuals.slice(0, 5).map((cf, i) => (
                      <span key={i} className="px-2 py-1 rounded bg-slate-100 dark:bg-slate-700 text-[11px]">
                        -{cf.removed_token}: Δconf {cf.confidence_drop > 0 ? `-${cf.confidence_drop}` : cf.confidence_drop}
                        {cf.flipped_prediction ? ` → ${cf.new_class}` : ''}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className={`p-5 rounded-xl border ${card} space-y-4`}>
              <div>
                <h3 className="font-semibold mb-2 text-sm">Alternative Department Predictions</h3>
                <div className="space-y-1.5">
                  {lastResult.alternative_predictions.map((alt) => (
                    <div key={alt.category} className="flex justify-between text-xs">
                      <span>{alt.category}</span>
                      <span className="font-mono">{(alt.confidence * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>
              <div>
                <h3 className="font-semibold mb-2 text-sm">Potential Duplicate Matches ({lastResult.potential_duplicates.length})</h3>
                <div className="space-y-2 max-h-48 overflow-y-auto">
                  {lastResult.potential_duplicates.map((d) => (
                    <div key={d.complaint_id} className="p-2.5 rounded-lg bg-slate-100 dark:bg-slate-900 text-xs space-y-1">
                      <div className="flex justify-between font-semibold">
                        <span>{d.complaint_id} ({d.language})</span>
                        <span className="text-blue-500">Score: {(d.similarity_score * 100).toFixed(1)}%</span>
                      </div>
                      <div className="opacity-85">{d.text}</div>
                      <div className="text-[11px] opacity-70">
                        Loc: {d.evidence.location_status} | Lex: {d.evidence.lexical_similarity} | Sem: {d.evidence.semantic_similarity}
                      </div>
                    </div>
                  ))}
                  {!lastResult.potential_duplicates.length && (
                    <div className="text-xs opacity-70 flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      {lastResult.duplicate_status_message || 'No potential duplicate complaints found.'}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
