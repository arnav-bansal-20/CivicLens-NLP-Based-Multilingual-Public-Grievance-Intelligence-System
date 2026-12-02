import React, { useEffect, useState } from 'react'
import { Check, Search, X } from 'lucide-react'
import type { DuplicateMatch } from '../types'
import { usePersistedState } from '../utils/usePersistedState'

interface Stats {
  total_registered_complaints: number
  searchable_operational_complaints: number
  unique_incident_count: number
  linked_complaint_count: number
}

export const DuplicatesPage: React.FC<{ darkMode: boolean }> = ({ darkMode }) => {
  const [text, setText] = usePersistedState('civiclens_dup_text_v2', '')
  const [location, setLocation] = usePersistedState('civiclens_dup_location', '')
  const [extractedLoc, setExtractedLoc] = usePersistedState<string | null>('civiclens_dup_extracted_loc', null)
  const [duplicates, setDuplicates] = usePersistedState<DuplicateMatch[]>('civiclens_dup_matches', [])
  const [related, setRelated] = usePersistedState<DuplicateMatch[]>('civiclens_dup_related', [])
  const [statusMsg, setStatusMsg] = usePersistedState<string | null>('civiclens_dup_status', null)
  const [stats, setStats] = useState<Stats | null>(null)
  const [searched, setSearched] = usePersistedState('civiclens_dup_searched', false)
  const [decisions, setDecisions] = usePersistedState<Record<string, string>>('civiclens_dup_decisions', {})
  const [loading, setLoading] = useState(false)

  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'

  const loadStats = () => {
    fetch('/api/duplicates/stats')
      .then((r) => r.json())
      .then(setStats)
      .catch(() => null)
  }

  useEffect(() => {
    loadStats()
  }, [])

  const searchDups = async () => {
    setLoading(true)
    try {
      const res = await fetch('/api/duplicates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, location: location.trim() || null, top_k: 6 }),
      })
      const data = await res.json()
      setDuplicates(data.potential_duplicates || [])
      setRelated(data.related_complaints || [])
      setStatusMsg(data.status_message || null)
      setExtractedLoc(data.extracted_location || null)
      if (data.stats) setStats(data.stats)
      setSearched(true)
    } finally {
      setLoading(false)
    }
  }

  const sendDecision = async (m: DuplicateMatch, decision: 'confirmed' | 'rejected') => {
    const res = await fetch('/api/duplicate-feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        complaint_id_1: 'QUERY_LIVE',
        complaint_id_2: m.complaint_id,
        similarity_score: m.similarity_score,
        decision,
      }),
    })
    const data = await res.json().catch(() => ({}))
    if (data.stats) setStats(data.stats)
    setDecisions((prev) => ({ ...prev, [m.complaint_id]: decision }))
  }

  const renderCard = (m: DuplicateMatch, isDup: boolean) => (
    <div key={m.complaint_id} className={`p-4 rounded-xl border ${card} space-y-2.5`}>
      <div className="flex flex-wrap justify-between items-center gap-2">
        <div className="text-xs font-mono font-semibold flex flex-wrap items-center gap-2">
          <span>{m.complaint_id}</span>
          {m.incident_id && <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-300">{m.incident_id} ({m.incident_status || 'Open'})</span>}
          <span className="uppercase text-blue-500">{m.language}</span>
          <span>• {m.category}</span>
          <span className="px-2 py-0.5 rounded bg-slate-200 dark:bg-slate-700 font-sans text-[11px]">{m.source_type || 'Individual complaint submission'}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold ${isDup ? 'bg-emerald-600/15 text-emerald-600' : 'bg-slate-500/15 text-slate-500'}`}>
            Hybrid Score: {(m.similarity_score * 100).toFixed(1)}%
          </span>
          <button
            onClick={() => sendDecision(m, 'confirmed')}
            className={`p-1.5 rounded-lg border text-xs flex items-center gap-1 ${decisions[m.complaint_id] === 'confirmed' ? 'bg-emerald-600 text-white border-emerald-600' : 'border-emerald-500/40 text-emerald-500'}`}
          >
            <Check className="w-3.5 h-3.5" /> Confirm
          </button>
          <button
            onClick={() => sendDecision(m, 'rejected')}
            className={`p-1.5 rounded-lg border text-xs flex items-center gap-1 ${decisions[m.complaint_id] === 'rejected' ? 'bg-rose-600 text-white border-rose-600' : 'border-rose-500/40 text-rose-500'}`}
          >
            <X className="w-3.5 h-3.5" /> Reject
          </button>
        </div>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs bg-slate-100 dark:bg-slate-900 p-3 rounded-lg">
        <div><span className="opacity-60 block mb-0.5">Query ({extractedLoc || 'Unknown loc'})</span>{text}</div>
        <div><span className="opacity-60 block mb-0.5">Candidate ({m.location || 'Unknown loc'}) • {m.timestamp || 'No timestamp'}</span>{m.text}</div>
      </div>
      <div className="text-[11px] opacity-75 flex flex-wrap gap-3">
        <span>Semantic: {m.evidence.semantic_similarity}</span>
        <span>Lexical: {m.evidence.lexical_similarity}</span>
        <span>Incident: {m.evidence.incident_status || '—'}</span>
        <span>Location: {m.evidence.location_status} ({m.evidence.location_compatibility})</span>
        <span>Time: {m.evidence.temporal_status}</span>
      </div>
    </div>
  )

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Duplicate Intelligence</h2>
        <p className="text-sm opacity-75">Operational cross-lingual duplicate retrieval over registered SQLite complaints (historical datasets excluded).</p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        <div className={`p-3 rounded-xl border ${card}`}>
          <div className="text-[11px] opacity-65">Total Registered</div>
          <div className="text-xl font-bold">{stats?.total_registered_complaints ?? 0}</div>
        </div>
        <div className={`p-3 rounded-xl border ${card}`}>
          <div className="text-[11px] opacity-65">Searchable Operational</div>
          <div className="text-xl font-bold text-blue-500">{stats?.searchable_operational_complaints ?? 0}</div>
        </div>
        <div className={`p-3 rounded-xl border ${card}`}>
          <div className="text-[11px] opacity-65">Potential Duplicates</div>
          <div className="text-xl font-bold text-emerald-500">{searched ? duplicates.length : '—'}</div>
        </div>
        <div className={`p-3 rounded-xl border ${card}`}>
          <div className="text-[11px] opacity-65">Unique Incidents</div>
          <div className="text-xl font-bold">{stats?.unique_incident_count ?? 0}</div>
        </div>
        <div className={`p-3 rounded-xl border ${card}`}>
          <div className="text-[11px] opacity-65">Linked Complaints</div>
          <div className="text-xl font-bold text-indigo-500">{stats?.linked_complaint_count ?? 0}</div>
        </div>
      </div>

      <div className={`p-5 rounded-xl border ${card} space-y-3`}>
        <textarea
          rows={2}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter a complaint description to search for cross-lingual duplicates..."
          className="w-full p-3 rounded-lg border border-slate-300 dark:border-slate-700 bg-transparent text-sm"
        />
        <div className="flex flex-wrap gap-3 items-center">
          <input
            type="text"
            value={location}
            onChange={(e) => setLocation(e.target.value)}
            placeholder="Optional incident location (auto-extracted if empty)..."
            className="flex-1 min-w-[200px] px-3 py-2 rounded-lg border border-slate-300 dark:border-slate-700 bg-transparent text-sm"
          />
          <button onClick={searchDups} disabled={loading} className="px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium flex items-center gap-2">
            <Search className="w-4 h-4" /> {loading ? 'Searching...' : 'Find Cross-Lingual Duplicates'}
          </button>
        </div>
        {searched && (
          <div className="text-xs opacity-75">
            Resolved location: <b>{extractedLoc || 'None (missing_location neutral 0.5)'}</b>
          </div>
        )}
      </div>

      {searched && (
        <div className="space-y-6">
          <div className="space-y-3">
            <h3 className="font-semibold text-sm">Potential Duplicates ({duplicates.length})</h3>
            {duplicates.length > 0 ? (
              duplicates.map((m) => renderCard(m, true))
            ) : (
              <div className={`p-4 rounded-xl border ${card} text-sm opacity-75`}>
                {statusMsg || 'No potential duplicate complaints found.'}
              </div>
            )}
          </div>

          {related.length > 0 && (
            <div className="space-y-3">
              <h3 className="font-semibold text-sm opacity-80">Semantically Related but Different Incidents ({related.length})</h3>
              {related.map((m) => renderCard(m, false))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
