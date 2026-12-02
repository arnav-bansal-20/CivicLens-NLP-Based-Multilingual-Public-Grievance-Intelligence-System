import React, { useEffect, useState } from 'react'
import { AlertTriangle, Eye, RefreshCw } from 'lucide-react'
import { usePersistedState } from '../utils/usePersistedState'

const DEPARTMENTS = [
  'all', 'Water Supply', 'Electricity', 'Roads & Infrastructure', 'Sanitation & Waste',
  'Drainage & Sewage', 'Public Health', 'Transportation & Traffic',
  'Environment & Trees', 'Public Safety', 'Other',
]

export const EmergingIssuesPage: React.FC<{ topics: any; darkMode: boolean }> = ({ topics: _legacy, darkMode }) => {
  const [sourceMode, setSourceMode] = usePersistedState<'live' | 'historical'>('civiclens_em_mode', 'live')

  // Live filters
  const [dateRange, setDateRange] = usePersistedState('civiclens_em_date_range', 'all')
  const [startDate, setStartDate] = usePersistedState('civiclens_em_start_date', '')
  const [endDate, setEndDate] = usePersistedState('civiclens_em_end_date', '')
  const [locationFilter, setLocationFilter] = usePersistedState('civiclens_em_loc', '')
  const [department, setDepartment] = usePersistedState('civiclens_em_dept', 'all')
  const [language, setLanguage] = usePersistedState('civiclens_em_lang', 'all')
  const [urgency, setUrgency] = usePersistedState('civiclens_em_urg', 'all')
  const [liveData, setLiveData] = useState<any>(null)
  const [loadingLive, setLoadingLive] = useState(false)

  // Topic complaint inspection
  const [inspectedTopic, setInspectedTopic] = useState<{ label: string; complaints: any[] } | null>(null)

  // Historical filters
  const [histDataset, setHistDataset] = usePersistedState<'combined' | 'bbmp' | 'nyc311'>('civiclens_em_hist_ds', 'combined')
  const [histData, setHistData] = useState<any>(null)
  const [loadingHist, setLoadingHist] = useState(false)

  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'
  const inputCls = 'px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-transparent text-xs'

  const fetchLive = async () => {
    setLoadingLive(true)
    try {
      const params = new URLSearchParams({
        date_range: dateRange,
        location: locationFilter.trim() || 'all',
        department,
        language,
        urgency,
      })
      if (dateRange === 'custom') {
        if (startDate) params.set('start_date', startDate)
        if (endDate) params.set('end_date', endDate)
      }
      const res = await fetch(`/api/topics/live?${params.toString()}`)
      const data = await res.json()
      setLiveData(data)
    } finally {
      setLoadingLive(false)
    }
  }

  const fetchHistorical = async (ds: string) => {
    setLoadingHist(true)
    try {
      const res = await fetch(`/api/topics/historical?dataset=${ds}`)
      setHistData(await res.json())
    } finally {
      setLoadingHist(false)
    }
  }

  useEffect(() => {
    if (sourceMode === 'live') fetchLive()
    else fetchHistorical(histDataset)
  }, [sourceMode, dateRange, department, language, urgency, histDataset])

  const inspectTopic = async (topicId: number, label: string) => {
    const res = await fetch(`/api/topics/${topicId}/complaints`)
    if (res.ok) {
      const data = await res.json()
      setInspectedTopic({ label, complaints: data.complaints || [] })
    }
  }

  const renderEmbeddingSvg = (pts: any[]) => {
    if (!pts || !pts.length) return null
    const colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899', '#14b8a6', '#f97316']
    const xs = pts.map((p: any) => p.x)
    const ys = pts.map((p: any) => p.y)
    const minX = Math.min(...xs, -1), maxX = Math.max(...xs, 1)
    const minY = Math.min(...ys, -1), maxY = Math.max(...ys, 1)
    return (
      <div className={`p-5 rounded-xl border ${card}`}>
        <h3 className="font-semibold mb-2 text-sm">2D Complaint Embedding Projection (Norm SVD)</h3>
        <svg viewBox="0 0 400 220" className="w-full h-56 bg-slate-100 dark:bg-slate-900 rounded-lg">
          {pts.map((p: any, i: number) => {
            const cx = 20 + ((p.x - minX) / Math.max(maxX - minX, 1e-6)) * 360
            const cy = 200 - ((p.y - minY) / Math.max(maxY - minY, 1e-6)) * 180
            return (
              <circle key={i} cx={cx} cy={cy} r={2.8} fill={colors[p.topic_id % colors.length]} opacity={0.8}>
                <title>{`${p.topic_label || `Topic #${p.topic_id}`}: ${p.text_preview}`}</title>
              </circle>
            )
          })}
        </svg>
      </div>
    )
  }

  const renderClusteringTable = (comp: any[]) => (
    <div className={`p-5 rounded-xl border ${card} overflow-x-auto`}>
      <h3 className="font-semibold mb-3 text-sm">Unsupervised Topic & Clustering Comparison</h3>
      <table className="w-full text-xs text-left">
        <thead className="border-b border-slate-200 dark:border-slate-700">
          <tr>
            <th className="py-2">Method</th>
            <th className="py-2">Clusters</th>
            <th className="py-2">UMass Coherence</th>
            <th className="py-2">Silhouette</th>
            <th className="py-2">Davies-Bouldin</th>
          </tr>
        </thead>
        <tbody>
          {comp.map((c: any) => (
            <tr key={c.method} className="border-b border-slate-200/50 dark:border-slate-700/50">
              <td className="py-2 font-medium">{c.method}</td>
              <td className="py-2">{c.n_topics}</td>
              <td className="py-2 font-mono">{c.umass_coherence !== null && c.umass_coherence !== undefined ? c.umass_coherence : 'N/A'}</td>
              <td className="py-2 font-mono">{c.silhouette !== null && c.silhouette !== undefined ? c.silhouette : 'N/A'}</td>
              <td className="py-2 font-mono">{c.davies_bouldin !== null && c.davies_bouldin !== undefined ? c.davies_bouldin : 'N/A'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )

  const stats = liveData?.stats
  const dists = liveData?.distributions
  const trends = liveData?.trends
  const topicDiscovery = liveData?.topic_discovery

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap justify-between items-center gap-3">
        <div>
          <h2 className="text-2xl font-bold">Emerging Civic Issues & Topic Discovery</h2>
          <p className="text-sm opacity-75">Live operational issue intelligence separated strictly from historical research benchmarks.</p>
        </div>

        {/* Source Selector */}
        <div className="flex p-1 rounded-xl bg-slate-200 dark:bg-slate-800 text-xs font-medium">
          <button
            onClick={() => setSourceMode('live')}
            className={`px-3.5 py-1.5 rounded-lg transition-colors ${sourceMode === 'live' ? 'bg-blue-600 text-white' : 'opacity-75'}`}
          >
            Live Registered Complaints
          </button>
          <button
            onClick={() => setSourceMode('historical')}
            className={`px-3.5 py-1.5 rounded-lg transition-colors ${sourceMode === 'historical' ? 'bg-blue-600 text-white' : 'opacity-75'}`}
          >
            Historical Research Dataset
          </button>
        </div>
      </div>

      {sourceMode === 'live' ? (
        <div className="space-y-6">
          {/* Filters */}
          <div className={`p-4 rounded-xl border ${card} flex flex-wrap gap-2.5 items-center`}>
            <select value={dateRange} onChange={(e) => setDateRange(e.target.value)} className={inputCls}>
              <option value="all">All Registered</option>
              <option value="today">Today</option>
              <option value="7d">Last 7 Days</option>
              <option value="30d">Last 30 Days</option>
              <option value="custom">Custom Range</option>
            </select>
            {dateRange === 'custom' && (
              <>
                <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className={inputCls} />
                <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className={inputCls} />
              </>
            )}
            <input
              type="text"
              value={locationFilter}
              onChange={(e) => setLocationFilter(e.target.value)}
              placeholder="Filter location..."
              className={`${inputCls} w-36`}
            />
            <select value={department} onChange={(e) => setDepartment(e.target.value)} className={inputCls}>
              {DEPARTMENTS.map((d) => <option key={d} value={d}>{d === 'all' ? 'All Departments' : d}</option>)}
            </select>
            <select value={language} onChange={(e) => setLanguage(e.target.value)} className={inputCls}>
              <option value="all">All Languages</option>
              <option value="en">English</option>
              <option value="hi">Hindi</option>
              <option value="hinglish">Hinglish</option>
            </select>
            <select value={urgency} onChange={(e) => setUrgency(e.target.value)} className={inputCls}>
              <option value="all">All Urgencies</option>
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
            <button onClick={fetchLive} disabled={loadingLive} className="px-3 py-1.5 rounded-lg bg-blue-600 text-white text-xs font-medium flex items-center gap-1.5 ml-auto">
              <RefreshCw className={`w-3.5 h-3.5 ${loadingLive ? 'animate-spin' : ''}`} /> Refresh
            </button>
          </div>

          {/* Live KPI Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <div className={`p-3.5 rounded-xl border ${card}`}>
              <div className="text-[11px] opacity-65">Registered Reports</div>
              <div className="text-2xl font-bold">{stats?.total_registered_complaints ?? 0}</div>
              <div className="text-[11px] opacity-60">Active: {stats?.active_complaints ?? 0} | Resolved: {stats?.resolved_complaints ?? 0}</div>
            </div>
            <div className={`p-3.5 rounded-xl border ${card}`}>
              <div className="text-[11px] opacity-65">Unique Incidents</div>
              <div className="text-2xl font-bold text-indigo-500">{stats?.total_unique_incidents ?? 0}</div>
              <div className="text-[11px] opacity-60">Confirmed Dups: {stats?.confirmed_duplicate_reports ?? 0}</div>
            </div>
            <div className={`p-3.5 rounded-xl border ${card}`}>
              <div className="text-[11px] opacity-65">Most Frequent Issue</div>
              <div className="text-sm font-bold mt-1 truncate">{stats?.most_frequent_issue || '—'}</div>
              <div className="text-[11px] opacity-60">Top Loc: {stats?.most_affected_location || '—'}</div>
            </div>
            <div className={`p-3.5 rounded-xl border ${card}`}>
              <div className="text-[11px] opacity-65">Critical & High</div>
              <div className="text-2xl font-bold text-rose-500">{stats?.critical_and_high_count ?? 0}</div>
              <div className="text-[11px] opacity-60">Safety priority</div>
            </div>
            <div className={`p-3.5 rounded-xl border ${card}`}>
              <div className="text-[11px] opacity-65">Topics / Emerging</div>
              <div className="text-2xl font-bold text-emerald-500">{stats?.discovered_topics_count ?? 0} / {stats?.emerging_issues_count ?? 0}</div>
              <div className="text-[11px] opacity-60">Dynamic clusters</div>
            </div>
          </div>

          {stats?.total_registered_complaints === 0 ? (
            <div className={`p-8 rounded-xl border ${card} text-center text-sm opacity-75`}>
              No registered complaints available for live analysis.
            </div>
          ) : (
            <>
              {/* Descriptive Distributions (Always shown even for small datasets) */}
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
                {[
                  ['Department Distribution', dists?.department],
                  ['Urgency Distribution', dists?.urgency],
                  ['Language Distribution', dists?.language],
                  ['Most Affected Locations', dists?.location],
                ].map(([title, map]: any) => (
                  <div key={title} className={`p-4 rounded-xl border ${card} space-y-2`}>
                    <div className="font-semibold text-xs">{title}</div>
                    {Object.entries(map || {}).slice(0, 6).map(([k, v]: any) => (
                      <div key={k} className="flex justify-between">
                        <span className="truncate pr-2">{k}</span>
                        <span className="font-mono font-semibold">{v}</span>
                      </div>
                    ))}
                    {Object.keys(map || {}).length === 0 && <div className="opacity-50">None recorded</div>}
                  </div>
                ))}
              </div>

              {/* Frequent vs Emerging vs Critical Trends */}
              <div className={`p-5 rounded-xl border ${card} space-y-3`}>
                <h3 className="font-semibold text-sm">Temporal Trend & Emerging Issue Detection</h3>
                {trends?.trend_message && (
                  <div className="text-xs opacity-75 flex items-center gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-500" /> {trends.trend_message}
                  </div>
                )}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
                  <div className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 space-y-1">
                    <div className="font-semibold text-blue-500">Frequent Issues (Volume)</div>
                    {(trends?.frequent_issues || []).map((f: any) => (
                      <div key={f.category}>{f.category}: {f.count} ({f.share_pct}%)</div>
                    ))}
                  </div>
                  <div className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 space-y-1">
                    <div className="font-semibold text-amber-500">Emerging Issues (Increasing Rate)</div>
                    {(trends?.emerging_issues || []).length ? (
                      trends.emerging_issues.map((e: any) => (
                        <div key={e.category}>{e.category}: +{e.pct_change}% ({e.earlier_count} → {e.recent_count})</div>
                      ))
                    ) : (
                      <div className="opacity-65">No emerging spikes detected</div>
                    )}
                  </div>
                  <div className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 space-y-1">
                    <div className="font-semibold text-rose-500">Critical / High Safety Issues</div>
                    {(trends?.critical_issues || []).length ? (
                      trends.critical_issues.map((c: any) => (
                        <div key={c.category}>{c.category}: {c.count}</div>
                      ))
                    ) : (
                      <div className="opacity-65">None</div>
                    )}
                  </div>
                </div>
              </div>

              {/* Topic Discovery or Insufficient Data Notice */}
              {topicDiscovery?.status !== 'ok' ? (
                <div className={`p-5 rounded-xl border border-amber-500/40 bg-amber-500/10 text-sm`}>
                  {topicDiscovery?.status_message}
                </div>
              ) : (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className={`p-5 rounded-xl border ${card} space-y-3`}>
                    <h3 className="font-semibold text-sm">Discovered Live Topics ({topicDiscovery.topics.length})</h3>
                    {topicDiscovery.topics.map((t: any) => (
                      <div key={t.topic_id} className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 text-xs space-y-1.5">
                        <div className="flex justify-between items-center font-semibold">
                          <span>Topic #{t.topic_id} — {t.label}</span>
                          <span>{t.document_count} reports ({t.unique_incident_count} incidents)</span>
                        </div>
                        <div className="text-blue-500 font-mono">{t.keywords.join(' • ')}</div>
                        <div className="opacity-75 italic">"{t.representative_texts?.[0]}"</div>
                        <div className="flex justify-between items-center pt-1">
                          <span className="opacity-65">
                            Locations: {t.top_locations?.map((l: any) => `${l.location} (${l.count})`).join(', ') || 'Unspecified'}
                          </span>
                          <button
                            onClick={() => inspectTopic(t.topic_id, t.label)}
                            className="px-2.5 py-1 rounded bg-blue-600/15 text-blue-600 dark:text-blue-300 font-medium flex items-center gap-1"
                          >
                            <Eye className="w-3 h-3" /> Inspect Complaints
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                  <div className="space-y-6">
                    {renderClusteringTable(topicDiscovery.comparison || [])}
                    {renderEmbeddingSvg(topicDiscovery.embedding_points || [])}
                  </div>
                </div>
              )}

              {inspectedTopic && (
                <div className={`p-5 rounded-xl border ${card} space-y-2`}>
                  <div className="flex justify-between items-center">
                    <h3 className="font-semibold text-sm">Complaints in "{inspectedTopic.label}" ({inspectedTopic.complaints.length})</h3>
                    <button onClick={() => setInspectedTopic(null)} className="text-xs text-rose-500">Close</button>
                  </div>
                  <div className="space-y-2 max-h-60 overflow-y-auto text-xs">
                    {inspectedTopic.complaints.map((c) => (
                      <div key={c.complaint_id} className="p-2.5 rounded bg-slate-100 dark:bg-slate-900">
                        <span className="font-mono font-semibold">{c.complaint_id}</span> • {c.category} • {c.urgency} • {c.location || 'Unknown loc'} — {c.text}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      ) : (
        /* HISTORICAL RESEARCH ANALYSIS */
        <div className="space-y-6">
          <div className="p-4 rounded-xl border border-indigo-500/40 bg-indigo-500/10 flex flex-wrap justify-between items-center gap-3 text-xs">
            <div>
              <b>Historical Research Analysis</b> — Offline benchmark over BBMP & NYC 311 datasets (not live municipal conditions).
            </div>
            <select
              value={histDataset}
              onChange={(e) => setHistDataset(e.target.value as any)}
              className={inputCls}
              disabled={loadingHist}
            >
              <option value="combined">Combined Historical Dataset</option>
              <option value="bbmp">BBMP Bengaluru</option>
              <option value="nyc311">NYC 311</option>
            </select>
          </div>

          {histData && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className={`p-5 rounded-xl border ${card} space-y-3`}>
                <h3 className="font-semibold text-sm">Historical Discovered Topics ({histData.label || histDataset})</h3>
                {(histData.topics || []).map((t: any) => (
                  <div key={t.topic_id} className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 text-xs space-y-1">
                    <div className="flex justify-between font-semibold">
                      <span>Topic #{t.topic_id}{t.label ? ` — ${t.label}` : ''}</span>
                      <span>{t.document_count} complaints</span>
                    </div>
                    <div className="text-blue-500 font-mono">{t.keywords?.join(' • ')}</div>
                  </div>
                ))}
              </div>
              <div className="space-y-6">
                {renderClusteringTable(histData.comparison || [])}
                {renderEmbeddingSvg(histData.embedding_points || [])}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
