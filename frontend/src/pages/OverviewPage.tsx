import React from 'react'

interface Props {
  analytics: any
  metrics: any
  darkMode: boolean
}

export const OverviewPage: React.FC<Props> = ({ analytics, metrics, darkMode }) => {
  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'
  const cats = Object.entries((analytics?.category_distribution || {}) as Record<string, number>)
  const maxCat = Math.max(...cats.map(([, v]) => v), 1)
  const sources = Object.entries((analytics?.source_distribution || {}) as Record<string, number>)

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Overview Dashboard</h2>
        <p className="text-sm opacity-75">Real-time operational summary from unified municipal grievances and live inference queue.</p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs uppercase tracking-wider opacity-70">Total Dataset Grievances</div>
          <div className="text-3xl font-bold mt-1">{(analytics?.dataset_total ?? 0).toLocaleString()}</div>
          <div className="text-xs text-blue-500 mt-1">BBMP + NYC 311</div>
        </div>
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs uppercase tracking-wider opacity-70">Exact Duplicate Texts</div>
          <div className="text-3xl font-bold mt-1">{(analytics?.duplicate_exact_texts ?? 0).toLocaleString()}</div>
          <div className="text-xs text-amber-500 mt-1">Deduplicated in splits</div>
        </div>
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs uppercase tracking-wider opacity-70">Live Analyzed (SQLite)</div>
          <div className="text-3xl font-bold mt-1">{analytics?.live_analyzed_count ?? 0}</div>
          <div className="text-xs text-emerald-500 mt-1">Persisted locally</div>
        </div>
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs uppercase tracking-wider opacity-70">Pending Human Review</div>
          <div className="text-3xl font-bold mt-1 text-rose-500">{analytics?.pending_human_review ?? 0}</div>
          <div className="text-xs opacity-70 mt-1">Low conf / Critical</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className={`lg:col-span-2 p-5 rounded-xl border ${card}`}>
          <h3 className="font-semibold mb-4">Department / Category Distribution</h3>
          <div className="space-y-2.5">
            {cats.map(([cat, count]) => (
              <div key={cat} className="space-y-1">
                <div className="flex justify-between text-xs font-medium">
                  <span>{cat}</span>
                  <span>{count.toLocaleString()}</span>
                </div>
                <div className="w-full h-2.5 rounded-full bg-slate-200 dark:bg-slate-700 overflow-hidden">
                  <div
                    className="h-full bg-blue-600 rounded-full"
                    style={{ width: `${Math.round((count / maxCat) * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className={`p-5 rounded-xl border ${card} space-y-5`}>
          <div>
            <h3 className="font-semibold mb-3">Dataset Sources</h3>
            <div className="space-y-2">
              {sources.map(([src, cnt]) => (
                <div key={src} className="flex justify-between items-center p-2.5 rounded-lg bg-slate-100 dark:bg-slate-700/50 text-sm">
                  <span className="font-medium">{src}</span>
                  <span className="font-mono font-semibold">{cnt.toLocaleString()}</span>
                </div>
              ))}
            </div>
          </div>

          <div>
            <h3 className="font-semibold mb-2">Top Recurring Terms</h3>
            <div className="flex flex-wrap gap-1.5">
              {(analytics?.top_unigrams || []).slice(0, 10).map(([w, c]: [string, number]) => (
                <span key={w} className="px-2.5 py-1 rounded-full text-xs bg-blue-50 text-blue-700 dark:bg-blue-900/40 dark:text-blue-200">
                  {w} ({c})
                </span>
              ))}
            </div>
          </div>

          {metrics?.eda && (
            <div className="text-xs opacity-75 pt-2 border-t border-slate-200 dark:border-slate-700">
              Vocabulary size: <b>{metrics.eda.vocab_size?.toLocaleString()}</b> | Avg words: <b>{metrics.eda.avg_word_length}</b>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
