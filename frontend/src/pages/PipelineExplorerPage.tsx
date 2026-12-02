import React from 'react'
import type { AnalysisResponse } from '../types'

export const PipelineExplorerPage: React.FC<{ result: AnalysisResponse | null; darkMode: boolean }> = ({ result, darkMode }) => {
  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'

  if (!result) {
    return (
      <div className={`p-8 rounded-xl border ${card} text-center text-sm opacity-75`}>
        Run a complaint on the <b>Analyse Complaint</b> page first to inspect every intermediate NLP pipeline stage.
      </div>
    )
  }

  const t = result.pipeline_trace
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">NLP Pipeline Explorer</h2>
        <p className="text-sm opacity-75">Step-by-step inspection of Unicode normalization, PII redaction, transliteration, tokenization, lemmatization, and POS tagging.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs font-semibold uppercase opacity-60 mb-1">1. Original Text</div>
          <div className="text-sm font-mono">{t.original_text}</div>
        </div>
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs font-semibold uppercase opacity-60 mb-1">2. PII Anonymized Text</div>
          <div className="text-sm font-mono">{t.anonymized_text}</div>
        </div>
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs font-semibold uppercase opacity-60 mb-1">3. Normalized Text</div>
          <div className="text-sm font-mono">{t.normalized_text}</div>
        </div>
        <div className={`p-4 rounded-xl border ${card}`}>
          <div className="text-xs font-semibold uppercase opacity-60 mb-1">4. Romanized Hindi Transliteration & Gloss</div>
          <div className="text-sm font-mono">{t.transliterated_text}</div>
        </div>
      </div>

      <div className={`p-5 rounded-xl border ${card} space-y-4`}>
        <div>
          <div className="text-xs font-semibold uppercase opacity-60 mb-2">5. Tokens, Word-Level Language ID & POS Tags</div>
          <div className="flex flex-wrap gap-2">
            {t.pos_tags.map((p, idx) => (
              <div key={idx} className="px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-900 text-xs border border-slate-200 dark:border-slate-700">
                <span className="font-semibold">{p.token}</span>
                <span className="ml-1.5 text-[10px] px-1 rounded bg-blue-500/20 text-blue-600 dark:text-blue-300">{p.pos}</span>
                <span className="ml-1 text-[10px] opacity-60">{t.word_languages[idx]?.lang}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-3 border-t border-slate-200 dark:border-slate-700 text-xs">
          <div>
            <b>Lemmas (WordNet):</b> <span className="font-mono">{t.lemmas.join(', ')}</span>
          </div>
          <div>
            <b>Stems (Porter):</b> <span className="font-mono">{(t as any).stems?.join(', ') || '—'}</span>
          </div>
          <div>
            <b>Durations / Negations:</b> <span className="font-mono">{[...t.durations, ...t.negations_found].join(', ') || 'None'}</span>
          </div>
        </div>

        <div className="pt-3 border-t border-slate-200 dark:border-slate-700">
          <div className="text-xs font-semibold uppercase opacity-60 mb-1">6. Final Classical Model Representation</div>
          <div className="text-xs font-mono p-2.5 rounded bg-slate-100 dark:bg-slate-900">{t.model_input_text}</div>
        </div>
      </div>
    </div>
  )
}
