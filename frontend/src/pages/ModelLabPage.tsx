import React from 'react'

export const ModelLabPage: React.FC<{ models: any; metrics: any; darkMode: boolean }> = ({ models, metrics, darkMode }) => {
  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'
  const classical = models?.classical?.models || []
  const neural = models?.neural?.models || []
  const urgency = models?.urgency || {}
  const ner = models?.ner || {}
  const ablation = metrics?.ablation || {}
  const robustness = metrics?.robustness || {}
  const langPerf = metrics?.evaluation?.multilingual_benchmark_by_language || {}

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Model Laboratory & Experimental Results</h2>
        <p className="text-sm opacity-75">Actual held-out evaluation metrics, ablation studies, calibration, and robustness stress-tests.</p>
      </div>

      {/* Classical Models */}
      <div className={`p-5 rounded-xl border ${card} overflow-x-auto`}>
        <div className="flex justify-between items-center mb-3">
          <h3 className="font-semibold text-sm">Classical ML Models (Selected by Val F1: {models?.classical?.selected_by_val_macro_f1 || '—'})</h3>
          {models?.classical?.calibration && (
            <span className="text-xs font-mono text-emerald-500">
              ECE: {models.classical.calibration.uncalibrated?.ece} → {models.classical.calibration.calibrated?.ece} (T={models.classical.calibration.temperature})
            </span>
          )}
        </div>
        <table className="w-full text-xs text-left">
          <thead className="border-b border-slate-200 dark:border-slate-700">
            <tr>
              <th className="py-2">Model</th>
              <th className="py-2">Features</th>
              <th className="py-2">Val F1</th>
              <th className="py-2">Test F1</th>
              <th className="py-2">Test Acc</th>
              <th className="py-2">Train (s)</th>
              <th className="py-2">Latency (ms)</th>
            </tr>
          </thead>
          <tbody>
            {classical.map((m: any, i: number) => (
              <tr key={i} className="border-b border-slate-200/50 dark:border-slate-700/50">
                <td className="py-2 font-medium">{m.model}</td>
                <td className="py-2">{m.features}</td>
                <td className="py-2 font-mono">{m.val_macro_f1}</td>
                <td className="py-2 font-mono font-semibold text-blue-500">{m.test_macro_f1}</td>
                <td className="py-2 font-mono">{m.test_accuracy}</td>
                <td className="py-2 font-mono">{m.train_time_sec}</td>
                <td className="py-2 font-mono">{m.inference_ms_per_sample}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Neural Models */}
      <div className={`p-5 rounded-xl border ${card} overflow-x-auto`}>
        <h3 className="font-semibold text-sm mb-3">From-Scratch Neural Models ({models?.neural?.mode || 'dev'} mode)</h3>
        <table className="w-full text-xs text-left">
          <thead className="border-b border-slate-200 dark:border-slate-700">
            <tr>
              <th className="py-2">Architecture</th>
              <th className="py-2">Device</th>
              <th className="py-2">Val F1</th>
              <th className="py-2">Test F1</th>
              <th className="py-2">Test Acc</th>
              <th className="py-2">Train (s)</th>
            </tr>
          </thead>
          <tbody>
            {neural.map((m: any, i: number) => (
              <tr key={i} className="border-b border-slate-200/50 dark:border-slate-700/50">
                <td className="py-2 font-medium">{m.model}</td>
                <td className="py-2 uppercase font-mono">{m.device}</td>
                <td className="py-2 font-mono">{m.val_macro_f1}</td>
                <td className="py-2 font-mono font-semibold text-blue-500">{m.test_macro_f1}</td>
                <td className="py-2 font-mono">{m.test_accuracy}</td>
                <td className="py-2 font-mono">{m.train_time_sec}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Urgency, NER & Language Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className={`p-4 rounded-xl border ${card} text-xs space-y-2`}>
          <h3 className="font-semibold text-sm">Urgency Evaluation</h3>
          {Object.entries(urgency).filter(([k]) => k !== 'eval_samples').map(([k, v]: [string, any]) => (
            <div key={k} className="p-2 rounded bg-slate-100 dark:bg-slate-900">
              <div className="font-semibold">{k}</div>
              <div>Macro F1: {v.macro_f1} | Crit Prec: {v.critical_precision} | MAE: {v.ordinal_mae}</div>
            </div>
          ))}
        </div>

        <div className={`p-4 rounded-xl border ${card} text-xs space-y-2`}>
          <h3 className="font-semibold text-sm">CRF NER (COMI-LINGUA)</h3>
          {ner?.f1 !== undefined ? (
            <div className="space-y-1 font-mono">
              <div>Train sents: {ner.train_sentences}</div>
              <div>Test sents: {ner.test_sentences}</div>
              <div>Precision: {ner.precision}</div>
              <div>Recall: {ner.recall}</div>
              <div className="text-blue-500 font-bold">Weighted F1: {ner.f1}</div>
            </div>
          ) : (
            <div className="opacity-60">CRF NER metrics not yet generated.</div>
          )}
        </div>

        <div className={`p-4 rounded-xl border ${card} text-xs space-y-2`}>
          <h3 className="font-semibold text-sm">Language-Specific Benchmark</h3>
          {Object.entries(langPerf).map(([lang, v]: [string, any]) => (
            <div key={lang} className="flex justify-between p-2 rounded bg-slate-100 dark:bg-slate-900">
              <span className="uppercase font-semibold">{lang} (n={v.samples})</span>
              <span className="font-mono">Acc: {v.accuracy} | F1: {v.macro_f1}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Ablation & Robustness */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className={`p-5 rounded-xl border ${card} text-xs space-y-3`}>
          <h3 className="font-semibold text-sm">Ablation: Duplicate Detection</h3>
          {(ablation.duplicate_detection || []).map((a: any) => (
            <div key={a.variant} className="flex justify-between border-b border-slate-200/40 dark:border-slate-700/40 pb-1.5">
              <span>{a.variant}</span>
              <span className="font-mono">F1: <b>{a.f1}</b> | PR-AUC: {a.pr_auc}</span>
            </div>
          ))}
          <h3 className="font-semibold text-sm pt-2">Ablation: Multilingual Processing</h3>
          {(ablation.multilingual_processing || []).map((a: any) => (
            <div key={a.variant} className="flex justify-between border-b border-slate-200/40 dark:border-slate-700/40 pb-1.5">
              <span>{a.variant}</span>
              <span className="font-mono">Hi/Hing Acc: <b>{a.hindi_hinglish_acc}</b></span>
            </div>
          ))}
        </div>

        <div className={`p-5 rounded-xl border ${card} text-xs space-y-2`}>
          <div className="flex justify-between items-center mb-2">
            <h3 className="font-semibold text-sm">Robustness Stress-Tests</h3>
            <span className="font-mono text-emerald-500 font-bold">
              Pass Rate: {((robustness.pass_rate || 0) * 100).toFixed(1)}% ({robustness.passed_cases}/{robustness.total_cases})
            </span>
          </div>
          {(robustness.cases || []).map((c: any) => (
            <div key={c.id} className="flex justify-between items-center p-2 rounded bg-slate-100 dark:bg-slate-900">
              <div>
                <span className="font-semibold">{c.type}</span>: {c.predicted_category} / {c.predicted_urgency}
              </div>
              <span className={c.passed ? 'text-emerald-500 font-bold' : 'text-rose-500 font-bold'}>
                {c.passed ? 'PASS' : 'FAIL'}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
