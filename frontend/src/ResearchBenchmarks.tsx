import { useEffect, useState } from 'react'
import { Chart } from './Chart'
import { getStudy, policyName, researchFiles } from './research'
import type { DatasetKey, Matched, Score, StudyResults } from './research'

const percent = (value: number | null) => value === null ? 'Unavailable' : (value * 100).toFixed(2) + '%'
const measures = {
  accuracy: 'Accuracy', macro_f1: 'Macro F1', severe_recall: 'Severe-fault recall',
  expected_loss: 'Expected action loss', realized_loss: 'Realized action loss', coverage: 'Operational coverage',
} as const
type Measure = keyof typeof measures

export default function ResearchBenchmarks({ staticReplay }: { staticReplay: boolean }) {
  const [files, setFiles] = useState<Awaited<ReturnType<typeof researchFiles>>>()
  const [result, setResult] = useState<StudyResults>()
  const [problem, setProblem] = useState('')
  const [source, setSource] = useState<DatasetKey>('uci')
  const [loss, setLoss] = useState('balanced')
  const [metric, setMetric] = useState<Measure>('accuracy')
  useEffect(() => {
    let cancelled = false
    async function load() {
      try {
        const links = await researchFiles(staticReplay)
        const data = await getStudy<StudyResults>(links.results)
        if (!cancelled) { setFiles(links); setResult(data) }
      } catch (error) {
        if (!cancelled) setProblem(error instanceof Error ? error.message : String(error))
      }
    }
    void load()
    return () => { cancelled = true }
  }, [staticReplay])
  if (problem) return <div className="notice error" role="alert">{problem}</div>
  if (!result || !files) return <div className="notice" role="status">Loading executed V2 results…</div>
  const study = result.uci.policy_studies[loss]
  const curves = source === 'uci' ? study.curves : result.aviation.policy_curves
  const names = Array.from(new Set(curves.map(item => item.policy)))
  const costMetric = metric === 'expected_loss' || metric === 'realized_loss'
  const chartRows = (ys: Score[]) => ys.flatMap(item => {
    const value = item[metric]
    return value === null ? [] : [[item.cost, costMetric ? value : value * 100] as [number, number]]
  })
  const series = names.map(key => ({ name: policyName(key), points: chartRows(curves.filter(item => item.policy === key)) })).filter(row => row.points.length)
  const frontier = source === 'uci' ? study.frontiers[metric] : undefined
  if (frontier) series.push({ name: 'Pareto frontier', points: chartRows([...frontier].sort((a, b) => a.cost - b.cost)) })
  const cap = Math.max(...curves.map(row => row.budget))
  const matched = Object.entries(study.matched)
  const selected = matched.filter((entry): entry is [string, Matched] => entry[1].status === 'evaluated')
  return <>
    <section className="panel">
      <div className="panel-heading"><h2>V2 scientific benchmarks</h2></div>
      <div className="toolbar research-controls">
        <label>Experimental system <select value={source} onChange={event => {
          setSource(event.target.value as DatasetKey)
          setMetric('accuracy')
        }}><option value="uci">UCI hydraulic test rig</option><option value="aviation">Aviation piston pump</option></select></label>
        {source === 'uci' && <label>Diagnostic costs <select value={loss} onChange={event => setLoss(event.target.value)}>
          <option value="balanced">Balanced</option><option value="severe_sensitive">Severe-fault sensitive</option><option value="inspection_sensitive">Inspection sensitive</option>
        </select></label>}
        <label>Chart outcome <select value={metric} onChange={event => setMetric(event.target.value as Measure)}>
          {Object.entries(measures).filter(([key]) => source === 'uci' || key !== 'severe_recall').map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select></label>
      </div>
      <p className="panel-note">{source === 'uci'
        ? `${result.uci.test_count} previously studied UCI test cycles. Hard caps limit each case. Matching targets the development-set mean of ${result.uci.target_mean_cost.toFixed(2)} units.`
        : `${result.aviation.unique_windows} windows from ${result.aviation.files} disjoint recording files in two-fold evaluation. ${result.aviation.calibration}`}</p>
      <div className="chart-body">{series.length > 0 && <Chart x="Mean sensor cost" y={costMetric ? measures[metric] : measures[metric] + ' (%)'} series={series} />}</div>
    </section>
    <section className="panel">
      <div className="panel-heading"><h2>Policies at the maximum hard cap</h2><span className="small-label">{cap} units per case</span></div>
      <div className="scroll-table"><table>
        <thead><tr><th>Policy</th><th>Mean cost</th><th>Accuracy</th><th>Macro F1</th><th>Severe recall</th><th>Action loss</th><th>Abstained</th></tr></thead>
        <tbody>{curves.filter(row => row.budget === cap).map(row => <tr key={row.policy}><td>{policyName(row.policy)}</td><td>{row.cost.toFixed(2)}</td><td>{percent(row.accuracy)}</td><td>{row.macro_f1.toFixed(3)}</td><td>{percent(row.severe_recall)}</td><td>{row.realized_loss.toFixed(3)}</td><td>{percent(row.abstention)}</td></tr>)}</tbody>
      </table></div>
    </section>
    {source === 'uci' ? <>
      <section className="panel">
        <div className="panel-heading"><h2>Budget matching</h2><span className="small-label">Development target 5.60 units</span></div>
        <div className="scroll-table"><table><thead><tr><th>Policy</th><th>Test mean</th><th>Deviation</th><th>Expected test mean</th><th>Accuracy</th><th>Severe recall</th><th>Total loss</th></tr></thead>
          <tbody>{matched.map(([key, row]) => <tr key={key}><td>{policyName(key)}</td>{row.status === 'evaluated' ?
            <><td>{row.cost.toFixed(2)}</td><td>{row.cost_deviation.toFixed(2)}</td><td>{row.expected_test_cost.toFixed(2)}</td><td>{percent(row.accuracy)}</td><td>{percent(row.severe_recall)}</td><td>{row.total_loss.toFixed(3)}</td></> :
            <td colSpan={6}>{row.reason}</td>}</tr>)}</tbody>
        </table></div>
      </section>
      <section className="panel">
        <div className="panel-heading"><h2>Paired accuracy differences</h2><span className="small-label">95% proxy-block intervals</span></div>
        <div className="scroll-table"><table><thead><tr><th>Comparison</th><th>Difference</th><th>Interval</th><th>Improved cases</th><th>Worsened cases</th></tr></thead>
          <tbody>{Object.entries(study.paired).map(([key, row]) => {
            const [policy, baseline] = key.split('_minus_')
            const interval = row.interval_95.accuracy
            return <tr key={key}><td>{policyName(policy.replace('_cap8', ''))} vs. {policyName(baseline)}</td>
              <td>{((row.difference.accuracy ?? 0) * 100).toFixed(2)} pp</td>
              <td>{interval ? `${(interval[0] * 100).toFixed(2)} to ${(interval[1] * 100).toFixed(2)} pp` : 'Unavailable'}</td>
              <td>{row.improved_cases}</td><td>{row.worsened_cases}</td></tr>
          })}</tbody>
        </table></div>
      </section>
      <section className="panel">
        <div className="panel-heading"><h2>Selective risk under confidence thresholds</h2></div>
        <div className="chart-body"><Chart x="Coverage (%)" y="Classification error (%)" series={selected.map(([key, row]) => ({
          name: policyName(key), points: row.selective.flatMap(point => point.error === null ? [] : [[100 * point.coverage, 100 * point.error] as [number, number]])
        }))} /></div>
      </section>
      <details className="panel research-details">
        <summary>Component scores and sensor acquisition frequencies</summary>
        <div className="scroll-table"><table><thead><tr><th>Policy</th><th>Evidence</th><th>Observed value</th></tr></thead>
          <tbody>{selected.flatMap(([key, row]) => [
            ...Object.entries(row.frequency).map(([group, frequency]) => <tr key={key + group}><td>{policyName(key)}</td><td>{group.replaceAll('_', ' ')}</td><td>{percent(frequency)} acquired</td></tr>),
            ...Object.entries(row.components).map(([name, component]) => <tr key={key + name}><td>{policyName(key)}</td><td>{name}</td><td>{percent(component.accuracy)} accuracy</td></tr>),
          ])}</tbody>
        </table></div>
      </details>
      <section className="panel">
        <div className="panel-heading"><h2>Prediction sets at nominal 90% coverage</h2></div>
        <p className="panel-note">Observed coverage on correlated rig cycles. Exchangeability is unverified.</p>
        <div className="scroll-table"><table><thead><tr><th>Policy</th><th>Component</th><th>Coverage</th><th>Mean size</th><th>Singletons</th></tr></thead>
          <tbody>{Object.entries(result.uci.conformal.policies).flatMap(([key, components]) =>
            Object.entries(components).map(([name, rows]) => {
              const row = rows.find(value => value.nominal_coverage === 0.9)
              return row && <tr key={key + name}><td>{policyName(key)}</td><td>{name}</td><td>{percent(row.coverage)}</td><td>{row.mean_set_size.toFixed(2)}</td><td>{percent(row.singleton_coverage)}</td></tr>
            }))}</tbody>
        </table></div>
      </section>
      <section className="panel"><div className="panel-heading"><h2>Held-combination novelty detection</h2></div>
        <p className="panel-note">Isolation Forest AUROC {result.uci.novelty.auroc.toFixed(3)}. Detection recall {percent(result.uci.novelty.unknown_recall)}. False alarms on known combinations {percent(result.uci.novelty.known_false_alarm)}. Selective error on retained known cases {percent(result.uci.novelty.known_selective_error)}.</p>
      </section>
    </> : <section className="panel">
      <div className="panel-heading"><h2>Replicated model comparison</h2></div>
      <div className="scroll-table"><table><thead><tr><th>Model</th><th>Recording-holdout window accuracy</th><th>Macro F1</th></tr></thead>
        <tbody>{Object.entries(result.aviation.models).map(([name, row]) => <tr key={name}><td>{name.replaceAll('_', ' ')}</td><td>{percent(row.accuracy)}</td><td>{row.macro_f1.toFixed(3)}</td></tr>)}</tbody>
      </table></div>
      <p className="panel-note">Zero shot: {result.aviation.zero_shot.reason} Few shot: {result.aviation.few_shot.reason}</p>
    </section>}
    <div className="toolbar panel">
      <a className="quiet-button" href={files.results} download="hydroscope-v2-results.json">Download results JSON</a>
      <a className="quiet-button" href={files.metrics} download="hydroscope-v2-metrics.csv">Download benchmark CSV</a>
      <a className="quiet-button" href={files.cases} download="hydroscope-v2-paired-cases.csv">Download paired cases CSV</a>
      <a className="quiet-button" href={files.config} download="hydroscope-v2-configuration.json">Download experiment configuration</a>
    </div>
  </>
}
