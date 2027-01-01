import { useState } from 'react'
import study from '../../benchmarks/equal_budget.json'
import csv from '../../benchmarks/equal_budget.csv?url'
import evidence from '../../benchmarks/equal_budget.json?url'
import './budget.css'

const pct = (value: number) => (value * 100).toFixed(2) + '%'
const signed = (value: number) => (value > 0 ? '+' : '') + value.toFixed(2)
const components = ['cooler', 'valve', 'pump', 'accumulator'] as const

export default function Budget() {
  const [chosen, setChosen] = useState(50)
  const row = study.rows.find(entry => entry.percent === chosen)!
  const { fixed, ranked } = row
  const total = study.cycles * components.length
  const difference = ranked.correct - fixed.correct
  const group = study.extra === 'flow_power' ? 'flow and power' : 'temperature'
  const series = [
    { label: 'Fixed intervals', data: fixed },
    { label: 'Uncertainty first', data: ranked },
  ]
  return <section className="panel quota" aria-label="Equal-budget comparison">
    <div className="panel-heading"><h2>Which cycles get a second reading?</h2><span className="small-label">UCI · {study.cycles} cycles</span></div>
    <div className="quota-body">
      <p>Measure pressure for every cycle. Spend the remaining budget on {group} readings at regular intervals, or prioritize the least certain pressure predictions.</p>
      <div className="quota-top">
        <fieldset><legend>Share of cycles inspected twice</legend>
          <div className="quota-picks">{study.rows.map(entry => <button
            type="button" aria-pressed={chosen === entry.percent}
            key={entry.percent} onClick={() => setChosen(entry.percent)}>{entry.percent}%</button>)}</div>
        </fieldset>
        <div className="quota-cost"><strong>{row.cost.toLocaleString('en-US')} units</strong>
          <span>{row.upgrades} extra readings per strategy</span></div>
      </div>
      <div className="quota-result" aria-live="polite">
        <div><span>Accuracy difference</span><strong>{signed(row.delta_pp)} pp</strong>
          <span>{difference > 0 ? '+' : ''}{difference} correct out of {total.toLocaleString('en-US')} predictions</span></div>
        <div><span>Correct diagnoses per cycle</span><strong>{row.wins} better · {row.losses} worse</strong>
          <span>Same count in {row.ties} cycles</span></div>
        <div><span>One block omitted</span><strong>{signed(row.block_range[0])} to {signed(row.block_range[1])}</strong>
          <span>Percentage points across {study.blocks} omissions</span></div>
      </div>
      <div className="quota-grid">
        <div><h3>Correct predictions by component</h3>
          <div className="quota-key">{series.map(s => <span key={s.label}>{s.label}</span>)}</div>
          {components.map(c => <div key={c} className="quota-item">
            <span>{c}</span><div>{series.map(s => <div className="quota-track" key={s.label}>
              <i style={{ width: pct(s.data.components[c] / study.cycles) }} />
              <b aria-label={s.label}>{s.data.components[c]}</b>
            </div>)}</div></div>)}
        </div>
        <div><h3>Same cycles, same total cost</h3>
          <table aria-label="Equal cost scores"><thead><tr><th>Metric</th><th>Fixed</th><th>Ranked</th></tr></thead>
            <tbody>
              <tr><th>Accuracy</th><td>{pct(fixed.accuracy)}</td><td>{pct(ranked.accuracy)}</td></tr>
              <tr><th>Macro F1</th><td>{fixed.macro_f1.toFixed(3)}</td><td>{ranked.macro_f1.toFixed(3)}</td></tr>
              <tr><th>Severe recall</th><td>{pct(fixed.severe_recall)}</td><td>{pct(ranked.severe_recall)}</td></tr>
            </tbody>
          </table>
          <p>Random allocation averaged {pct(row.random_accuracy)} accuracy across 200 seeded draws. Severe recall covers {fixed.severe_total} severe labels.</p>
        </div>
      </div>
      <details><summary>How to interpret this replay</summary>
        <p>Separate random forests were fitted on {study.training_cycles} training cycles. The additional group was selected using {study.policy_cycles} policy cycles. Decisions use pressure scores only. All {study.cycles} test cycles come from a previously studied split. Quotas are fixed across the batch. Live streaming could change the result.</p>
        <p>The range omits one proxy block at a time and keeps the original decisions. It measures sensitivity, not statistical significance. Costs are simulated. One cycle contributes four predictions.</p>
        <p>Source · Helwig, Pignanelli &amp; Schütze, UCI 447 (2015), <a href="https://doi.org/10.24432/C5CW21">dataset</a> under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Downloads contain derived decisions and metrics.</p>
      </details>
      <div className="quota-links">
        <a href={csv} download="equal-budget.csv">Paired cycles CSV ↓</a>
        <a href={evidence} download="equal-budget.json">Scores JSON ↓</a>
        <a href="https://github.com/emreedonmez/hydroscope/blob/main/docs/BUDGET_PROTOCOL.md">Reproduce the experiment ↗</a>
      </div>
    </div>
  </section>
}
