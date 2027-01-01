import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import {
  Activity, ArrowRight, Beaker, Boxes, ChartNoAxesCombined, ChevronRight,
  ClipboardList, Download, Fan, Gauge, GitFork, Layers3, LayoutGrid, PanelTop,
  Play, Radio, SlidersHorizontal, Waves,
} from 'lucide-react'
import * as api from './api'
import {
  channels, groups, groupLabel, kinds, kindLabel, labelCycle, pct, targets,
} from './model'
import type {
  Benchmark, Case, Component, Group, Kind, RecordRow, Request,
  Response, Signal, Simulation, Target,
} from './model'

const Chart = lazy(() => import('./Chart').then(module => ({ default: module.Chart })))
const Budget = lazy(() => import('./Budget'))
const ResearchBenchmarks = lazy(() => import('./ResearchBenchmarks'))
const ResearchReplay = lazy(() => import('./ResearchReplay'))

const views = [
  { id: 'overview', label: 'System Overview', icon: LayoutGrid },
  { id: 'diagnostics', label: 'Diagnostic Workbench', icon: SlidersHorizontal },
  { id: 'sensors', label: 'Sensor Explorer', icon: Activity },
  { id: 'robustness', label: 'Robustness Laboratory', icon: Beaker },
  { id: 'benchmarks', label: 'Benchmark Center', icon: ChartNoAxesCombined },
  { id: 'replay', label: 'Recorded Replay', icon: Play },
  { id: 'history', label: 'History & Reports', icon: ClipboardList },
] as const
type View = typeof views[number]['id']

const targetName: Record<Target, string> = { cooler: 'Cooler', valve: 'Valve', pump: 'Pump', accumulator: 'Accumulator' }
const targetIcon = { cooler: Fan, valve: GitFork, pump: Gauge, accumulator: Boxes }
const targetChannels = { cooler: 'TS1', valve: 'PS2', pump: 'EPS1', accumulator: 'PS3' }
const allGroups = groups.map(group => group.key)
const groupLabels: Record<string, string> = {
  adaptive: 'Adaptive', cheapest: 'Cheapest first', fixed: 'Fixed ordering', random: 'Seeded random',
  all: 'All groups', ...Object.fromEntries(groups.map(group => [group.key, `${group.label} only`])),
}
const defaultRequest = (cycle: number): Request => ({ cycle, initial: [], unavailable: [], budget: 8, adaptive: true })
const message = (error: unknown) => error instanceof Error ? error.message : String(error)

function useResource<T>(load: () => Promise<T>) {
  const [state, setState] = useState<{ value?: T; error?: string }>({})
  useEffect(() => {
    let active = true
    setState({})
    load().then(
      value => { if (active) setState({ value }) },
      error => { if (active) setState({ error: message(error) }) },
    )
    return () => { active = false }
  }, [load])
  return state
}

function Pending({ error, text = 'Loading recorded data…' }: { error?: string; text?: string }) {
  return <div className={error ? 'notice error' : 'notice'} role={error ? 'alert' : 'status'}>{error || text}</div>
}

function Panel({ title, detail, children, className = '' }: { title: string; detail?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={`panel ${className}`}><div className="panel-heading"><h2>{title}</h2>{detail}</div>{children}</section>
}

function Tone({ component }: { component: Component }) {
  const color = !component.accepted ? 'unknown' : component.action === 'Normal' ? 'normal' : component.action === 'High-priority inspection' ? 'critical' : 'watch'
  return <span className={`tone ${color}`}><i />{component.action}</span>
}

function Conditions({ components, focus, select }: { components: Component[]; focus?: Target; select?: (target: Target) => void }) {
  return <div className="conditions">{components.map(component => {
    const Icon = targetIcon[component.key]
    const contents = <>
      <div className="condition-head"><Icon size={18} /><span>{targetName[component.key]}</span></div>
      <strong>{component.condition}</strong>
      <Tone component={component} />
      <div className="confidence"><span>Confidence</span><span>{pct(component.confidence)}</span></div>
      <div className="meter"><i style={{ width: pct(component.confidence) }} /></div>
    </>
    return select
      ? <button key={component.key} className={`condition ${focus === component.key ? 'selected' : ''}`} onClick={() => select(component.key)} aria-pressed={focus === component.key}>{contents}</button>
      : <article key={component.key} className="condition">{contents}</article>
  })}</div>
}

function Schematic({ focus, select }: { focus: Target; select: (target: Target) => void }) {
  const device = (target: Target, channel: string, className: string) => {
    const Icon = targetIcon[target]
    return <button className={`device ${className} ${focus === target ? 'selected' : ''}`} onClick={() => select(target)} aria-pressed={focus === target}>
      <Icon size={23} /><span><strong>{targetName[target]}</strong><small>{channel}</small></span>
    </button>
  }
  return <div className="schematic" aria-label="Simplified hydraulic test-rig schematic">
    <div className="pipe working" /><div className="pipe cooling" /><div className="pipe feed" />
    <div className="pipe return" /><div className="pipe outlet" />
    <span className="circuit circuit-main">Working circuit</span><span className="circuit circuit-cool">Cooling circuit</span>
    {device('pump', 'EPS1 / FS1', 'device-pump')}
    {device('valve', 'PS2 / PS3', 'device-valve')}
    {device('accumulator', 'PS3 / PS4', 'device-accumulator')}
    {device('cooler', 'TS1–TS4', 'device-cooler')}
    <div className="reservoir"><Waves size={19} /> Oil reservoir</div>
  </div>
}

function Records({ rows, brief = false }: { rows: RecordRow[]; brief?: boolean }) {
  if (!rows.length) return <div className="empty"><ClipboardList size={19} /><div><strong>{api.replayMode ? 'Recorded-case replay' : 'No saved diagnostics'}</strong><p>{api.replayMode ? 'Session storage is available in the local application.' : 'Save a diagnosis from the workbench to see it here.'}</p></div></div>
  return <div className="scroll-table"><table><thead><tr><th>Cycle</th><th>Recorded</th>{!brief && <th>Model hash</th>}<th>Cost</th>{!brief && <th>Export</th>}</tr></thead>
    <tbody>{rows.slice(0, brief ? 4 : undefined).map(row => <tr key={row.id}><td>{labelCycle(row.cycle)}</td><td>{new Date(row.created_at).toLocaleString()}</td>{!brief && <td className="mono">{row.model.slice(0, 12)}</td>}<td>{row.cost} units</td>
      {!brief && <td><a className="quiet-button" href={api.report(row.id)}><Download size={15} /> JSON report</a></td>}</tr>)}</tbody></table></div>
}

function Overview({ selected, model, count, go, explore }: { selected: Case; model: string; count: number; go: (page: View) => void; explore: (channel: string) => void }) {
  const [focus, setFocus] = useState<Target>('pump')
  const response = useResource(useCallback(() => api.diagnosis({ ...defaultRequest(selected.cycle), initial: allGroups, adaptive: false }), [selected.cycle]))
  const history = useResource(api.history)
  return <>
    <div className="title-row"><div><h1>System Overview</h1><p>Component condition and sensor evidence for the selected load cycle.</p></div>
      <button className="primary" onClick={() => go('diagnostics')}><Play size={16} /> Open workbench <ChevronRight size={16} /></button></div>
    {response.value ? <Conditions components={response.value.diagnosis.components} focus={focus} select={setFocus} /> : <Pending error={response.error} text="Evaluating all four sensor groups…" />}
    <div className="overview-grid">
      <Panel title="Hydraulic system" detail={<span className="small-label"><Layers3 size={15} /> Test-rig schematic</span>}>
        <Schematic focus={focus} select={setFocus} />
        <div className="schematic-footer"><span><i /> Working circuit</span><span><i /> Cooling circuit</span><button className="text-button" onClick={() => explore(targetChannels[focus])}>Inspect {targetChannels[focus]} <ArrowRight size={15} /></button></div>
      </Panel>
      <Panel title="Case context" detail={<Radio size={17} aria-hidden="true" />}>
        <dl className="case-details">
          <div><dt>Dataset cycle</dt><dd>{labelCycle(selected.cycle)}</dd></div>
          <div><dt>Operating state</dt><dd>{selected.stable ? 'Stable' : 'Transition'}</dd></div>
          <div><dt>Cycle duration</dt><dd>60 seconds</dd></div>
          <div><dt>{api.replayMode ? 'Replay catalog' : 'Held-out partition'}</dt><dd>{count} cycles</dd></div>
          <div><dt>Model artifact</dt><dd className="mono">{model.slice(0, 12)}</dd></div>
        </dl>
        <div className="case-groups"><h3>Sensor availability</h3>{groups.map(group => <div key={group.key}><i /><span>{group.label}</span><small>{group.channels.length} {group.channels.length === 1 ? 'channel' : 'channels'}</small></div>)}</div>
      </Panel>
    </div>
    <Panel title="Recent diagnostic events" detail={<button className="text-button" onClick={() => go('history')}>View history <ArrowRight size={15} /></button>}>
      {history.value ? <Records rows={history.value} brief /> : <Pending error={history.error} />}
    </Panel>
  </>
}

function Workbench({ cycle }: { cycle: number }) {
  const [budget, setBudget] = useState(8)
  const [initial, setInitial] = useState<Group[]>([])
  const [unavailable, setUnavailable] = useState<Group[]>([])
  const [confidence, setConfidence] = useState(0.8)
  const [gain, setGain] = useState(0.02)
  const [missed, setMissed] = useState(12)
  const [inspection, setInspection] = useState(1)
  const [weight, setWeight] = useState(0.025)
  const [response, setResponse] = useState<Response>()
  const [step, setStep] = useState<number>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const [lastRequest, setLastRequest] = useState<Request>()
  const spent = groups.reduce((sum, group) => sum + (initial.includes(group.key) ? group.cost : 0), 0)
  async function run(adaptive: boolean, save = false) {
    const request = save ? lastRequest : {
      ...defaultRequest(cycle), budget, initial, unavailable, confidence, adaptive, min_gain: gain,
      costs: { missed_severe: missed, unnecessary_inspection: inspection, acquisition_weight: weight },
    }
    if (!request) return
    setBusy(true)
    setError(undefined)
    try {
      const next = await api.diagnosis({ ...request, save })
      setResponse(next)
      setLastRequest(request)
      setStep(undefined)
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  const result = response?.diagnosis
  const active = step === undefined ? result : result?.trace[step]
  function toggle(keys: Group[], key: Group) { return keys.includes(key) ? keys.filter(item => item !== key) : [...keys, key] }
  return <>
    <div className="title-row"><div><h1>Diagnostic Workbench</h1><p>Use recorded sensor evidence to evaluate four component conditions.</p></div></div>
    <div className="workbench-grid">
      <Panel title="Acquisition settings">
        <div className="panel-body">
          <label className="field">Sensor budget <output>{budget} units</output>
            <input aria-label="Sensor budget" type="range" min={0} max={8} value={budget} onChange={event => setBudget(Number(event.target.value))} />
          </label>
          <div className="sensor-config"><span>Sensor group</span><span>Initial</span><span>Offline</span>
            {groups.map(group => <div className="sensor-config-row" key={group.key}>
              <span>{group.label}<small>{group.cost} units</small></span>
              <input type="checkbox" aria-label={`Initially observe ${group.label}`} checked={initial.includes(group.key)} disabled={unavailable.includes(group.key)} onChange={() => setInitial(toggle(initial, group.key))} />
              <input type="checkbox" aria-label={`Mark ${group.label} offline`} checked={unavailable.includes(group.key)} onChange={() => { setUnavailable(toggle(unavailable, group.key)); setInitial(initial.filter(key => key !== group.key)) }} />
            </div>)}
          </div>
          {!api.replayMode && <details className="advanced"><summary>Decision settings</summary>
            <label className="field">Confidence threshold <output>{pct(confidence)}</output><input type="range" min={0.4} max={0.99} step={0.01} value={confidence} onChange={event => setConfidence(Number(event.target.value))} /></label>
            <label className="field">Minimum expected gain <input type="number" min={0} max={2} step={0.01} value={gain} onChange={event => setGain(Number(event.target.value))} /></label>
            <label className="field">Missed severe fault cost <input type="number" min={1} max={100} value={missed} onChange={event => setMissed(Number(event.target.value))} /></label>
            <label className="field">Unnecessary inspection cost <input type="number" min={0.01} max={20} step={0.1} value={inspection} onChange={event => setInspection(Number(event.target.value))} /></label>
            <label className="field">Acquisition cost weight <input type="number" min={0} max={1} step={0.005} value={weight} onChange={event => setWeight(Number(event.target.value))} /></label>
          </details>}
          {spent > budget && <p className="inline-error">Initial sensors exceed the budget.</p>}
          <div className="stack-actions">
            <button className="primary" disabled={busy || spent > budget} onClick={() => void run(true)}><Play size={16} /> Run adaptive diagnosis</button>
            <button className="secondary" disabled={busy || spent > budget} onClick={() => void run(false)}>Evaluate selected sensors</button>
          </div>
          {error && <Pending error={error} />}
        </div>
      </Panel>
      <div className="stack">
        <Panel title="Diagnosis" detail={active && <span className="small-label">{active.cost} / {result?.budget} units</span>}>
          {active ? <div className="diagnostic-body" aria-live="polite">
            <p className="result-evidence"><strong>{active.accepted ? 'Confidence threshold met' : 'Additional evidence required'}</strong><span>{active.observed.length ? active.observed.map(groupLabel).join(', ') : 'Training prior only'}</span></p>
            <div className="probability-grid">{active.components.map(component => <section key={component.key} className="probabilities"><h3>{targetName[component.key]}</h3><Tone component={component} />
              {component.classes.map(item => <div key={item.label} className="class-bar"><span>{item.condition}</span><div className="meter"><i style={{ width: pct(item.probability) }} /></div><span>{pct(item.probability)}</span></div>)}
              <small>Normalized entropy {component.entropy.toFixed(3)}</small><p>{component.rule}</p>
            </section>)}</div>
            {active.candidates.length > 0 && <details className="candidate-details"><summary>Candidate acquisition scores</summary>
              <div className="scroll-table"><table><thead><tr><th>Sensor</th><th>Gain</th><th>Cost-adjusted value</th><th>Within budget</th></tr></thead><tbody>
                {active.candidates.map(item => <tr key={item.group}><td>{groupLabel(item.group)}</td><td>{item.gain.toFixed(3)}</td><td>{item.utility.toFixed(3)}</td><td>{item.affordable ? 'Yes' : 'No'}</td></tr>)}
              </tbody></table></div></details>}
            {!api.replayMode && <button className="secondary" disabled={busy || !!response?.record_id} onClick={() => void run(lastRequest?.adaptive ?? true, true)}>{response?.record_id ? 'Diagnosis saved' : 'Save diagnosis'}</button>}
          </div> : <Pending text={busy ? 'Evaluating observed sensors…' : 'Run a diagnosis to inspect probabilities, uncertainty and rule decisions.'} />}
        </Panel>
        {result && <Panel title="Decision trace"><ol className="trace">{result.trace.map((item, index) => <li key={item.mask}><button className={step === index ? 'trace-selected' : ''} onClick={() => setStep(index)} aria-pressed={step === index}>
          <span className="trace-index">{index + 1}</span><span><strong>{item.acquire ? `Acquire ${groupLabel(item.acquire)}` : 'Stop acquisition'}</strong><small>{item.reason}</small></span><span>{item.cost} units</span>
        </button></li>)}</ol></Panel>}
      </div>
    </div>
  </>
}

function Sensors({ cycle, selected, setSelected }: { cycle: number; selected: string; setSelected: (value: string) => void }) {
  const [comparison, setComparison] = useState('')
  const signals = useResource(useCallback(async () => {
    const main = await api.telemetry(cycle, selected)
    const other = comparison ? await api.telemetry(cycle, comparison) : undefined
    return { main, other }
  }, [cycle, selected, comparison]))
  const main = signals.value?.main
  const choices = (signal: Signal) => Object.entries(signal.features).map(([name, value]) =>
    <div key={name}><dt>{name.split('.')[1].replaceAll('_', ' ')}</dt><dd>{Number(value.toPrecision(5)).toLocaleString()}</dd></div>)
  return <>
    <div className="title-row"><div><h1>Sensor Explorer</h1><p>Read recorded waveforms at their original sampling rates.</p></div></div>
    <Panel title="Recorded telemetry">
      <div className="toolbar">
        <label>Channel <select value={selected} onChange={event => { setSelected(event.target.value); setComparison('') }}>{channels.map(channel => <option key={channel}>{channel}</option>)}</select></label>
        <label>Compare <select value={comparison} onChange={event => setComparison(event.target.value)}><option value="">None</option>{channels.filter(channel => channel !== selected).map(channel => <option key={channel}>{channel}</option>)}</select></label>
        {main && <span className="small-label">{main.rate} Hz · {main.samples.toLocaleString()} samples · {main.points.length} plotted</span>}
      </div>
      {main && signals.value ? <div className="chart-body">
        <Chart series={[{ name: main.channel, points: main.points }]} x="Time (s)" y={main.unit} zoom />
        {signals.value.other && <Chart series={[{ name: signals.value.other.channel, points: signals.value.other.points }]} x="Time (s)" y={signals.value.other.unit} zoom />}
      </div> : <Pending error={signals.error} />}
    </Panel>
    {main && <Panel title={`${main.channel} feature summary`}><dl className="feature-list">{choices(main)}</dl></Panel>}
  </>
}

function Laboratory({ cycle }: { cycle: number }) {
  const [channel, setChannel] = useState('PS1')
  const [kind, setKind] = useState<Kind>('noise')
  const [intensity, setIntensity] = useState(1)
  const [seed, setSeed] = useState(447)
  const [offline, setOffline] = useState<Group[]>([])
  const [simulation, setSimulation] = useState<Simulation>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const reference = useResource(api.benchmarks)
  async function run() {
    setBusy(true)
    setError(undefined)
    try { setSimulation(await api.simulate({ ...defaultRequest(cycle), unavailable: offline, channel, kind, intensity, seed })) }
    catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  return <>
    <div className="title-row"><div><h1>Robustness Laboratory</h1><p>Apply controlled sensor faults to a copy of the recorded cycle.</p></div></div>
    <Panel title="Corruption settings" detail={api.replayMode && <span className="small-label">Recorded simulations · PS1 · intensity 1</span>}>
      <div className="toolbar">
        {!api.replayMode && <label>Channel <select value={channel} onChange={event => setChannel(event.target.value)}>{channels.map(item => <option key={item}>{item}</option>)}</select></label>}
        <label>Corruption <select value={kind} onChange={event => setKind(event.target.value as Kind)}>{kinds.map(item => <option key={item} value={item}>{kindLabel[item]}</option>)}</select></label>
        {!api.replayMode && <>
          <label>Intensity <input type="number" min={0} max={3} step={0.1} value={intensity} onChange={event => setIntensity(Number(event.target.value))} /></label>
          <label>Seed <input type="number" min={0} value={seed} onChange={event => setSeed(Number(event.target.value))} /></label>
        </>}
        <button className="primary" disabled={busy} onClick={() => void run()}><Beaker size={16} /> {busy ? 'Simulating…' : 'Run simulation'}</button>
      </div>
      {!api.replayMode && <fieldset className="inline-checks"><legend>Offline groups</legend>{groups.map(group => <label key={group.key}><input type="checkbox" checked={offline.includes(group.key)} onChange={() => setOffline(offline.includes(group.key) ? offline.filter(key => key !== group.key) : [...offline, group.key])} /> {group.label}</label>)}</fieldset>}
      {error && <Pending error={error} />}
    </Panel>
    {simulation && <>
      <Panel title={`${simulation.signal.channel} · ${kindLabel[simulation.signal.kind]}`} detail={<span className="small-label">Simulated corruption</span>}>
        <div className="chart-body"><Chart series={[{ name: 'Recorded', points: simulation.signal.points }, { name: 'Simulated', points: simulation.signal.simulated }]} x="Time (s)" y={simulation.signal.unit} zoom /></div>
      </Panel>
      <Panel title="Diagnosis comparison"><div className="scroll-table"><table>
        <thead><tr><th>Component</th><th>Recorded</th><th>Simulated</th><th>Confidence change</th></tr></thead>
        <tbody>{simulation.after.components.map((component, index) => <tr key={component.key}><td>{targetName[component.key]}</td>
          <td>{simulation.before.components[index].condition}</td><td>{component.condition} · {component.action}</td>
          <td>{((component.confidence - simulation.before.components[index].confidence) * 100).toFixed(1)} pp</td></tr>)}</tbody>
      </table></div><p className="panel-note">Acquisition cost {simulation.before.cost} to {simulation.after.cost} units.</p></Panel>
    </>}
    {reference.value && <Panel title="Held-out corruption benchmark" detail={<span className="small-label">PS1 · intensity 1</span>}>
      <div className="scroll-table"><table><thead><tr><th>Scenario</th><th>Macro F1</th><th>Severe recall</th><th>ECE</th><th>Abstention</th><th>Mean cost</th><th>p95 latency</th></tr></thead>
        <tbody>{Object.entries(reference.value.robustness).map(([name, row]) => <tr key={name}><td>{kindLabel[name as Kind] ?? name.replaceAll('_', ' ')}</td><td>{pct(row.macro_f1)}</td><td>{pct(row.severe_recall)}</td><td>{pct(row.ece)}</td><td>{pct(row.abstention)}</td><td>{row.mean_cost.toFixed(2)}</td><td>{row.diagnosis_latency.p95_ms.toFixed(1)} ms</td></tr>)}</tbody></table></div>
    </Panel>}
  </>
}

function BenchmarkView({ result }: { result: Benchmark }) {
  const [target, setTarget] = useState<Target>('cooler')
  const [mask, setMask] = useState('15')
  const selected = result.selected[target]
  const comparison = result.models[target]
  const metric = result.ablations[mask][target]
  const curve = comparison[selected].calibrated.reliability
  function evidenceLabel(value: number) {
    const observed = groups.filter(group => value & group.bit)
    if (observed.length === 4) return 'All sensor groups'
    if (observed.length === 3) return `Without ${groups.find(group => !(value & group.bit))!.label.toLowerCase()}`
    return observed.map(group => group.label).join(' + ')
  }
  return <>
    <div className="benchmark-summary"><div><strong>{result.split.partitions.test.length}</strong><span>Held-out cycles</span></div><div><strong>{result.split.block_size}</strong><span>Cycles per proxy block</span></div><div><strong>15</strong><span>Nonempty sensor masks</span></div></div>
    <Panel title="Full-sensor model comparison" detail={<label className="inline-field">Component <select value={target} onChange={event => setTarget(event.target.value as Target)}>{targets.map(key => <option key={key} value={key}>{targetName[key]}</option>)}</select></label>}>
      <div className="scroll-table"><table><thead><tr><th>Estimator</th><th>Macro F1</th><th>Log loss</th><th>Raw log loss</th><th>p95 latency</th><th>Fit time</th><th>Artifact</th></tr></thead>
        <tbody>{Object.entries(comparison).map(([family, data]) => <tr key={family} className={family === selected ? 'highlight' : ''}><td>{family}{family === selected && ' · selected'}</td><td>{pct(data.calibrated.macro_f1)}</td><td>{data.calibrated.log_loss.toFixed(3)}</td><td>{data.uncalibrated.log_loss.toFixed(3)}</td><td>{data.latency.p95_ms.toFixed(2)} ms</td><td>{data.training_and_calibration_seconds.toFixed(2)} s</td><td>{(data.artifact_bytes / 1024).toFixed(1)} KiB</td></tr>)}</tbody>
      </table></div>
    </Panel>
    <div className="analysis-grid">
      <Panel title="Confusion matrix" detail={<label className="inline-field">Evidence <select value={mask} onChange={event => setMask(event.target.value)}>{Object.keys(result.ablations).map(key => <option key={key} value={key}>{evidenceLabel(Number(key))}</option>)}</select></label>}>
        <p className="panel-note">Rows are recorded classes. Columns are predictions. Macro F1 {pct(metric.macro_f1)}.</p>
        <div className="scroll-table"><table className="confusion"><thead><tr><th scope="col">Class</th>{metric.classes.map(code => <th scope="col" key={code}>{code}</th>)}</tr></thead>
          <tbody>{metric.confusion.map((row, index) => <tr key={metric.classes[index]}><th scope="row">{metric.classes[index]}</th>{row.map((cell, col) => <td className={index === col ? 'diagonal' : ''} key={col}>{cell}</td>)}</tr>)}</tbody></table></div>
      </Panel>
      <Panel title="Probability calibration">
        <div className="chart-body"><Chart x="Mean confidence (%)" y="Accuracy (%)" series={[{ name: 'Calibrated', points: curve.map(bin => [bin.mean_confidence * 100, bin.accuracy * 100]) }, { name: 'Ideal', points: [[0, 0], [100, 100]] }]} /></div>
      </Panel>
      <Panel title="Accuracy vs. sensor cost"><div className="chart-body"><Chart x="Mean cost (units)" y="Accuracy (%)" series={Object.entries(result.policies.cost_curves).map(([name, rows]) => ({
        name, points: rows.map(row => [row.mean_cost, row.accuracy * 100]),
      }))} /></div></Panel>
      <Panel title="Selective risk vs. coverage"><div className="chart-body"><Chart x="Coverage (%)" y="Error among accepted (%)" series={Object.entries(result.policies.at_budget_8).slice(0, 4).map(([name, row]) => ({
        name, points: row.risk_coverage.flatMap(point => point.risk === null ? [] : [[point.coverage * 100, point.risk * 100] as [number, number]]),
      }))} /></div></Panel>
    </div>
    <Panel title="Acquisition policy comparison" detail={<span className="small-label">Budget 8 units</span>}>
      <div className="scroll-table"><table><thead><tr><th>Policy</th><th>Mean cost</th><th>Accuracy</th><th>Coverage</th><th>Selective risk</th></tr></thead>
        <tbody>{Object.entries(result.policies.at_budget_8).map(([name, row]) => <tr key={name} className={name === 'adaptive' ? 'highlight' : ''}>
          <td>{groupLabels[name] ?? name}</td><td>{row.mean_cost.toFixed(2)}</td><td>{pct(row.accuracy)}</td><td>{pct(row.coverage)}</td><td>{pct(row.selective_risk)}</td>
        </tr>)}</tbody></table></div>
    </Panel>
    <Panel title={`${targetName[target]} permutation importance`}>
      <p className="panel-note">Macro F1 change after shuffling a feature or group. Correlated signals can share predictive information.</p>
      <div className="scroll-table"><table><thead><tr><th>Input</th><th>Scope</th><th>Macro F1 drop</th></tr></thead><tbody>
        {[...result.importance[target].filter(item => item.kind === 'group'), ...result.importance[target].filter(item => item.kind === 'feature').slice(0, 7)].map(item => <tr key={item.name}><td className="mono">{item.name}</td><td>{item.kind}</td><td>{(100 * item.macro_f1_drop).toFixed(2)} pp</td></tr>)}
      </tbody></table></div>
    </Panel>
    <Panel title="Experimental methodology" detail={<span className="small-label mono">{result.model_sha256.slice(0, 12)}</span>}><p className="panel-note">Training, calibration, policy development and final test use disjoint contiguous-cycle proxy blocks. Mask ablations use physical channels only. Acquisition costs are relative simulation units.</p></Panel>
  </>
}

function Benchmarks() {
  const data = useResource(api.benchmarks)
  const [study, selectStudy] = useState(new URLSearchParams(window.location.search).get('study') === 'budget' ? 'budget' : 'v1')
  return <><div className="title-row"><div><h1>Benchmark Center</h1><p>Executed studies of fault diagnosis and sensor acquisition.</p></div></div>
    <div className="toolbar research-tabs" role="group" aria-label="Benchmark study">
      <button className={study==='v1' ? 'primary' : 'secondary'} aria-pressed={study==='v1'} onClick={() => selectStudy('v1')}>V1 benchmark</button>
      <button className={study==='v2' ? 'primary' : 'secondary'} aria-pressed={study==='v2'} onClick={() => selectStudy('v2')}>V2 policy study</button>
      <button className={study==='budget' ? 'primary' : 'secondary'} aria-pressed={study==='budget'} onClick={() => selectStudy('budget')}>Equal budget</button>
    </div>
    {study==='budget' ? <Budget /> : study==='v2' ? <ResearchBenchmarks staticReplay={api.replayMode} /> : data.value ? <BenchmarkView result={data.value} /> : <Pending error={data.error} />}</>
}

function History() {
  const data = useResource(api.history)
  return <><div className="title-row"><div><h1>History &amp; Reports</h1><p>Saved diagnostic sessions and machine-readable reports.</p></div></div>
    <Panel title="Diagnostic history">{data.value ? <Records rows={data.value} /> : <Pending error={data.error} />}</Panel></>
}

function currentView(): View {
  const id = window.location.hash.slice(1)
  return views.find(view => view.id === id)?.id ?? 'overview'
}

export function App() {
  const [view, setView] = useState<View>(currentView)
  const [cycle, setCycle] = useState<number>()
  const [channel, setChannel] = useState('PS1')
  const [reload, setReload] = useState(0)
  const session = useResource(useCallback(() => { void reload; return api.session() }, [reload]))
  const selected = session.value?.cases.find(item => item.cycle === cycle) ?? session.value?.cases[0]
  const go = (page: View) => { window.location.hash = page }
  useEffect(() => {
    function onHash() { setView(currentView()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  const active = views.find(item => item.id === view)!
  return <div className="shell">
    <a href="#main" className="skip" onClick={event => { event.preventDefault(); document.getElementById('main')?.focus() }}>Skip to main content</a>
    <aside className="rail">
      <a href="#overview" className="brand" aria-label="HydroScope overview"><span className="brand-icon"><Activity size={24} /></span><span><strong>HydroScope</strong><small>Hydraulic diagnostics</small></span></a>
      <nav aria-label="Workstation views">{views.map(item => <a key={item.id} href={`#${item.id}`} aria-current={view === item.id ? 'page' : undefined}><item.icon size={18} /><span>{item.label}</span></a>)}</nav>
      <div className="rail-footer"><span><i />{api.replayMode ? 'Recorded-case replay' : 'Local inference'}</span><small>{view === 'replay' ? 'Experimental recordings' : 'UCI hydraulic test rig'}</small></div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div><PanelTop size={17} /><span>Workstation</span><ChevronRight size={14} /><strong>{active.label}</strong></div>
        {selected && view !== 'replay' && <label className="cycle-select">Recorded cycle <select value={selected.cycle} onChange={event => setCycle(Number(event.target.value))}>{session.value?.cases.map(item => <option key={item.cycle} value={item.cycle}>{labelCycle(item.cycle)}</option>)}</select></label>}
      </header>
      <main id="main" tabIndex={-1} className="workspace-content">
        {session.error && <div className="notice error" role="alert">{session.error} <button className="secondary" onClick={() => setReload(reload + 1)}>Retry connection</button></div>}
        <Suspense fallback={<Pending text="Loading charts…" />}>
        {selected && session.value ? <>
          {view === 'overview' && <Overview selected={selected} model={session.value.model} count={session.value.count} go={go} explore={value => { setChannel(value); go('sensors') }} />}
          {view === 'diagnostics' && <Workbench key={selected.cycle} cycle={selected.cycle} />}
          {view === 'sensors' && <Sensors cycle={selected.cycle} selected={channel} setSelected={setChannel} />}
          {view === 'robustness' && <Laboratory key={selected.cycle} cycle={selected.cycle} />}
        </> : !session.error && view !== 'benchmarks' && view !== 'history' && view !== 'replay' && <Pending text={session.value ? 'No recorded cycles are available.' : 'Connecting to HydroScope…'} />}
        {view === 'benchmarks' && <Benchmarks />}
        {view === 'history' && <History />}
        {view === 'replay' && <ResearchReplay staticReplay={api.replayMode} />}
        </Suspense>
        <footer className="footer"><span>{api.replayMode ? 'Recorded-case replay' : 'Local diagnostic workstation'}</span><span>Research decision support</span></footer>
      </main>
    </div>
  </div>
}
