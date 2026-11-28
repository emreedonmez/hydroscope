import { useEffect, useRef, useState } from 'react'
import { Chart } from './Chart'
import { decisionTrace, getStudy, groupName, replayFrames } from './research'
import type { DatasetKey, Point, ReplayCatalog, SystemReplay } from './research'

type Message =
  | { kind: 'metadata'; frames: number }
  | { kind: 'frame'; index: number; points: Point[] }
  | { kind: 'complete' }

function saveReport(value: object, filename: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Player({ source, system, staticReplay, model }: { source: DatasetKey; system: SystemReplay; staticReplay: boolean; model: string }) {
  const [caseId, setCaseId] = useState(system.cases[0].id)
  const sample = system.cases.find(item => item.id === caseId)!
  const [channel, setChannel] = useState(Object.keys(sample.signals)[0])
  const signal = sample.signals[channel]
  const maximum = system.groups.reduce((sum, group) => sum + group.cost, 0)
  const [budget, setBudget] = useState(maximum)
  const [offline, setOffline] = useState(0)
  const [costs, setCosts] = useState('balanced')
  const [speed, setSpeed] = useState(16)
  const [corrupt, setCorrupt] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [complete, setComplete] = useState(false)
  const [points, setPoints] = useState<Point[]>([])
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const offset = useRef(0)
  const total = useRef(0)
  const cancel = useRef<(() => void) | null>(null)
  useEffect(() => () => cancel.current?.(), [])
  const trace = complete ? decisionTrace(sample.forecasts[costs], budget, offline) : []
  const last = trace.at(-1)
  const alerts = last?.components.filter(component => component.action !== 'Normal') ?? []
  const selectedGroup = system.groups.find(group => group.key === signal.group)
  const signalExcluded = !!(offline & (selectedGroup?.bit ?? 0))
  const values = signal.points.map(point => point[1])
  const driftAmplitude = (Math.max(...values) - Math.min(...values)) * 0.15
  const preview = points.map(([time, value]): Point => [time, value + driftAmplitude * time / sample.duration])

  function stop() {
    cancel.current?.()
    cancel.current = null
    setPlaying(false)
  }
  function reset() {
    stop()
    setComplete(false)
    setPoints([])
    setProgress(0)
    setError('')
    offset.current = 0
  }
  function play() {
    if (complete) reset()
    setError('')
    setPlaying(true)
    let active = true
    let timer = 0
    let socket: WebSocket | undefined
    cancel.current = () => {
      active = false
      window.clearTimeout(timer)
      socket?.close()
    }
    function consume(message: Message) {
      if (!active) return
      if (message.kind === 'metadata') total.current = message.frames
      else if (message.kind === 'frame') {
        offset.current = message.index + 1
        setProgress(offset.current / total.current)
        setPoints(previous => previous.concat(message.points))
      } else {
        setPlaying(false)
        setComplete(true)
      }
    }
    if (staticReplay) {
      const batches = replayFrames(signal.points)
      consume({ kind: 'metadata', frames: batches.length })
      const advance = () => {
        if (!active) return
        const index = offset.current
        if (index === batches.length) {
          consume({ kind: 'complete' })
          return
        }
        consume({ kind: 'frame', index, points: batches[index] })
        timer = window.setTimeout(advance, sample.duration * 1000 / (speed * batches.length))
      }
      timer = window.setTimeout(advance, sample.duration * 1000 / (speed * batches.length))
    } else {
      const url = new URL('/api/v2/replay/stream', window.location.origin)
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      url.search = new URLSearchParams({ dataset: source, case: String(caseId), channel, speed: String(speed), offset: String(offset.current) }).toString()
      socket = new WebSocket(url)
      socket.onmessage = event => consume(JSON.parse(event.data) as Message)
      socket.onclose = () => { if (active) setPlaying(false) }
      socket.onerror = () => { if (active) { setError('The local replay stream could not connect.'); setPlaying(false) } }
    }
  }
  return <>
    <section className="panel">
      <div className="panel-heading"><h2>Recorded signal playback</h2><span className="small-label">{staticReplay ? 'Browser replay' : 'Local WebSocket replay'}</span></div>
      <div className="toolbar research-controls">
        <label>Recorded case <select value={caseId} disabled={playing} onChange={event => { reset(); setCaseId(Number(event.target.value)) }}>
          {system.cases.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
        </select></label>
        <label>Signal <select value={channel} disabled={playing} onChange={event => { reset(); setChannel(event.target.value) }}>
          {Object.keys(sample.signals).map(name => <option key={name}>{name}</option>)}
        </select></label>
        <label>Playback speed <select value={speed} onChange={event => setSpeed(Number(event.target.value))} disabled={playing}>
          {[1, 2, 4, 8, 16].map(value => <option key={value} value={value}>{value}×</option>)}
        </select></label>
        <label className="research-check"><input type="checkbox" checked={corrupt} onChange={event => setCorrupt(event.target.checked)} />Show simulated drift</label>
        <button className="primary" onClick={playing ? stop : play}>{playing ? 'Pause replay' : complete ? 'Replay again' : 'Play recording'}</button>
        <button className="quiet-button" onClick={reset}>Reset</button>
      </div>
      <div className="research-progress"><progress aria-label="Recording progress" max={1} value={progress} /><span>{signal.rate} Hz source · {signal.points.length} preview points · {sample.duration} s</span></div>
      {error && <p className="notice error" role="alert">{error}</p>}
      <p className="panel-note">{signalExcluded ? 'This group is excluded from the diagnosis. ' : ''}{corrupt ? 'Drift is a simulated preview overlay. The diagnosis uses recorded evidence. ' : ''}The decision trace appears after playback completes.</p>
      <div className="chart-body"><Chart x="Recorded time (s)" y={signal.unit} series={[
        { name: 'Recorded', points }, ...(corrupt ? [{ name: 'Simulated drift', points: preview }] : []),
      ]} /></div>
    </section>
    <section className="panel">
      <div className="panel-heading"><h2>Acquisition settings</h2><span className="small-label">{system.calibrated ? 'Calibrated forecasts' : 'Uncalibrated forecasts'}</span></div>
      <div className="toolbar research-controls">
        <label>Hard budget <input aria-label="Research hard budget" type="range" min={0} max={maximum} value={budget} onChange={event => setBudget(Number(event.target.value))} /><output>{budget} units</output></label>
        <label>Diagnostic costs <select value={costs} onChange={event => setCosts(event.target.value)}>
          {Object.keys(sample.forecasts).map(key => <option key={key} value={key}>{key.replaceAll('_', ' ')}</option>)}
        </select></label>
        {system.groups.map(group => <label key={group.bit} className="research-check">
          <input type="checkbox" checked={!!(offline & group.bit)} onChange={() => setOffline(offline ^ group.bit)} />{groupName(group.key)} offline
        </label>)}
      </div>
    </section>
    {last && <>
      <section className="panel">
        <div className="panel-heading"><h2>Risk-aware decision trace</h2><span className="small-label">{last.cost} / {budget} units</span></div>
        <ol className="research-steps">{trace.map(step => <li key={step.mask}>
          <strong>{step.next ? `Acquire ${groupName(step.next.group)}` : 'Stop acquisition'}</strong>
          <span>{step.next ? `Estimated loss reduction ${step.next.gain.toFixed(3)} at ${step.next.cost} units` : 'No feasible group meets the expected-loss threshold.'}</span>
        </li>)}</ol>
        {trace.length > 1 ? <div className="chart-body"><Chart x="Acquisition step" y="Top probability (%)" series={last.components.map((component, j) => ({
          name: component.key.replaceAll('_', ' '), points: trace.map((step, i) => [i, 100 * step.components[j].confidence]),
        }))} /></div> : <p className="panel-note">The report uses prior probabilities because no measurements were acquired.</p>}
      </section>
      <section className="panel">
        <div className="panel-heading"><h2>Diagnostic report</h2><button className="quiet-button" onClick={() => saveReport({
          system: source, case: caseId, recording: sample.recording, uci_model: source === 'uci' ? model : undefined,
          calibrated: system.calibrated, budget, offline, diagnostic_costs: costs, trace,
        }, `hydroscope-${source}-${caseId}.json`)}>Download JSON report</button></div>
        {alerts.length > 0 && <p className="panel-note" role="status">{alerts.map(item => `${item.key.replaceAll('_', ' ')} / ${item.action}`).join(' · ')}</p>}
        <div className="scroll-table"><table><thead><tr><th>Component</th><th>Condition</th><th>Top probability</th><th>Action</th><th>Expected loss</th></tr></thead>
          <tbody>{last.components.map(row => <tr key={row.key}>
            <td>{row.key.replaceAll('_', ' ')}</td><td>{row.condition}</td><td>{(row.confidence * 100).toFixed(1)}%</td><td>{row.action}</td><td>{row.risk.toFixed(3)}</td>
          </tr>)}</tbody>
        </table></div>
      </section>
    </>}
  </>
}

export default function ResearchReplay({ staticReplay }: { staticReplay: boolean }) {
  const [catalog, setCatalog] = useState<ReplayCatalog>()
  const [problem, setProblem] = useState('')
  const [source, setSource] = useState<DatasetKey>('uci')
  useEffect(() => {
    let cancelled = false
    const url = staticReplay ? new URL('research-replay.json', document.baseURI).href : '/api/v2/replay'
    getStudy<ReplayCatalog>(url).then(value => {
      if (!cancelled) setCatalog(value)
    }).catch(error => {
      if (!cancelled) setProblem(error.message)
    })
    return () => { cancelled = true }
  }, [staticReplay])
  return <>
    <div className="title-row"><div><h1>Recorded Replay</h1><p>Explore recorded experimental signals and acquisition decisions.</p></div></div>
    {problem ? <div className="notice error" role="alert">{problem}</div> : catalog ? <>
      <div className="toolbar panel research-controls">
        <label>Replay system <select value={source} onChange={event => setSource(event.target.value as DatasetKey)}>
          {Object.entries(catalog.systems).map(([key, system]) => <option key={key} value={key}>{system.title}</option>)}
        </select></label>
      </div>
      <Player key={source} source={source} system={catalog.systems[source]} staticReplay={staticReplay} model={catalog.model_sha256} />
    </> : <div className="notice" role="status">Loading recorded replay catalog…</div>}
  </>
}
