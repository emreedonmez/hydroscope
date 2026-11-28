export const groups = [
  { key: 'pressure', label: 'Pressure', bit: 1, cost: 3, channels: ['PS1', 'PS2', 'PS3', 'PS4', 'PS5', 'PS6'] },
  { key: 'flow_power', label: 'Flow & power', bit: 2, cost: 2, channels: ['FS1', 'FS2', 'EPS1'] },
  { key: 'temperature', label: 'Temperature', bit: 4, cost: 2, channels: ['TS1', 'TS2', 'TS3', 'TS4'] },
  { key: 'vibration', label: 'Vibration', bit: 8, cost: 1, channels: ['VS1'] },
] as const

export type Group = typeof groups[number]['key']
export const groupLabel = (key: Group) => groups.find(group => group.key === key)!.label
export const channels = groups.flatMap<string>(group => [...group.channels])
export const targets = ['cooler', 'valve', 'pump', 'accumulator'] as const
export type Target = typeof targets[number]
export const kinds = ['noise', 'bias', 'drift', 'stuck', 'clip', 'missing'] as const
export type Kind = typeof kinds[number]
export const kindLabel: Record<Kind, string> = {
  noise: 'Gaussian noise', bias: 'Constant bias', drift: 'Linear drift',
  stuck: 'Stuck reading', clip: 'Signal clipping', missing: 'Missing channel',
}

export interface Case { cycle: number; stable: boolean; partition: string }
export interface Component {
  key: Target
  predicted: number
  condition: string
  confidence: number
  entropy: number
  risk: number
  action: string
  accepted: boolean
  rule: string
  classes: { label: number; condition: string; probability: number }[]
  expected_losses: Record<string, number>
}
export interface Candidate { group: Group; bit: number; cost: number; gain: number; utility: number; post_risk: number; affordable: boolean }
export interface State {
  mask: number; cost: number; risk: number; accepted: boolean; components: Component[]
  observed: Group[]; missing: Group[]; unavailable: Group[]; candidates: Candidate[]
}
export interface Step extends State { acquire: Group | null; reason: string }
export interface Diagnosis extends State { budget: number; trace: Step[]; stop_reason: string }
export interface Response { cycle: number; model: string; diagnosis: Diagnosis; record_id: string | null }
export interface Request {
  cycle: number; initial: Group[]; unavailable: Group[]; budget: number
  adaptive: boolean; save?: boolean; confidence?: number; min_gain?: number
  costs?: { missed_severe: number; unnecessary_inspection: number; acquisition_weight: number }
}
export interface Signal {
  channel: string; rate: number; unit: string; samples: number
  points: [number, number][]; features: Record<string, number>
}
export interface Simulation {
  before: Diagnosis; after: Diagnosis
  signal: Signal & { simulated: [number, number][]; kind: Kind; intensity: number; seed: number }
}
export interface SimulationRequest extends Request { channel: string; kind: Kind; intensity: number; seed: number }
export interface RecordRow { id: string; cycle: number; model: string; cost: number; created_at: string }
export interface LaboratoryMetrics {
  macro_f1: number; severe_recall: number | null; log_loss: number; ece: number; brier: number
}
export interface Metric extends LaboratoryMetrics {
  classes: number[]; confusion: number[][]
  reliability: { count: number; mean_confidence: number; accuracy: number }[]
}
export interface Comparison {
  calibrated: Metric; uncalibrated: Metric; validation_macro_f1: number
  latency: { median_ms: number; p95_ms: number }; training_and_calibration_seconds: number; artifact_bytes: number
}
export interface PolicyScore {
  mean_cost: number; accuracy: number; coverage: number; selective_risk: number | null
  risk_coverage: { coverage: number; risk: number | null; threshold: number }[]
}
export interface Benchmark {
  model_sha256: string
  selected: Record<Target, string>
  split: { partitions: { test: number[] }; block_size: number }
  models: Record<Target, Record<string, Comparison>>
  policies: { cost_curves: Record<string, PolicyScore[]>; at_budget_8: Record<string, PolicyScore> }
  ablations: Record<string, Record<Target, Metric>>
  robustness: Record<string, LaboratoryMetrics & PolicyScore & { abstention: number; diagnosis_latency: { median_ms: number; p95_ms: number } }>
  importance: Record<Target, { name: string; kind: string; macro_f1_drop: number }[]>
}
export interface ReplayCase extends Case { telemetry: Record<string, Signal>; states: Record<number, State>; robustness: Record<Kind, Simulation> }
export interface Replay { format: number; cases: ReplayCase[]; model: string; source: string; policy: { min_gain: number } }
export const pct = (value: number | null) => value === null ? '—' : `${(100 * value).toFixed(1)}%`
export const labelCycle = (cycle: number) => `Cycle ${String(cycle + 1).padStart(4, '0')}`

export function replayDiagnostic(states: Record<number, State>, request: Request, minGain: number): Diagnosis {
  const maskOf = (keys: Group[]) => groups.reduce((mask, group) => keys.includes(group.key) ? mask | group.bit : mask, 0)
  let mask = maskOf(request.initial)
  if ((mask & maskOf(request.unavailable)) || states[mask].cost > request.budget) {
    throw new Error('The initial sensor set must be available and within budget.')
  }
  const trace: Step[] = []
  for (;;) {
    const snapshot = states[mask]
    const candidates = snapshot.candidates
      .filter(candidate => !request.unavailable.includes(candidate.group))
      .map(candidate => ({ ...candidate, affordable: snapshot.cost + candidate.cost <= request.budget }))
    const state = { ...snapshot, candidates, unavailable: request.unavailable }
    const best = candidates.find(candidate => candidate.affordable)
    let acquire: Group | null = null
    let reason: string
    if (!request.adaptive) reason = 'Requested evidence evaluated.'
    else if (state.accepted) reason = 'All components meet the confidence threshold.'
    else if (!best) reason = 'No affordable available sensor group remains.'
    else if (best.utility <= 0 || best.gain < minGain) reason = 'No affordable group has sufficient estimated improvement.'
    else {
      acquire = best.group
      reason = `Estimated loss reduction ${best.gain.toFixed(3)}, cost-adjusted value ${best.utility.toFixed(3)}.`
    }
    trace.push({ ...state, acquire, reason })
    if (!acquire) return { ...state, trace, stop_reason: reason, budget: request.budget }
    mask |= best!.bit
  }
}
