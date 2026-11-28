export type DatasetKey = 'uci' | 'aviation'
export type Point = [number, number]

type Component = { key: string; condition: string; confidence: number; action: string; risk: number; probabilities: Record<string, number> }
type Candidate = { bit: number; cost: number; gain: number; score: number; group: string }
type State = { mask: number; cost: number; components: Component[]; candidates: Candidate[] }
export type Forecast = { states: Record<string, State>; min_gain: number; default_path: number[] }
export type ReplaySignal = { channel: string; group: string; rate: number; samples: number; unit: string; points: Point[] }
export type ReplayCase = { id: number; label: string; duration: number; recording: string; signals: Record<string, ReplaySignal>; forecasts: Record<string, Forecast> }
export type SystemReplay = { title: string; calibrated: boolean; groups: { key: string; bit: number; cost: number }[]; cases: ReplayCase[] }
export type ReplayCatalog = { format: number; systems: Record<DatasetKey, SystemReplay>; model_sha256: string }
export type TraceStep = State & { next: Candidate | null }

export function decisionTrace(forecast: Forecast, budget: number, offline: number): TraceStep[] {
  const path: TraceStep[] = []
  for (let mask = 0; ; ) {
    const state = forecast.states[mask]
    if (!state) throw new Error('Recorded evidence is incomplete for this sensor mask.')
    const candidate = state.candidates.filter(item =>
      !(item.bit & offline) && state.cost + item.cost <= budget && item.gain >= forecast.min_gain && item.score > 0
    ).sort((a, b) => b.score - a.score || a.bit - b.bit)[0]
    path.push({ ...state, next: candidate ?? null })
    if (!candidate) return path
    if (candidate.bit & mask) throw new Error('Recorded policy attempted to reacquire evidence.')
    mask |= candidate.bit
  }
}

export function replayFrames(points: Point[]): Point[][] {
  const width = Math.max(1, Math.ceil(points.length / 20))
  return Array.from({ length: Math.ceil(points.length / width) }, (_, i) => points.slice(i * width, (i + 1) * width))
}

export const groupName = (key: string) => (({ flow_power: 'Flow and power', pressure: 'Pressure', flow: 'Flow', temperature: 'Temperature', vibration: 'Vibration' }) as Record<string, string>)[key] ?? key
export const policyName = (name: string) => (({
  pressure: 'Pressure only', all: 'All sensors', random: 'Seeded random', cheapest: 'Cheapest first',
  fixed_order: 'Fixed order', pressure_first: 'Pressure-first cascade', adaptive_v1: 'V1 adaptive',
  risk_aware: 'Risk-aware', fitted_q: 'Fitted Q', pressure_all_mix: 'Pressure + full mix',
  adaptive_v1_with_full: 'V1 adaptive + full mix', risk_aware_with_full: 'Risk-aware + full mix',
  fitted_q_with_full: 'Fitted Q + full mix',
}) as Record<string, string>)[name] ?? name

export type Score = {
  policy: string; budget: number; cost: number; accuracy: number; macro_f1: number; severe_recall: number | null
  severe_intervention_recall: number | null; expected_loss: number; realized_loss: number; total_loss: number
  coverage: number; abstention: number; mean_recording_accuracy?: number
}
export type Matched = { status: 'evaluated'; cost_deviation: number; expected_test_cost: number; expected_test_accuracy: number; selective: { threshold: number; coverage: number; error: number | null }[]; frequency: Record<string, number>; components: Record<string, { accuracy: number; severe_recall: number | null }> } & Score
export type Pair = { difference: Record<string, number | null>; interval_95: Record<string, [number, number] | null>; improved_cases: number; worsened_cases: number; extra_cost_no_measured_improvement: number }
type Conformal = { nominal_coverage: number; coverage: number; mean_set_size: number; singleton_coverage: number }
export type StudyResults = {
  format: number
  uci: {
    test_count: number; target_mean_cost: number
    policy_studies: Record<string, {
      curves: Score[]; matched: Record<string, Matched | { status: 'infeasible'; reason: string }>
      paired: Record<string, Pair>; frontiers: Record<string, Score[]>
    }>
    conformal: { policies: Record<string, Record<string, Conformal[]>> }
    novelty: { auroc: number; average_precision: number; known_false_alarm: number; unknown_recall: number; known_selective_error: number | null }
  }
  aviation: {
    files: number; unique_windows: number; policy_curves: Score[]
    models: Record<string, { accuracy: number; macro_f1: number }>
    calibration: string; zero_shot: { reason: string }; few_shot: { reason: string }
  }
}

export async function researchFiles(staticReplay: boolean) {
  if (!staticReplay) return { results: '/api/v2/benchmarks', metrics: '/api/v2/benchmarks/metrics', cases: '/api/v2/benchmarks/cases', config: '/api/v2/benchmarks/configuration' }
  const [results, cases, config, metrics] = await Promise.all([
    import('../../benchmarks/v2_results.json?url'),
    import('../../benchmarks/v2_paired_cases.csv?url'),
    import('../../benchmarks/v2_selection.json?url'),
    import('../../benchmarks/v2_metrics.csv?url'),
  ])
  return { results: results.default, cases: cases.default, config: config.default, metrics: metrics.default }
}

export async function getStudy<T>(url: string): Promise<T> {
  const response = await fetch(url)
  if (!response.ok) throw new Error('Research export unavailable.')
  return await response.json() as T
}
