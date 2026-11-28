import { describe, expect, it } from 'vitest'
import replay from '../public/research-replay.json'
import results from '../../benchmarks/v2_results.json'
import { decisionTrace, replayFrames } from './research'
import type { ReplayCatalog } from './research'

const catalog = replay as unknown as ReplayCatalog

describe('V2 exported evidence', () => {
  it('matches provenance and retains V1 and aviation research outputs', () => {
    expect(catalog.model_sha256).toBe(results.uci.model_sha256)
    expect(replay.fingerprints.aviation).toBe(results.aviation.sha256)
    expect(catalog.systems.uci.cases).toHaveLength(5)
    expect(catalog.systems.aviation.cases).toHaveLength(8)
    for (const system of Object.values(catalog.systems)) {
      for (const sample of system.cases) {
        for (const forecast of Object.values(sample.forecasts)) {
          expect(Object.keys(forecast.states)).toHaveLength(2 ** system.groups.length)
          const budget = system.groups.reduce((total, group) => total + group.cost, 0)
          expect(decisionTrace(forecast, budget, 0).map(step => step.mask)).toEqual(forecast.default_path)
          for (const state of Object.values(forecast.states)) {
            for (const component of state.components) expect(
              Object.values(component.probabilities).reduce((sum, probability) => sum + probability, 0)
            ).toBeCloseTo(1)
          }
        }
      }
    }
  })

  it('excludes offline evidence under every budget', () => {
    for (const system of Object.values(catalog.systems)) {
      const forecast = system.cases[0].forecasts.balanced
      for (let budget = 0; budget <= 8; budget++) {
        const trace = decisionTrace(forecast, budget, 1)
        expect(trace.every(step => step.cost <= budget && !(step.mask & 1))).toBe(true)
        expect(trace.at(-1)?.next).toBeNull()
      }
    }
  })

  it('reassembles all recorded samples in at most 20 frames', () => {
    const signal = Object.values(catalog.systems.aviation.cases[0].signals)[0]
    const chunks = replayFrames(signal.points)
    expect(chunks.length).toBeLessThanOrEqual(20)
    expect(chunks.flat()).toEqual(signal.points)
  })
})
