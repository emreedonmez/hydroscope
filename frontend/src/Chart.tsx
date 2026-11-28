import { useEffect, useRef } from 'react'
import { LineChart } from 'echarts/charts'
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { init, use } from 'echarts/core'
import type { EChartsType } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'

use([LineChart, GridComponent, TooltipComponent, DataZoomComponent, LegendComponent, CanvasRenderer])

type Series = { name: string; points: [number, number][] }
const colors = ['#0a7e75', '#bf6337', '#4d659f', '#8566a1', '#987025', '#527743', '#9a4b67', '#1f6c91', '#7a5532', '#213b46']

export function Chart({ series, x, y, zoom = false }: { series: Series[]; x: string; y: string; zoom?: boolean }) {
  const root = useRef<HTMLDivElement>(null)
  const instance = useRef<EChartsType>(null)
  const zoomRange = useRef<[number, number]>([0, 100])
  useEffect(() => {
    if (!root.current) return
    const container = root.current
    const chart = init(container)
    instance.current = chart
    zoomRange.current = [0, 100]
    const detail = series.length > 1
    chart.setOption({
      animation: false,
      color: colors,
      textStyle: { fontFamily: 'Barlow, sans-serif', color: '#425663' },
      legend: detail ? { top: 2, type: series.length > 5 ? 'scroll' : 'plain' } : undefined,
      grid: { left: 59, right: 24, top: detail ? 46 : 18, bottom: zoom ? 70 : 45 },
      tooltip: { trigger: 'axis', confine: true, valueFormatter: (value: unknown) => Number(value).toFixed(3) },
      xAxis: { type: 'value', name: x, nameLocation: 'center', nameGap: 26, axisLabel: { color: '#51636d' } },
      yAxis: {
        type: 'value', name: y, nameLocation: 'center', nameGap: 42, scale: true,
        axisLabel: { color: '#51636d' }, splitLine: { lineStyle: { color: '#dbe3e6' } },
      },
      dataZoom: zoom ? [{ type: 'inside' }, { type: 'slider', bottom: 6, height: 15, showDetail: false }] : undefined,
      series: series.map(item => ({
        name: item.name, type: 'line', data: item.points, showSymbol: item.points.length < 30,
        symbolSize: 5, lineStyle: { width: 2 },
      })),
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(container)
    chart.on('datazoom', (event: unknown) => {
      const update = event as { start?: number; end?: number; batch?: { start: number; end: number }[] }
      const range = update.batch?.[0] ?? update
      if (range.start !== undefined && range.end !== undefined) zoomRange.current = [range.start, range.end]
    })
    return () => { observer.disconnect(); chart.dispose(); instance.current = null }
  }, [series, x, y, zoom])
  function adjustZoom(factor: number) {
    const [start, end] = zoomRange.current
    const width = Math.max(3, Math.min(100, (end - start) * factor))
    const low = Math.max(0, Math.min(100 - width, (start + end - width) / 2))
    instance.current?.dispatchAction({ type: 'dataZoom', start: low, end: low + width })
  }
  const names = series.map(item => item.name).join(', ')
  return <div>
    <div ref={root} className="chart" role="img" aria-label={`${names} by ${x} and ${y}`} />
    {zoom && <div className="chart-controls" role="group" aria-label={`Zoom ${names}`}>
      <button className="quiet-button" onClick={() => adjustZoom(0.5)}>Zoom in</button>
      <button className="quiet-button" onClick={() => adjustZoom(2)}>Zoom out</button>
      <button className="quiet-button" onClick={() => instance.current?.dispatchAction({ type: 'dataZoom', start: 0, end: 100 })}>Reset zoom</button>
    </div>}
  </div>
}
