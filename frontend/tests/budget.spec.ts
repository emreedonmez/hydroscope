import { expect, test } from '@playwright/test'
import result from '../../benchmarks/equal_budget.json' with { type: 'json' }

test('shared quota, matching evidence downloads and component losses', async ({ page }) => {
  const faults: string[] = []
  page.on('pageerror', e => faults.push(e.message))
  page.on('response', r => { if (r.status() >= 400) faults.push(r.url()) })
  await page.goto('./?study=budget#benchmarks')
  const panel = page.getByRole('region', { name: 'Equal-budget comparison' })
  await expect(panel).toBeVisible()
  await expect(panel).toContainText('+1.14 pp')
  await expect(panel).toContainText('16 better · 6 worse')
  for (const r of result.rows) {
    const button = panel.getByRole('button', { name: r.percent + '%', exact: true })
    await button.click()
    await expect(button).toHaveAttribute('aria-pressed', 'true')
    await expect(panel).toContainText(r.upgrades + ' extra readings')
    await expect(panel).toContainText(r.delta_pp.toFixed(2) + ' pp')
  }
  for (const label of ['Paired cycles CSV', 'Scores JSON']) {
    const link = panel.getByRole('link', { name: new RegExp(label) })
    const href = await link.evaluate((el: HTMLAnchorElement) => el.href)
    const res = await page.request.get(href)
    expect(res.ok()).toBeTruthy()
    if (label.includes('CSV')) expect((await res.text()).trim().split('\n')).toHaveLength(1421)
    else expect(await res.json()).toEqual(result)
  }
  await panel.locator('summary').click()
  for (const width of [360, 390, 820, 1240]) {
    await page.setViewportSize({width, height: 880})
    expect(await panel.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBeTruthy()
  }
  await page.getByRole('button', { name: 'V1 benchmark' }).click()
  await expect(panel).toHaveCount(0)
  expect(faults).toEqual([])
})
