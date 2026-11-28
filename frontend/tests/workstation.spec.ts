import { expect, test } from '@playwright/test'

test('repository-relative replay navigates the six views', async ({ page }) => {
  const failing: string[] = []
  page.on('pageerror', error => failing.push(error.message))
  page.on('response', response => { if (!response.ok()) failing.push(response.url()) })
  await page.goto('./')
  await expect(page.getByRole('heading', { name: 'System Overview' })).toBeVisible()
  await expect(page.getByText('Recorded-case replay').first()).toBeVisible()
  await expect(page.getByRole('button', { name: /Inspect EPS1/ })).toBeVisible()
  if (process.env.HYDROSCOPE_SCREENSHOTS) {
    await page.getByRole('button', { name: /Cooler TS1/ }).waitFor()
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: '../docs/images/overview.png', fullPage: true })
  }

  await page.getByRole('button', { name: /Open workbench/ }).click()
  await page.getByRole('checkbox', { name: 'Mark Pressure offline' }).check()
  await page.getByRole('button', { name: 'Run adaptive diagnosis' }).click()
  await expect(page.getByRole('heading', { name: 'Decision trace' })).toBeVisible()
  await expect(page.getByRole('button', { name: /Acquire Pressure/ })).toHaveCount(0)
  await page.getByRole('button', { name: /Stop acquisition/ }).click()
  await expect(page.getByRole('button', { name: /Stop acquisition/ })).toHaveAttribute('aria-pressed', 'true')

  await page.getByRole('link', { name: 'Sensor Explorer' }).click()
  await expect(page.getByRole('img', { name: /PS1 by Time/ })).toBeVisible()
  await page.getByRole('button', { name: 'Zoom in' }).press('Enter')
  await page.getByLabel('Compare').selectOption('EPS1')
  await expect(page.getByRole('img', { name: /EPS1 by Time/ })).toBeVisible()

  await page.getByRole('link', { name: 'Robustness Laboratory' }).click()
  await page.getByLabel('Corruption').selectOption('drift')
  await page.getByRole('button', { name: 'Run simulation' }).click()
  await expect(page.getByRole('heading', { name: 'Diagnosis comparison' })).toBeVisible()

  await page.getByRole('link', { name: 'Benchmark Center' }).click()
  await expect(page.getByRole('heading', { name: 'Confusion matrix' })).toBeVisible()
  await page.getByLabel('Component').selectOption('valve')
  await expect(page.getByRole('heading', { name: 'Valve permutation importance' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Acquisition policy comparison' })).toBeVisible()
  if (process.env.HYDROSCOPE_SCREENSHOTS) {
    await page.evaluate(() => document.fonts.ready)
    await page.locator('.analysis-grid').screenshot({ path: '../docs/images/benchmarks.png' })
  }

  await page.getByRole('link', { name: 'History & Reports' }).click()
  await expect(page.getByText('Session storage is available in the local application.')).toBeVisible()
  expect(failing).toEqual([])
})

test('mobile replay fits the viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('./')
  await expect(page.getByRole('heading', { name: 'Hydraulic system' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  if (process.env.HYDROSCOPE_SCREENSHOTS) {
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: '../docs/images/mobile.png', fullPage: true })
  }
  for (const view of ['Diagnostic Workbench', 'Robustness Laboratory', 'Benchmark Center']) {
    await page.getByRole('link', { name: view }).click()
    await expect(page.getByRole('heading', { level: 1, name: view })).toBeVisible()
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  }
})

test('local mode saves and exports a real diagnosis', async ({ page }) => {
  test.skip(!process.env.HYDROSCOPE_TEST_LOCAL, 'Local UCI assets and servers required')
  await page.goto('http://127.0.0.1:5173/#diagnostics')
  await page.getByRole('button', { name: 'Run adaptive diagnosis' }).click()
  await expect(page.getByRole('heading', { name: 'Decision trace' })).toBeVisible()
  if (process.env.HYDROSCOPE_SCREENSHOTS) {
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: '../docs/images/workbench.png', fullPage: true })
  }
  await page.getByRole('button', { name: 'Save diagnosis' }).click()
  await expect(page.getByRole('button', { name: 'Diagnosis saved' })).toBeDisabled()
  await page.getByRole('link', { name: 'History & Reports' }).click()
  const report = page.getByRole('link', { name: 'JSON report' }).first()
  await expect(report).toBeVisible()
  const download = await page.request.get(new URL((await report.getAttribute('href'))!, page.url()).href)
  expect(download.ok()).toBe(true)
  const { result } = await download.json()
  expect(result.components).toHaveLength(4)
  expect(result.configuration.budget).toBe(8)
})

test('V2 presents both executed studies and recorded acquisition', async ({ page }) => {
  await page.goto('./#benchmarks')
  await page.getByRole('button', { name: 'V2 policy study' }).click()
  await expect(page.getByRole('heading', { name: 'Budget matching' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Prediction sets at nominal 90% coverage' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'Download paired cases CSV' })).toBeVisible()
  const evidence = page.getByRole('link', { name: 'Download paired cases CSV' })
  const response = await page.request.get(new URL((await evidence.getAttribute('href'))!, page.url()).href)
  expect(response.ok()).toBe(true)
  expect(await response.text()).toContain('correct_components_difference')
  if (process.env.HYDROSCOPE_V2_SCREENSHOTS) {
    await page.evaluate(() => document.fonts.ready)
    await page.getByRole('heading', { name: 'V2 scientific benchmarks' }).locator('xpath=../..').screenshot({ path: '../docs/images/v2-benchmarks.png' })
  }
  await page.getByLabel('Experimental system').selectOption('aviation')
  await expect(page.getByRole('heading', { name: 'Replicated model comparison' })).toBeVisible()
  await page.getByRole('link', { name: 'Recorded Replay' }).click()
  await page.getByLabel('Replay system').selectOption('aviation')
  await page.getByLabel('Pressure offline').check()
  await page.getByRole('button', { name: 'Play recording' }).click()
  await expect(page.getByRole('heading', { name: 'Risk-aware decision trace' })).toBeVisible()
  await expect(page.getByText('Acquire Pressure', { exact: true })).toHaveCount(0)
  await page.getByLabel('Show simulated drift').check()
  await expect(page.getByText(/Drift is a simulated preview overlay/)).toBeVisible()
  const downloaded = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download JSON report' }).click()
  expect((await downloaded).suggestedFilename()).toMatch(/^hydroscope-aviation-\d+\.json$/)
  if (process.env.HYDROSCOPE_V2_SCREENSHOTS) {
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: '../docs/images/v2-replay.png', fullPage: true })
  }
  await page.setViewportSize({ width: 390, height: 844 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('local recorded player streams over a WebSocket', async ({ page }) => {
  test.skip(!process.env.HYDROSCOPE_TEST_LOCAL, 'Local servers required')
  await page.goto('http://127.0.0.1:5173/#replay')
  await page.getByLabel('Replay system').selectOption('aviation')
  const socket = page.waitForEvent('websocket', { predicate: candidate => candidate.url().includes('/api/v2/replay/stream') })
  await page.getByRole('button', { name: 'Play recording' }).click()
  expect((await socket).url()).toContain('dataset=aviation')
  await expect(page.getByRole('heading', { name: 'Risk-aware decision trace' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Diagnostic report' })).toBeVisible()
})
