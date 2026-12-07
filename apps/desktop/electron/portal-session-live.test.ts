import { execFile } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import { build } from 'esbuild'
import { expect, test } from 'vitest'

// Portal authentication is now pure Node + system-browser PKCE, not Chromium
// cookies. Keep the actual socket/child integration without an unrelated GUI.
test('real portal PKCE callback, single-flight refresh and rejected credentials', async () => {
  const root = await mkdtemp(join(tmpdir(), 'hermes-portal-session-'))
  try {
    const bundle = join(root, 'main.cjs')
    await build({
      entryPoints: [fileURLToPath(new URL('./portal-session-live-fixture/main.ts', import.meta.url))],
      outfile: bundle, bundle: true, platform: 'node', format: 'cjs'
    })
    const { stdout } = await promisify(execFile)(process.execPath, [bundle], {
      env: {
        PATH: process.env.PATH,
        // Preserve the launcher's private libc++ route on older macOS hosts.
        DYLD_LIBRARY_PATH: process.env.DYLD_LIBRARY_PATH,
        HERMES_HOME: join(root, '.hermes'), XDG_CONFIG_HOME: join(root, 'config')
      },
      timeout: 120_000,
      killSignal: 'SIGKILL'
    })
    expect(stdout).toContain('PORTAL_SESSION_LIVE_OK')
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}, 135_000)
