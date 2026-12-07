import assert from 'node:assert/strict'
import { writeSync } from 'node:fs'
import { join } from 'node:path'

import { app } from 'electron'

import { httpStatusError } from '../api-transport'
import type { NativeTokenSet } from '../native-oauth'
import { createPortalSession } from '../portal-session'

// Upstream replaced partition-cookie login with system-browser PKCE. Exercise
// the real loopback callback in Electron, using synthetic token exchange only.
app.setPath('userData', join(process.argv[2], 'user-data'))
app.on('window-all-closed', () => {})

async function run() {
  await app.whenReady()
  let stored: NativeTokenSet | null = null
  let now = 1_000
  let refreshes = 0
  let rejectRefresh = false
  let authorize: URL | null = null
  let releaseLogin = () => {}
  const loginGate = new Promise<void>(resolve => { releaseLogin = resolve })
  let callback: Promise<unknown> | null = null
  const portal = createPortalSession({
    resolvePortalBaseUrl: () => 'https://portal.example.test',
    loadTokens: () => stored,
    storeTokens: (_key, tokens) => { stored = tokens },
    clearTokens: () => { stored = null },
    nowSeconds: () => now,
    loginTimeoutMs: 10_000,
    openExternal: async url => {
      authorize = new URL(url)
      const target = new URL(authorize.searchParams.get('redirect_uri')!)
      assert.equal(target.hostname, '127.0.0.1')
      assert.equal(authorize.searchParams.get('code_challenge_method'), 'S256')
      target.searchParams.set('state', authorize.searchParams.get('state')!)
      target.searchParams.set('code', 'synthetic-code')
      callback = loginGate.then(() => fetch(target).then(response => {
        assert.equal(response.status, 200)
        return response.text()
      }))
    },
    postJson: async (_url, raw) => {
      const body = raw as Record<string, string>
      if (body.grant_type === 'authorization_code') {
        assert.equal(body.code, 'synthetic-code')
        assert.ok(body.code_verifier.length >= 43)
      } else {
        assert.equal(body.grant_type, 'refresh_token')
        assert.equal(body.refresh_token, 'refresh-0')
        refreshes++
        await new Promise(resolve => setTimeout(resolve, 20))
        if (rejectRefresh) throw httpStatusError(400, JSON.stringify({ error: 'invalid_grant' }))
      }
      return { access_token: `access-${refreshes}`, refresh_token: `refresh-${refreshes}`, token_type: 'Bearer', expires_in: 900 }
    }
  })
  assert.equal(portal.hasLivePortalSession(), false)
  const login = portal.login()
  // Wait for the real listener to advertise its URL without fixed sleeps.
  for (let i = 0; !authorize && i < 100; i++) await new Promise(resolve => setTimeout(resolve, 10))
  assert.ok(authorize)
  assert.equal(portal.hasLivePortalSession(), false)
  releaseLogin()
  assert.deepEqual(await login, { signedIn: true })
  await callback
  assert.equal(await portal.getPortalAccessToken(), 'access-0')
  now += 1_000
  assert.deepEqual(await Promise.all([portal.getPortalAccessToken(), portal.getPortalAccessToken()]), ['access-1', 'access-1'])
  assert.equal(refreshes, 1)
  assert.equal((stored as NativeTokenSet | null)?.refreshToken, 'refresh-1')
  // A rejected refresh clears durable credentials, never reports stale success.
  stored = { ...(stored as unknown as NativeTokenSet), refreshToken: 'refresh-0' }
  rejectRefresh = true
  now += 1_000
  assert.equal(await portal.getPortalAccessToken(), null)
  assert.equal(stored, null)
  assert.equal(portal.hasLivePortalSession(), false)
  // Preserve the carried synchronous completion marker under process exit.
  writeSync(1, 'PORTAL_SESSION_LIVE_OK\n')
}

void run().then(() => app.exit(0), error => {
  console.error(error)
  app.exit(1)
})
