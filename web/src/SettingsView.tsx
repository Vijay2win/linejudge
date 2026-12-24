import React from 'react';
import { getNativePushToken, isNativeIOS, nativeHaptic, nativeNotify } from './nativeBridge';
import type { TennisPreferences } from './settingsStore';
import { MATCH_FORMAT_LABELS, type MatchFormat } from './tennisScore';
import type { BridgeStatus } from './types';

interface SettingsViewProps {
  prefs: TennisPreferences;
  onUpdatePrefs: (patch: Partial<TennisPreferences>) => void;
  bridgeStatus: BridgeStatus | null;
  bridgeOnline: boolean;
  bridgeLabel: string;
  bridgeLastSeenLabel: string;
  userEmail: string;
  refreshing: boolean;
  onForceSync: () => void;
  onSignOut: () => void;
  onNotify: (kind: 'success' | 'error' | 'info', text: string) => void;
}

export default function SettingsView({
  prefs,
  onUpdatePrefs,
  bridgeStatus,
  bridgeOnline,
  bridgeLabel,
  bridgeLastSeenLabel,
  userEmail,
  refreshing,
  onForceSync,
  onSignOut,
  onNotify,
}: SettingsViewProps) {
  const nativeApp = isNativeIOS();
  const apnsToken = getNativePushToken();

  const update = (patch: Partial<TennisPreferences>) => {
    nativeHaptic('light');
    onUpdatePrefs(patch);
  };

  return (
    <main className="settings-stage">
      <div className="settings-header">
        <div>
          <h1 className="settings-title">Settings</h1>
          <p className="settings-subtitle">
            Camera lens, match scoring, callouts, notifications, and DGX Spark status
          </p>
        </div>
      </div>

      {/* 1. Court & Match Configuration */}
      <section className="settings-group">
        <div className="settings-group-head">
          <span className="settings-group-title">🎾 Court & Match Setup</span>
          <span className="settings-group-hint">Saved automatically</span>
        </div>
        <div className="settings-card">
          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Video Source</div>
              <div className="settings-row-desc">
                Use your iPhone camera on the fence or stream a remote single-court webcam link
              </div>
            </div>
            <div className="settings-seg">
              <button
                type="button"
                className={`settings-seg-btn ${prefs.videoSource === 'camera' ? 'is-active' : ''}`}
                onClick={() => update({ videoSource: 'camera' })}
              >
                📱 Camera
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.videoSource === 'stream_url' ? 'is-active' : ''}`}
                onClick={() => update({ videoSource: 'stream_url' })}
              >
                🌐 Link
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.videoSource === 'upload_video' ? 'is-active' : ''}`}
                onClick={() => update({ videoSource: 'upload_video' })}
              >
                🎞 Upload
              </button>
            </div>
          </div>

          {prefs.videoSource === 'camera' ? (
            <div className="settings-row">
              <div className="settings-row-meta">
                <div className="settings-row-label">Camera Lens</div>
                <div className="settings-row-desc">
                  Front camera shows the giant always-on IN/OUT screen; back camera gives a wider view
                </div>
              </div>
              <div className="settings-seg">
                <button
                  type="button"
                  className={`settings-seg-btn ${prefs.cameraFacing === 'user' ? 'is-active' : ''}`}
                  onClick={() => update({ cameraFacing: 'user' })}
                >
                  📱 Front Cam
                </button>
                <button
                  type="button"
                  className={`settings-seg-btn ${prefs.cameraFacing === 'environment' ? 'is-active' : ''}`}
                  onClick={() => update({ cameraFacing: 'environment' })}
                >
                  📷 Back Cam
                </button>
              </div>
            </div>
          ) : prefs.videoSource === 'upload_video' ? (
            <div className="settings-row is-stack">
              <div className="settings-row-meta">
                <div className="settings-row-label">Local Video Replay & Live Ball Tracker</div>
                <div className="settings-row-desc">
                  Pick any local match recording (.mp4, .mov, .webm) on the Judge tab to watch the
                  game side-by-side with the real-time ball tracker, court map, and live RTF meter —
                  100% locally on your device.
                </div>
              </div>
            </div>
          ) : (
            <div className="settings-row is-stack">
              <div className="settings-row-meta">
                <div className="settings-row-label">Court Stream Link (Single Court)</div>
                <div className="settings-row-desc">
                  Paste a club webcam page (e.g. SCVCC court cam), IPCamLive link, or direct .m3u8 URL.
                  Optional login is stored only on this device and sent securely to DGX Spark.
                </div>
              </div>
              <div className="stream-config-fields">
                <input
                  type="url"
                  className="stream-field-input"
                  placeholder="https://www.scvcc.com/Default.aspx?p=dynamicmodule&pageid=306&ssid=100370&vnf=1"
                  value={prefs.streamUrl}
                  onChange={(e) => onUpdatePrefs({ streamUrl: e.target.value })}
                  autoCapitalize="none"
                  autoCorrect="off"
                  spellCheck={false}
                />
                <div className="stream-creds-row">
                  <input
                    type="text"
                    className="stream-field-input"
                    placeholder="Site username (optional)"
                    value={prefs.streamUsername}
                    onChange={(e) => onUpdatePrefs({ streamUsername: e.target.value })}
                    autoCapitalize="none"
                    autoCorrect="off"
                    autoComplete="username"
                  />
                  <input
                    type="password"
                    className="stream-field-input"
                    placeholder="Site password (optional)"
                    value={prefs.streamPassword}
                    onChange={(e) => onUpdatePrefs({ streamPassword: e.target.value })}
                    autoComplete="current-password"
                  />
                </div>
              </div>
            </div>
          )}

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Court Mode</div>
              <div className="settings-row-desc">Singles sidelines vs full doubles alleys</div>
            </div>
            <div className="settings-seg">
              <button
                type="button"
                className={`settings-seg-btn ${prefs.courtMode === 'singles' ? 'is-active' : ''}`}
                onClick={() => update({ courtMode: 'singles' })}
              >
                Singles
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.courtMode === 'doubles' ? 'is-active' : ''}`}
                onClick={() => update({ courtMode: 'doubles' })}
              >
                Doubles
              </button>
            </div>
          </div>

          <div className="settings-row is-stack">
            <div className="settings-row-meta">
              <div className="settings-row-label">Match Format</div>
              <div className="settings-row-desc">Default set & tiebreak rules</div>
            </div>
            <div className="settings-pills">
              {(Object.keys(MATCH_FORMAT_LABELS) as MatchFormat[]).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  className={`settings-pill-btn ${prefs.matchFormat === fmt ? 'is-active' : ''}`}
                  onClick={() => update({ matchFormat: fmt })}
                >
                  {MATCH_FORMAT_LABELS[fmt]}
                </button>
              ))}
            </div>
          </div>

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Deuce Scoring</div>
              <div className="settings-row-desc">Standard Advantage vs No-Ad sudden death</div>
            </div>
            <div className="settings-seg">
              <button
                type="button"
                className={`settings-seg-btn ${!prefs.noAd ? 'is-active' : ''}`}
                onClick={() => update({ noAd: false })}
              >
                Standard Ad
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.noAd ? 'is-active' : ''}`}
                onClick={() => update({ noAd: true })}
              >
                No-Ad
              </button>
            </div>
          </div>

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Auto Line Calling (IN / OUT)</div>
              <div className="settings-row-desc">
                Continuously judges live bounces directly against painted white court lines on DGX Spark
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={prefs.autoCallEnabled}
              className={`settings-switch ${prefs.autoCallEnabled ? 'is-on' : ''}`}
              onClick={() => update({ autoCallEnabled: !prefs.autoCallEnabled })}
            >
              <span className="settings-switch-thumb" />
            </button>
          </div>

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Voice Callouts</div>
              <div className="settings-row-desc">
                Speaks IN / OUT aloud through iPhone speaker even if silent switch is on
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={prefs.voiceEnabled}
              className={`settings-switch ${prefs.voiceEnabled ? 'is-on' : ''}`}
              onClick={() => update({ voiceEnabled: !prefs.voiceEnabled })}
            >
              <span className="settings-switch-thumb" />
            </button>
          </div>

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Video Annotator &amp; Human Corrections</div>
              <div className="settings-row-desc">
                Show Advanced Video controls on replays and Split Watch to mark rallies, fix AI
                mistakes, and export ground-truth JSON
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={prefs.advancedVideoTools}
              className={`settings-switch ${prefs.advancedVideoTools ? 'is-on' : ''}`}
              onClick={() => update({ advancedVideoTools: !prefs.advancedVideoTools })}
            >
              <span className="settings-switch-thumb" />
            </button>
          </div>

          <div className="settings-row is-stack">
            <div className="settings-row-meta">
              <div className="settings-row-label">Scoreboard Player Labels</div>
              <div className="settings-row-desc">Shown on the live scoreboard and match reports</div>
            </div>
            <div className="settings-names-row">
              <label className="settings-input-wrap">
                <span>You</span>
                <input
                  type="text"
                  className="tennis-name-input"
                  value={prefs.meName}
                  maxLength={12}
                  onChange={(e) => onUpdatePrefs({ meName: e.target.value.toUpperCase() || 'ME' })}
                />
              </label>
              <span className="settings-vs">vs</span>
              <label className="settings-input-wrap">
                <span>Opponent</span>
                <input
                  type="text"
                  className="tennis-name-input"
                  value={prefs.oppName}
                  maxLength={12}
                  onChange={(e) => onUpdatePrefs({ oppName: e.target.value.toUpperCase() || 'OPP' })}
                />
              </label>
            </div>
          </div>
        </div>
      </section>

      {/* 2. Notifications & Watch */}
      <section className="settings-group">
        <div className="settings-group-head">
          <span className="settings-group-title">🔔 Notifications & Watch</span>
          <span className="settings-group-hint">Outbound-only from DGX Spark</span>
        </div>
        <div className="settings-card">
          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">iPhone App Alerts</div>
              <div className="settings-row-desc">
                {apnsToken
                  ? `Remote APNs registered (${apnsToken.environment})`
                  : nativeApp
                    ? 'Active in-app native iOS banners'
                    : 'Install LineJudge iOS app for native banners & Wake Lock'}
              </div>
            </div>
            <span className={`settings-badge ${apnsToken || nativeApp ? 'is-ok' : 'is-muted'}`}>
              {apnsToken ? 'APNs ON' : nativeApp ? 'In-App ON' : 'Web'}
            </span>
          </div>

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Spark APNs Relay</div>
              <div className="settings-row-desc">
                {bridgeStatus?.apns_enabled
                  ? 'DGX Spark delivering HTTP/2 APNs match-report pushes'
                  : 'Standby (add .p8 APNs key to bridge/secrets/ on spark)'}
              </div>
            </div>
            <span className={`settings-badge ${bridgeStatus?.apns_enabled ? 'is-ok' : 'is-muted'}`}>
              {bridgeStatus?.apns_enabled ? 'Active' : 'Standby'}
            </span>
          </div>

          {nativeApp && (
            <div className="settings-row">
              <div className="settings-row-meta">
                <div className="settings-row-label">Test iPhone Banner</div>
                <div className="settings-row-desc">Fires an immediate local notification</div>
              </div>
              <button
                type="button"
                className="btn-cam-ctrl"
                onClick={() => {
                  nativeHaptic('success');
                  nativeNotify({
                    id: `lj_test_${Date.now()}`,
                    title: '🎾 LineJudge Ready',
                    body: 'Your court alerts and match reports are enabled.',
                    tab: 'matches',
                  });
                  onNotify('success', 'Test notification sent');
                }}
              >
                Send Test
              </button>
            </div>
          )}
        </div>
      </section>

      {/* 3. Spark Bridge & Account */}
      <section className="settings-group">
        <div className="settings-group-head">
          <span className="settings-group-title">⚙️ System & Account</span>
          <span className="settings-group-hint">DGX Spark Local VLM</span>
        </div>
        <div className="settings-card">
          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">DGX Spark Bridge</div>
              <div className="settings-row-desc">
                {bridgeStatus?.hostname || 'spark'}
                {bridgeStatus?.version ? ` • v${bridgeStatus.version}` : ''} • Last heartbeat{' '}
                {bridgeLastSeenLabel}
              </div>
            </div>
            <div className="settings-inline-actions">
              <span className={`settings-badge ${bridgeOnline ? 'is-ok' : 'is-err'}`}>
                {bridgeLabel}
              </span>
              <button
                type="button"
                className="btn-cam-ctrl"
                disabled={refreshing}
                onClick={onForceSync}
              >
                {refreshing ? 'Syncing...' : '↻ Sync'}
              </button>
            </div>
          </div>

          <div className="settings-row">
            <div className="settings-row-meta">
              <div className="settings-row-label">Signed-in Account</div>
              <div className="settings-row-desc">{userEmail}</div>
            </div>
            <button type="button" className="btn-cam-ctrl is-danger" onClick={onSignOut}>
              Sign out
            </button>
          </div>
        </div>
      </section>
    </main>
  );
}
