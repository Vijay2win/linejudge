import React from 'react';
import {
  IconBell,
  IconCamera,
  IconCpu,
  IconDatabase,
  IconDownload,
  IconEdit,
  IconGrid,
  IconHardDrive,
  IconScore,
  IconServer,
  IconSliders,
  IconStar,
  IconTarget,
  IconTrophy,
  IconVolumeOn,
} from './Icons';
import { getNativePushToken, isNativeIOS, nativeHaptic, nativeNotify } from './nativeBridge';
import type { TennisPreferences } from './settingsStore';
import { MATCH_FORMAT_LABELS, type MatchFormat } from './tennisScore';
import type { ArchiveStorageStats, BridgeStatus, StoragePolicy } from './types';

function fmtGb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  return `${Math.max(0.1, bytes / 1024 ** 2).toFixed(bytes >= 100 * 1024 ** 2 ? 0 : 1)} MB`;
}

interface SettingsViewProps {
  prefs: TennisPreferences;
  onUpdatePrefs: (patch: Partial<TennisPreferences>) => void;
  bridgeStatus: BridgeStatus | null;
  bridgeOnline: boolean;
  bridgeLabel: string;
  bridgeLastSeenLabel: string;
  storageStats?: ArchiveStorageStats | null;
  deviceCacheBytes?: number;
  onUpdateStoragePolicy?: (patch: Partial<StoragePolicy>) => void;
  onEnforceStorageCap?: () => void;
  onBuildProxies?: () => void;
  onHarvestTraining?: () => void;
  onExportManifest?: () => void;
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
  storageStats = null,
  deviceCacheBytes = 0,
  onUpdateStoragePolicy,
  onEnforceStorageCap,
  onBuildProxies,
  onHarvestTraining,
  onExportManifest,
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
            Camera, scoring, alerts, and Spark connection
          </p>
        </div>
      </div>

      {/* 1. Court & Match Configuration */}
      <section className="settings-group">
        <div className="settings-group-head">
          <span className="settings-group-title">Court &amp; Match</span>
          <span className="settings-group-hint">Auto-saved</span>
        </div>
        <div className="settings-card">
          <div className="settings-row">
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconCamera size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Video Source</div>
                <div className="settings-row-desc">
                  Fence camera, stream link, or local file
                </div>
              </div>
            </div>
            <div className="settings-seg">
              <button
                type="button"
                className={`settings-seg-btn ${prefs.videoSource === 'camera' ? 'is-active' : ''}`}
                onClick={() => update({ videoSource: 'camera' })}
              >
                Camera
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.videoSource === 'stream_url' ? 'is-active' : ''}`}
                onClick={() => update({ videoSource: 'stream_url' })}
              >
                Link
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.videoSource === 'upload_video' ? 'is-active' : ''}`}
                onClick={() => update({ videoSource: 'upload_video' })}
              >
                Upload
              </button>
            </div>
          </div>

          {prefs.videoSource === 'camera' ? (
            <div className="settings-row">
              <div className="settings-row-meta">
                <div className="settings-row-label">Camera Lens</div>
                <div className="settings-row-desc">
                  Front for giant display; back for wider view
                </div>
              </div>
              <div className="settings-seg">
                <button
                  type="button"
                  className={`settings-seg-btn ${prefs.cameraFacing === 'user' ? 'is-active' : ''}`}
                  onClick={() => update({ cameraFacing: 'user' })}
                >
                  Front
                </button>
                <button
                  type="button"
                  className={`settings-seg-btn ${prefs.cameraFacing === 'environment' ? 'is-active' : ''}`}
                  onClick={() => update({ cameraFacing: 'environment' })}
                >
                  Back
                </button>
              </div>
            </div>
          ) : prefs.videoSource === 'upload_video' ? (
            <div className="settings-row is-stack">
              <div className="settings-row-meta">
                <div className="settings-row-label">Local Video Replay</div>
                <div className="settings-row-desc">
                  Plays MP4, MOV, or WebM locally with live ball tracking.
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconCamera size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Master Recording Quality</div>
                <div className="settings-row-desc">
                  High preserves 1080p masters; 720p proxies built for replay &amp; models
                </div>
              </div>
            </div>
            <div className="settings-seg">
              <button
                type="button"
                className={`settings-seg-btn ${prefs.recordingQuality === 'high' ? 'is-active' : ''}`}
                onClick={() => update({ recordingQuality: 'high' })}
              >
                High 8 Mbps
              </button>
              <button
                type="button"
                className={`settings-seg-btn ${prefs.recordingQuality === 'balanced' ? 'is-active' : ''}`}
                onClick={() => update({ recordingQuality: 'balanced' })}
              >
                Balanced
              </button>
            </div>
          </div>

          <div className="settings-row">
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconGrid size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Court Mode</div>
                <div className="settings-row-desc">Singles sidelines vs full doubles alleys</div>
              </div>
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconTrophy size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Match Format</div>
                <div className="settings-row-desc">Default set & tiebreak rules</div>
              </div>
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconSliders size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Deuce Scoring</div>
                <div className="settings-row-desc">Standard Advantage vs No-Ad sudden death</div>
              </div>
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconTarget size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Auto Line Calling</div>
                <div className="settings-row-desc">
                  Continuous bounce judging on painted lines
                </div>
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconVolumeOn size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Voice Callouts</div>
                <div className="settings-row-desc">
                  Loud OUT, FAULT &amp; NET alerts (silent on IN)
                </div>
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconEdit size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Rally Annotator</div>
                <div className="settings-row-desc">
                  Show rally correction and export tools on videos
                </div>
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
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconScore size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">Scoreboard Player Labels</div>
                <div className="settings-row-desc">Shown on the live scoreboard and match reports</div>
              </div>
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
          <span className="settings-group-title">Notifications</span>
          <span className="settings-group-hint">Outbound from Spark</span>
        </div>
        <div className="settings-card">
          <div className="settings-row">
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconBell size={15} /></span>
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
                    title: 'LineJudge Ready',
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

      {/* 3. Storage Cap & Training Data Harvesting (200 GB Max) */}
      <section className="settings-group">
        <div className="settings-group-head">
          <span className="settings-group-title">Storage &amp; Training Data</span>
          <span className="settings-group-hint">200 GB Max</span>
        </div>
        <div className="settings-card">
          {(() => {
            const totalB = storageStats?.total_bytes ?? 0;
            const mastersB = storageStats?.masters_bytes ?? 0;
            const proxiesB = storageStats?.proxies_bytes ?? 0;
            const trainingB = storageStats?.training_bytes ?? 0;
            const policy = storageStats?.policy;
            const capGb = Math.round(policy?.max_storage_gb ?? 200);
            const capB = storageStats?.cap_bytes ?? capGb * 1024 ** 3;
            const mPct = capB > 0 ? Math.min(100, (mastersB / capB) * 100) : 0;
            const pPct = capB > 0 ? Math.min(100 - mPct, (proxiesB / capB) * 100) : 0;
            const tPct = capB > 0 ? Math.min(100 - mPct - pPct, (trainingB / capB) * 100) : 0;
            const usedPct = capB > 0 ? Math.min(100, (totalB / capB) * 100) : 0;
            const ts = storageStats?.training_summary;
            return (
              <>
                <div className="settings-row is-stack">
                  <div className="settings-row-left" style={{ width: '100%' }}>
                    <span className="settings-row-icon"><IconHardDrive size={15} /></span>
                    <div className="settings-row-meta" style={{ flex: 1 }}>
                      <div className="settings-row-label">
                        {fmtGb(totalB)} used of {capGb} GB ({usedPct.toFixed(1)}%)
                      </div>
                      <div className="settings-row-desc">
                        HQ masters, 720p model/replay proxies &amp; harvested training set · Device cache {fmtGb(deviceCacheBytes)} / 1.5 GB
                      </div>
                    </div>
                  </div>
                  <div className="storage-seg-bar" style={{ marginTop: 10 }}>
                    {mPct > 0 && <div className="storage-seg is-masters" style={{ width: `${Math.max(1.5, mPct)}%` }} />}
                    {pPct > 0 && <div className="storage-seg is-proxies" style={{ width: `${Math.max(1, pPct)}%` }} />}
                    {tPct > 0 && <div className="storage-seg is-training" style={{ width: `${Math.max(1, tPct)}%` }} />}
                  </div>
                  <div className="storage-legend-row">
                    <span><i className="storage-dot is-masters" /> HQ Masters {fmtGb(mastersB)}</span>
                    <span><i className="storage-dot is-proxies" /> Proxies {fmtGb(proxiesB)}</span>
                    <span><i className="storage-dot is-training" /> Training {fmtGb(trainingB)}</span>
                  </div>
                </div>

                <div className="settings-row">
                  <div className="settings-row-left">
                    <span className="settings-row-icon"><IconHardDrive size={15} /></span>
                    <div className="settings-row-meta">
                      <div className="settings-row-label">Total Storage Cap</div>
                      <div className="settings-row-desc">Oldest unstarred items auto-evict when exceeded</div>
                    </div>
                  </div>
                  <div className="storage-cap-pills">
                    {[50, 100, 150, 200].map((gb) => (
                      <button
                        key={gb}
                        type="button"
                        className={`storage-cap-btn ${capGb === gb ? 'is-active' : ''}`}
                        disabled={!bridgeOnline || !onUpdateStoragePolicy}
                        onClick={() => onUpdateStoragePolicy?.({ max_storage_gb: gb })}
                      >
                        {gb}G
                      </button>
                    ))}
                  </div>
                </div>

                <div className="settings-row">
                  <div className="settings-row-left">
                    <span className="settings-row-icon"><IconCpu size={15} /></span>
                    <div className="settings-row-meta">
                      <div className="settings-row-label">Auto-Build 720p Proxies</div>
                      <div className="settings-row-desc">
                        Keep HQ master, transcode lighter copy for models &amp; replay
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={policy?.auto_transcode_proxy ?? true}
                    disabled={!bridgeOnline || !onUpdateStoragePolicy}
                    className={`settings-switch ${(policy?.auto_transcode_proxy ?? true) ? 'is-on' : ''}`}
                    onClick={() =>
                      onUpdateStoragePolicy?.({ auto_transcode_proxy: !(policy?.auto_transcode_proxy ?? true) })
                    }
                  >
                    <span className="settings-switch-thumb" />
                  </button>
                </div>

                <div className="settings-row">
                  <div className="settings-row-left">
                    <span className="settings-row-icon"><IconDatabase size={15} /></span>
                    <div className="settings-row-meta">
                      <div className="settings-row-label">Auto-Harvest Training Data</div>
                      <div className="settings-row-desc">
                        {ts
                          ? `${ts.harvested_matches} matches · ${ts.total_rallies} rallies · ${ts.total_clips} clips · ${ts.total_frames} frames`
                          : 'Auto-extract rally clips, bounce frames & labels'}
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={policy?.auto_harvest_training ?? true}
                    disabled={!bridgeOnline || !onUpdateStoragePolicy}
                    className={`settings-switch ${(policy?.auto_harvest_training ?? true) ? 'is-on' : ''}`}
                    onClick={() =>
                      onUpdateStoragePolicy?.({ auto_harvest_training: !(policy?.auto_harvest_training ?? true) })
                    }
                  >
                    <span className="settings-switch-thumb" />
                  </button>
                </div>

                <div className="settings-row">
                  <div className="settings-row-left">
                    <span className="settings-row-icon"><IconStar size={15} /></span>
                    <div className="settings-row-meta">
                      <div className="settings-row-label">Protect Starred Matches</div>
                      <div className="settings-row-desc">Never auto-evict starred recordings</div>
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={policy?.protect_starred ?? true}
                    disabled={!bridgeOnline || !onUpdateStoragePolicy}
                    className={`settings-switch ${(policy?.protect_starred ?? true) ? 'is-on' : ''}`}
                    onClick={() =>
                      onUpdateStoragePolicy?.({ protect_starred: !(policy?.protect_starred ?? true) })
                    }
                  >
                    <span className="settings-switch-thumb" />
                  </button>
                </div>

                <div className="settings-row is-stack">
                  <div className="storage-actions-row">
                    <button
                      type="button"
                      className="btn-cam-ctrl"
                      disabled={!bridgeOnline || !onHarvestTraining}
                      onClick={() => onHarvestTraining?.()}
                    >
                      <IconDatabase size={13} /> Harvest All
                    </button>
                    <button
                      type="button"
                      className="btn-cam-ctrl"
                      disabled={!bridgeOnline || !onBuildProxies}
                      onClick={() => onBuildProxies?.()}
                    >
                      <IconCpu size={13} /> Build Proxies
                    </button>
                    <button
                      type="button"
                      className="btn-cam-ctrl"
                      disabled={!bridgeOnline || !onEnforceStorageCap}
                      onClick={() => onEnforceStorageCap?.()}
                    >
                      Enforce Cap
                    </button>
                    <button
                      type="button"
                      className="btn-cam-ctrl"
                      disabled={!bridgeOnline || !onExportManifest}
                      onClick={() => onExportManifest?.()}
                    >
                      <IconDownload size={13} /> Manifest JSON
                    </button>
                  </div>
                </div>
              </>
            );
          })()}
        </div>
      </section>

      {/* 4. Spark Bridge & Account */}
      <section className="settings-group">
        <div className="settings-group-head">
          <span className="settings-group-title">System</span>
          <span className="settings-group-hint">DGX Spark Local AI</span>
        </div>
        <div className="settings-card">
          <div className="settings-row">
            <div className="settings-row-left">
              <span className="settings-row-icon"><IconServer size={15} /></span>
              <div className="settings-row-meta">
                <div className="settings-row-label">DGX Spark Bridge</div>
                <div className="settings-row-desc">
                  {bridgeStatus?.hostname || 'spark'}
                  {bridgeStatus?.version ? ` • v${bridgeStatus.version}` : ''} • Last heartbeat{' '}
                  {bridgeLastSeenLabel}
                </div>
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
