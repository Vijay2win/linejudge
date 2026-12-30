import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  getRedirectResult,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithCredential,
  signInWithPopup,
  signInWithRedirect,
  signOut,
  type User,
} from 'firebase/auth';
import {
  addDoc,
  collection,
  doc,
  getDocFromServer,
  onSnapshot,
  serverTimestamp,
  setDoc,
  type Timestamp,
} from 'firebase/firestore';
import { auth, db, googleProvider, isFirebaseConfigured } from './firebase';
import {
  getNativePushToken,
  isNativeIOS,
  nativeGoogleSignIn,
  nativeHaptic,
  nativeSyncUiState,
  type NativePushToken,
} from './nativeBridge';
import CoachChat from './CoachChat';
import {
  IconCoach,
  IconGoogle,
  IconJudge,
  IconRefresh,
  IconReplay,
  IconScore,
  IconSettings,
} from './Icons';
import SettingsView from './SettingsView';
import TennisCoach from './TennisCoach';
import {
  loadTennisPrefs,
  saveTennisPrefs,
  type TennisPreferences,
} from './settingsStore';
import { getLocalVideoStorageStats } from './videoStore';
import type { ArchiveStorageStats, BridgeStatus, StoragePolicy } from './types';

const STALE_THRESHOLD_MS = 120_000;

type ActiveTab = 'court' | 'score' | 'matches' | 'coach' | 'settings';
type DuoPosture = 'folded' | 'landscape' | 'open';

function detectDuoPosture(): DuoPosture {
  if (typeof window === 'undefined') return 'folded';
  const w = window.innerWidth;
  const h = window.innerHeight;
  const segments = (
    window as unknown as { viewport?: { segments?: unknown[] } }
  ).viewport?.segments;
  if (Array.isArray(segments) && segments.length >= 2) {
    return 'open';
  }
  if (w >= 700 && h >= 520) {
    return 'open';
  }
  if (w > h && w >= 540) {
    return 'landscape';
  }
  return 'folded';
}

interface ToastState {
  id: number;
  kind: 'info' | 'success' | 'error';
  text: string;
}

function formatAgo(ts?: Timestamp | null, nowMs = Date.now()): string {
  if (!ts) return 'Never';
  const diffSec = Math.max(0, Math.floor((nowMs - ts.toMillis()) / 1000));
  if (diffSec < 5) return 'Just now';
  if (diffSec < 60) return `${diffSec}s ago`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [signingIn, setSigningIn] = useState(false);
  const [accessStatus, setAccessStatus] = useState<'checking' | 'authorized' | 'denied'>('checking');

  const [activeTab, setActiveTab] = useState<ActiveTab>('court');
  const [posture, setPosture] = useState<DuoPosture>(() => detectDuoPosture());
  const [prefs, setPrefs] = useState<TennisPreferences>(() => loadTennisPrefs());
  const [bridgeStatus, setBridgeStatus] = useState<BridgeStatus | null>(null);
  const [storageStats, setStorageStats] = useState<ArchiveStorageStats | null>(null);
  const [deviceCacheBytes, setDeviceCacheBytes] = useState(0);
  const [refreshEpoch, setRefreshEpoch] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [toast, setToast] = useState<ToastState | null>(null);
  const [tennisRec, setTennisRec] = useState<{ active: boolean; elapsedSec: number }>({
    active: false,
    elapsedSec: 0,
  });
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback((kind: ToastState['kind'], text: string) => {
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    setToast({ id: Date.now(), kind, text });
    toastTimerRef.current = window.setTimeout(() => setToast(null), 3500);
  }, []);

  const updatePrefs = useCallback((patch: Partial<TennisPreferences>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      saveTennisPrefs(next);
      return next;
    });
  }, []);

  const handleRecordingState = useCallback((active: boolean, elapsedSec: number) => {
    setTennisRec((prev) =>
      prev.active === active && prev.elapsedSec === elapsedSec ? prev : { active, elapsedSec }
    );
  }, []);

  useEffect(() => {
    const onResize = () => setPosture(detectDuoPosture());
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.removeEventListener('orientationchange', onResize);
    };
  }, []);

  useEffect(() => {
    if (isNativeIOS()) {
      document.body.classList.add('is-ios-app');
    }
    return () => document.body.classList.remove('is-ios-app');
  }, []);

  useEffect(() => {
    nativeSyncUiState({
      tab: activeTab,
      fullScreenLive: Boolean(tennisRec.active && activeTab === 'court'),
      recording: tennisRec.active,
      authenticated: Boolean(user && accessStatus === 'authorized'),
    });
  }, [activeTab, tennisRec.active, user, accessStatus]);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 5000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    if (!isFirebaseConfigured) {
      setAuthReady(true);
      return;
    }
    getRedirectResult(auth).catch((err) => {
      setAuthError(err?.message || 'Sign-in failed. Try again.');
    });
    const unsub = onAuthStateChanged(auth, (nextUser) => {
      setUser(nextUser);
      setAccessStatus('checking');
      setAuthError(null);
      setSigningIn(false);
      setAuthReady(true);
    });
    return unsub;
  }, []);

  const refreshFromServer = useCallback(async (rebind = false) => {
    setNowMs(Date.now());
    setRefreshing(true);
    try {
      const snap = await getDocFromServer(doc(db, 'bridge', 'status'));
      if (snap.exists()) setBridgeStatus(snap.data() as BridgeStatus);
      if (rebind) setRefreshEpoch((e) => e + 1);
    } catch {
      // live listener retries automatically
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    if (!user || !isFirebaseConfigured) {
      setAccessStatus('checking');
      setBridgeStatus(null);
      return;
    }
    const unsub = onSnapshot(
      doc(db, 'bridge', 'status'),
      (snap) => {
        setAccessStatus('authorized');
        setBridgeStatus(snap.exists() ? (snap.data() as BridgeStatus) : null);
      },
      (err) => {
        if (err.code === 'permission-denied') {
          setAccessStatus('denied');
        } else {
          showToast('error', `Bridge sync error: ${err.message}`);
        }
      }
    );
    return unsub;
  }, [user, refreshEpoch, showToast]);

  // Register APNs token if running inside native iOS app with push enabled
  useEffect(() => {
    if (!user?.email || accessStatus !== 'authorized' || !isFirebaseConfigured) return;
    const saveToken = async (reg: NativePushToken | null) => {
      if (!reg || !reg.token || reg.token.length < 32) return;
      try {
        await setDoc(
          doc(db, 'push_tokens', `ios_${reg.token.slice(0, 32)}`),
          {
            token: reg.token,
            environment: reg.environment === 'sandbox' ? 'sandbox' : 'production',
            platform: 'ios',
            device_name: (reg.deviceName || 'iPhone').slice(0, 64),
            owner: user.email,
            updated_at: serverTimestamp(),
          },
          { merge: true }
        );
      } catch {
        // non-fatal
      }
    };
    void saveToken(getNativePushToken());
    const onTok = (ev: Event) => void saveToken((ev as CustomEvent<NativePushToken>).detail);
    window.addEventListener('linejudge:pushToken', onTok);
    return () => window.removeEventListener('linejudge:pushToken', onTok);
  }, [user?.email, accessStatus]);

  // Native deep-linking (`linejudge://tab/...` + Quick Actions + Push tap)
  useEffect(() => {
    const applyTab = (raw: string) => {
      const clean = raw.trim().toLowerCase();
      if (
        clean === 'court' ||
        clean === 'score' ||
        clean === 'matches' ||
        clean === 'coach' ||
        clean === 'settings'
      ) {
        setActiveTab(clean);
      } else if (clean === 'tennis' || clean === 'judge') {
        setActiveTab('court');
      } else if (clean === 'replay' || clean === 'highlights') {
        setActiveTab('matches');
      }
    };
    const q = new URLSearchParams(window.location.search).get('tab');
    if (q) applyTab(q);
    const onNav = (ev: Event) => {
      const detail = (ev as CustomEvent<{ tab?: string }>).detail;
      if (detail?.tab) applyTab(detail.tab);
    };
    window.addEventListener('linejudge:navigate', onNav);
    return () => window.removeEventListener('linejudge:navigate', onNav);
  }, []);

  const bridgeHealth = useMemo(() => {
    if (!bridgeStatus || !bridgeStatus.last_seen) {
      return { state: 'offline' as const, label: 'Offline' };
    }
    const ageMs = nowMs - bridgeStatus.last_seen.toMillis();
    if (!bridgeStatus.online || ageMs > STALE_THRESHOLD_MS) {
      return { state: 'offline' as const, label: 'Offline' };
    }
    return { state: 'online' as const, label: 'Spark' };
  }, [bridgeStatus, nowMs]);

  const handleSignIn = async (mode: 'redirect' | 'popup') => {
    setAuthError(null);
    setSigningIn(true);
    try {
      if (isNativeIOS()) {
        const tokens = await nativeGoogleSignIn();
        const cred = GoogleAuthProvider.credential(tokens.idToken, tokens.accessToken);
        await signInWithCredential(auth, cred);
        nativeHaptic('success');
        setSigningIn(false);
        return;
      }
      if (mode === 'redirect') {
        await signInWithRedirect(auth, googleProvider);
      } else {
        await signInWithPopup(auth, googleProvider);
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Unable to sign in');
      setSigningIn(false);
    }
  };

  const runSparkStorageReq = useCallback(
    async (kind: string, payload: Record<string, unknown> = {}, notifyOnDone?: string) => {
      if (!user || bridgeHealth.state === 'offline') return;
      try {
        const reqRef = await addDoc(collection(db, 'tennis_requests'), {
          kind,
          ...payload,
          status: 'pending',
          requested_by: user.email || '',
          created_at: serverTimestamp(),
        });
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(() => { unsub(); resolve(); }, 180_000);
          const unsub = onSnapshot(reqRef, (snap) => {
            const d = snap.data() as
              | { status?: string; result?: { ok?: boolean; storage?: ArchiveStorageStats; [k: string]: unknown } }
              | undefined;
            if (!d || d.status === 'pending' || d.status === 'processing') return;
            window.clearTimeout(timer);
            unsub();
            if (d.status === 'done' && d.result) {
              if (d.result.storage) setStorageStats(d.result.storage);
              if (kind === 'export_training_manifest' && d.result.ok) {
                const blob = new Blob([JSON.stringify(d.result, null, 2)], { type: 'application/json' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `linejudge_training_manifest_${new Date().toISOString().slice(0, 10)}.json`;
                a.click();
                window.setTimeout(() => URL.revokeObjectURL(url), 1000);
                showToast('success', 'Exported training dataset manifest JSON');
              } else if (notifyOnDone) {
                showToast('success', notifyOnDone);
              }
            }
            resolve();
          });
        });
      } catch (err) {
        showToast('error', err instanceof Error ? err.message : 'Storage request failed');
      }
    },
    [user, bridgeHealth.state, showToast]
  );

  useEffect(() => {
    if (activeTab !== 'settings') return;
    void getLocalVideoStorageStats().then((st) => setDeviceCacheBytes(st.totalBytes));
    if (user && bridgeHealth.state !== 'offline') {
      void runSparkStorageReq('get_storage_status');
    }
  }, [activeTab, user, bridgeHealth.state, refreshEpoch, runSparkStorageReq]);

  if (!isFirebaseConfigured) {
    return (
      <div className="center-screen">
        <div className="auth-card">
          <div className="auth-badge">LINEJUDGE</div>
          <h1>Setup Required</h1>
          <p className="muted">
            Copy <code>web/.env.example</code> to <code>web/.env</code> and add your LineJudge
            Firebase Web App config, or run <code>make test-e2e</code> with local Firebase
            Emulators.
          </p>
        </div>
      </div>
    );
  }

  if (!authReady) {
    return (
      <div className="center-screen">
        <div className="spinner-lg" />
        <p className="muted">Loading LineJudge...</p>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="center-screen">
        <div className="auth-card">
          <img src="/icon-192.png" alt="LineJudge" className="auth-app-icon" />
          <div className="auth-badge">LINEJUDGE</div>
          <h1>LineJudge</h1>
          <p className="muted">
            Automated line calling, 2D court tracking, and match analytics.
          </p>
          {authError && <div className="alert-error">{authError}</div>}
          <button
            className="btn-primary-lg"
            disabled={signingIn}
            onClick={() => handleSignIn('redirect')}
          >
            <IconGoogle size={17} />
            <span>{signingIn ? 'Redirecting to Google...' : 'Sign in with Google'}</span>
          </button>
          <button
            className="btn-link"
            disabled={signingIn}
            onClick={() => handleSignIn('popup')}
          >
            Or use popup sign-in (desktop)
          </button>
        </div>
      </div>
    );
  }

  if (accessStatus === 'checking') {
    return (
      <div className="center-screen">
        <div className="spinner-lg" />
        <p className="muted">Connecting to DGX Spark...</p>
      </div>
    );
  }

  if (accessStatus === 'denied') {
    return (
      <div className="center-screen">
        <div className="auth-card">
          <div className="auth-badge danger">ACCESS DENIED</div>
          <h1>Unauthorized Account</h1>
          <p className="muted">
            Signed in as <strong>{user.email}</strong>, which is not on the LineJudge allowlist.
          </p>
          <button className="btn-secondary-lg" onClick={() => void signOut(auth)}>
            Sign out
          </button>
        </div>
      </div>
    );
  }

  const showTennis = activeTab === 'court' || activeTab === 'score' || activeTab === 'matches';
  const isLiveCourtFullScreen = tennisRec.active && activeTab === 'court';

  return (
    <div
      className={`tesla-shell duo-shell posture-${posture} ${
        isLiveCourtFullScreen ? 'is-live-fullscreen' : ''
      }`}
      data-posture={posture}
    >
      {/* Single Minimal Native iOS Header Bar (hidden automatically during full-screen live game) */}
      {!isLiveCourtFullScreen && (
        <header className="duo-topbar">
          <button
            type="button"
            className="brand-mark"
            onClick={() => setActiveTab('court')}
          >
            <img src="/icon-192.png" alt="" className="brand-icon" />
            <span className="brand-name">LineJudge</span>
          </button>

          <div className="duo-topbar-right">
            <div className={`duo-status-badge is-${bridgeHealth.state}`}>
              <span className="status-dot" />
              <span>{bridgeHealth.state === 'online' ? 'Spark' : 'Offline'}</span>
            </div>
            <button
              type="button"
              className={`duo-icon-circle ${refreshing ? 'is-spinning' : ''}`}
              disabled={refreshing}
              aria-label="Sync with Spark"
              title="Sync with DGX Spark"
              onClick={() => void refreshFromServer(true)}
            >
              <IconRefresh size={16} />
            </button>
          </div>
        </header>
      )}

      {/* Native iOS Floating Liquid-Glass Bottom Tab Bar across ALL postures (hidden during full-screen live game or inside native iOS SwiftUI TabBar) */}
      {!isLiveCourtFullScreen && (
        <nav className="duo-nav" aria-label="Primary navigation">
        <button
          type="button"
          className={`duo-nav-btn ${activeTab === 'court' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('court')}
        >
          <span className="duo-nav-icon">
            {tennisRec.active ? <span className="rec-dot-pulse is-tab" /> : <IconJudge size={20} />}
          </span>
          <span className="duo-nav-lbl">Judge</span>
        </button>
        <button
          type="button"
          className={`duo-nav-btn ${activeTab === 'score' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('score')}
        >
          <span className="duo-nav-icon">
            <IconScore size={20} />
          </span>
          <span className="duo-nav-lbl">Score</span>
        </button>
        <button
          type="button"
          className={`duo-nav-btn ${activeTab === 'matches' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('matches')}
        >
          <span className="duo-nav-icon">
            <IconReplay size={20} />
          </span>
          <span className="duo-nav-lbl">Replay</span>
        </button>
        <button
          type="button"
          className={`duo-nav-btn ${activeTab === 'coach' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('coach')}
        >
          <span className="duo-nav-icon">
            <IconCoach size={20} />
          </span>
          <span className="duo-nav-lbl">Coach</span>
        </button>
        <button
          type="button"
          className={`duo-nav-btn ${activeTab === 'settings' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('settings')}
        >
          <span className="duo-nav-icon">
            <IconSettings size={20} />
          </span>
          <span className="duo-nav-lbl">Settings</span>
        </button>
      </nav>
      )}

      <div className="duo-main-area">
      {tennisRec.active && activeTab !== 'court' && (
        <button
          type="button"
          className="tennis-rec-return-bar"
          onClick={() => setActiveTab('court')}
        >
          <span className="rec-dot-pulse" />
          <span>
            Live Line Judging ({Math.floor(tennisRec.elapsedSec / 60)}:
            {(tennisRec.elapsedSec % 60).toString().padStart(2, '0')}) — Tap to return to Judge
          </span>
        </button>
      )}

      {/* Keep TennisCoach mounted whenever on Judge/Score/Replay or actively recording */}
      {(showTennis || tennisRec.active) && (
        <div style={{ display: showTennis ? 'block' : 'none' }}>
          <TennisCoach
            userEmail={user.email || ''}
            bridgeOnline={bridgeHealth.state !== 'offline'}
            refreshEpoch={refreshEpoch}
            forcedSubView={
              activeTab === 'matches'
                ? 'sessions'
                : activeTab === 'score'
                  ? 'score'
                  : 'record'
            }
            onSubViewChange={(v) =>
              setActiveTab(v === 'sessions' ? 'matches' : v === 'score' ? 'score' : 'court')
            }
            tennisSettings={prefs}
            onUpdateTennisSettings={updatePrefs}
            onOpenSettings={() => setActiveTab('settings')}
            onNotify={showToast}
            onOpenChat={() => setActiveTab('coach')}
            onRecordingStateChange={handleRecordingState}
          />
        </div>
      )}

      {activeTab === 'coach' && (
        <CoachChat
          userEmail={user.email || ''}
          bridgeOnline={bridgeHealth.state !== 'offline'}
          refreshEpoch={refreshEpoch}
        />
      )}

      {activeTab === 'settings' && (
        <SettingsView
          prefs={prefs}
          onUpdatePrefs={updatePrefs}
          bridgeStatus={bridgeStatus}
          bridgeOnline={bridgeHealth.state !== 'offline'}
          bridgeLabel={bridgeHealth.label}
          bridgeLastSeenLabel={formatAgo(bridgeStatus?.last_seen, nowMs)}
          storageStats={storageStats}
          deviceCacheBytes={deviceCacheBytes}
          onUpdateStoragePolicy={(patch: Partial<StoragePolicy>) =>
            void runSparkStorageReq('update_storage_policy', patch, 'Storage policy saved')
          }
          onEnforceStorageCap={() =>
            void runSparkStorageReq('enforce_storage_cap', {}, 'Storage cap enforced')
          }
          onBuildProxies={() => {
            showToast('info', 'Building missing 720p proxies on Spark…');
            void runSparkStorageReq('transcode_archive_proxy', { all_missing: true }, 'Model/replay proxies updated');
          }}
          onHarvestTraining={() => {
            showToast('info', 'Harvesting training dataset on Spark…');
            void runSparkStorageReq('harvest_training_data', { all: true }, 'Training dataset harvested');
          }}
          onExportManifest={() => void runSparkStorageReq('export_training_manifest')}
          userEmail={user.email || ''}
          refreshing={refreshing}
          onForceSync={() => void refreshFromServer(true)}
          onSignOut={() => void signOut(auth)}
          onNotify={showToast}
        />
      )}
      </div>

      {toast && (
        <div className={`toast toast-${toast.kind}`} role="status">
          {toast.text}
        </div>
      )}
    </div>
  );
}
