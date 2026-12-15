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
  type NativePushToken,
} from './nativeBridge';
import CoachChat from './CoachChat';
import SettingsView from './SettingsView';
import TennisCoach from './TennisCoach';
import {
  loadTennisPrefs,
  saveTennisPrefs,
  type TennisPreferences,
} from './settingsStore';
import type { BridgeStatus } from './types';

const STALE_THRESHOLD_MS = 120_000;

type ActiveTab = 'court' | 'matches' | 'coach' | 'settings';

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
  const [prefs, setPrefs] = useState<TennisPreferences>(() => loadTennisPrefs());
  const [bridgeStatus, setBridgeStatus] = useState<BridgeStatus | null>(null);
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
    if (isNativeIOS()) {
      document.body.classList.add('is-ios-app');
    }
    return () => document.body.classList.remove('is-ios-app');
  }, []);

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
      if (clean === 'court' || clean === 'matches' || clean === 'coach' || clean === 'settings') {
        setActiveTab(clean);
      } else if (clean === 'tennis') {
        setActiveTab('court');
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
    return { state: 'online' as const, label: 'Spark Online' };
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
          <div className="auth-badge">LINEJUDGE</div>
          <h1>🎾 LineJudge</h1>
          <p className="muted">
            Local DGX Spark AI line calling, giant IN/OUT court display, and SwingVision match
            analysis.
          </p>
          {authError && <div className="alert-error">{authError}</div>}
          <button
            className="btn-primary-lg"
            disabled={signingIn}
            onClick={() => handleSignIn('redirect')}
          >
            {signingIn ? 'Redirecting to Google...' : 'Sign in with Google'}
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

  const showTennis = activeTab === 'court' || activeTab === 'matches';

  return (
    <div className="tesla-shell">
      <header className="tesla-bar">
        <div className="tesla-bar-left">
          <div className={`status-pill status-${bridgeHealth.state}`}>
            <span className="status-dot" />
            <span>{bridgeHealth.label}</span>
          </div>
        </div>

        <nav className="tesla-tabs" aria-label="Views">
          <button
            type="button"
            className={`tesla-tab ${activeTab === 'court' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('court')}
          >
            <span className="tab-mob-icon" aria-hidden="true">
              {tennisRec.active ? <span className="rec-dot-pulse is-tab" /> : '🎾'}
            </span>
            {tennisRec.active && <span className="rec-dot-pulse is-tab tab-desk-rec" />}
            <span className="tab-label">Court</span>
          </button>
          <button
            type="button"
            className={`tesla-tab ${activeTab === 'matches' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('matches')}
          >
            <span className="tab-mob-icon" aria-hidden="true">📊</span>
            <span className="tab-label">Matches</span>
          </button>
          <button
            type="button"
            className={`tesla-tab ${activeTab === 'coach' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('coach')}
          >
            <span className="tab-mob-icon" aria-hidden="true">💬</span>
            <span className="tab-label">Coach</span>
          </button>
          <button
            type="button"
            className={`tesla-tab ${activeTab === 'settings' ? 'is-active' : ''}`}
            onClick={() => setActiveTab('settings')}
          >
            <span className="tab-mob-icon" aria-hidden="true">⚙️</span>
            <span className="tab-label">Settings</span>
          </button>
        </nav>

        <div className="tesla-bar-right">
          <button
            type="button"
            className="btn-ghost"
            disabled={refreshing}
            onClick={() => void refreshFromServer(true)}
          >
            {refreshing ? 'Syncing...' : '↻ Sync'}
          </button>
        </div>
      </header>

      {tennisRec.active && activeTab !== 'court' && (
        <button
          type="button"
          className="tennis-rec-return-bar"
          onClick={() => setActiveTab('court')}
        >
          <span className="rec-dot-pulse" />
          <span>
            Recording Court ({Math.floor(tennisRec.elapsedSec / 60)}:
            {(tennisRec.elapsedSec % 60).toString().padStart(2, '0')}) — Tap to return
          </span>
        </button>
      )}

      {/* Keep TennisCoach mounted whenever on Court/Matches or actively recording */}
      {(showTennis || tennisRec.active) && (
        <div style={{ display: showTennis ? 'block' : 'none' }}>
          <TennisCoach
            userEmail={user.email || ''}
            bridgeOnline={bridgeHealth.state !== 'offline'}
            refreshEpoch={refreshEpoch}
            forcedSubView={activeTab === 'matches' ? 'sessions' : 'record'}
            onSubViewChange={(v) => setActiveTab(v === 'sessions' ? 'matches' : 'court')}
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
          userEmail={user.email || ''}
          refreshing={refreshing}
          onForceSync={() => void refreshFromServer(true)}
          onSignOut={() => void signOut(auth)}
          onNotify={showToast}
        />
      )}

      {toast && (
        <div className={`toast toast-${toast.kind}`} role="status">
          {toast.text}
        </div>
      )}
    </div>
  );
}
