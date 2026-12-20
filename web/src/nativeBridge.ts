/**
 * Native iOS Bridge for LineJudge iPhone app (`ios/LineJudge/`).
 */

export type HapticStyle = 'light' | 'medium' | 'heavy' | 'success' | 'warning' | 'error';

export interface NativePushToken {
  token: string;
  environment: 'sandbox' | 'production';
  deviceName: string;
}

interface LineJudgeNativeGlobal {
  platform: 'ios';
  version?: string;
}

declare global {
  interface Window {
    LineJudgeNative?: LineJudgeNativeGlobal;
    __lineJudgePushToken?: NativePushToken;
    webkit?: {
      messageHandlers?: {
        lineJudge?: {
          postMessage: (payload: Record<string, unknown>) => void;
        };
      };
    };
    __lineJudgeAuthResolve?: (tokens: { idToken: string; accessToken?: string }) => void;
    __lineJudgeAuthReject?: (message: string) => void;
    __lineJudgeSaveResolve?: (ok: boolean) => void;
  }
}

export function isNativeIOS(): boolean {
  return (
    typeof window !== 'undefined' &&
    Boolean(window.LineJudgeNative?.platform === 'ios') &&
    Boolean(window.webkit?.messageHandlers?.lineJudge)
  );
}

function postNative(payload: Record<string, unknown>): boolean {
  if (!isNativeIOS()) return false;
  try {
    window.webkit?.messageHandlers?.lineJudge?.postMessage(payload);
    return true;
  } catch {
    return false;
  }
}

export function getNativePushToken(): NativePushToken | null {
  if (typeof window === 'undefined') return null;
  const tok = window.__lineJudgePushToken;
  if (tok && typeof tok.token === 'string' && tok.token.length >= 32) {
    return tok;
  }
  return null;
}

export function nativeHaptic(style: HapticStyle = 'light'): void {
  postNative({ type: 'haptic', style });
}

export function nativeKeepAwake(enabled: boolean): void {
  postNative({ type: 'keepAwake', enabled });
}

export function nativeSyncUiState(params: {
  tab: string;
  fullScreenLive: boolean;
  recording: boolean;
  authenticated: boolean;
}): void {
  postNative({
    type: 'uiState',
    tab: params.tab,
    fullScreenLive: params.fullScreenLive,
    recording: params.recording,
    authenticated: params.authenticated,
  });
}

export function nativeSpeak(text: string): boolean {
  return postNative({ type: 'speak', text });
}

export function nativeNotify(params: {
  id?: string;
  title: string;
  body: string;
  tab?: string;
}): boolean {
  return postNative({
    type: 'notify',
    id: params.id ?? '',
    title: params.title,
    body: params.body,
    tab: params.tab ?? 'matches',
  });
}

export function nativeGoogleSignIn(): Promise<{ idToken: string; accessToken?: string }> {
  return new Promise((resolve, reject) => {
    if (!isNativeIOS()) {
      reject(new Error('Native iOS bridge unavailable'));
      return;
    }
    const timer = window.setTimeout(() => {
      delete window.__lineJudgeAuthResolve;
      delete window.__lineJudgeAuthReject;
      reject(new Error('Google Sign-In timed out'));
    }, 120_000);

    window.__lineJudgeAuthResolve = (tokens) => {
      window.clearTimeout(timer);
      delete window.__lineJudgeAuthResolve;
      delete window.__lineJudgeAuthReject;
      resolve(tokens);
    };
    window.__lineJudgeAuthReject = (msg) => {
      window.clearTimeout(timer);
      delete window.__lineJudgeAuthResolve;
      delete window.__lineJudgeAuthReject;
      reject(new Error(msg || 'Google Sign-In cancelled'));
    };

    postNative({ type: 'googleSignIn' });
  });
}

export async function nativeSaveVideoBlob(blob: Blob, filename: string): Promise<boolean> {
  if (!isNativeIOS()) return false;
  const base64 = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const res = typeof reader.result === 'string' ? reader.result : '';
      const idx = res.indexOf(',');
      resolve(idx >= 0 ? res.slice(idx + 1) : res);
    };
    reader.onerror = () => reject(new Error('Failed to read recorded video'));
    reader.readAsDataURL(blob);
  });

  return new Promise<boolean>((resolve) => {
    const timer = window.setTimeout(() => {
      delete window.__lineJudgeSaveResolve;
      resolve(false);
    }, 30_000);
    window.__lineJudgeSaveResolve = (ok) => {
      window.clearTimeout(timer);
      delete window.__lineJudgeSaveResolve;
      resolve(Boolean(ok));
    };
    postNative({ type: 'saveVideo', base64, filename });
  });
}
