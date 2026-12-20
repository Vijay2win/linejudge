/**
 * High-Volume Outdoor Court Umpire Audio Engine for LineJudge.
 *
 * Built to project loudly across a full 78ft outdoor tennis court so players
 * immediately hear "OUT!" or "FAULT!" and stop playing:
 * - Unlocks BOTH Web Audio API AND iOS/Safari SpeechSynthesis inside the Start click gesture.
 * - Fires an instant (<10ms) high-cut outdoor umpire horn/whistle double-blast through a
 *   Web Audio DynamicsCompressor limiter at full speaker gain.
 * - Shouts an authoritative, high-projection "OUT! ... OUT!" or "FAULT! ... FAULT!" via
 *   native iOS AVSpeechSynthesizer (plays even when mute switch is ON) or Web SpeechSynthesis.
 */

import { nativeHaptic, nativeSpeak } from './nativeBridge';
import type { TennisLineCall } from './types';

let sharedAudioCtx: AudioContext | null = null;
let cachedVoice: SpeechSynthesisVoice | null = null;
let speechUnlocked = false;

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctx) return null;
  if (!sharedAudioCtx) {
    sharedAudioCtx = new Ctx();
  }
  return sharedAudioCtx;
}

function pickBestEnglishVoice(): SpeechSynthesisVoice | null {
  if (cachedVoice) return cachedVoice;
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  if (voices.length === 0) return null;
  const preferred =
    voices.find(
      (v) =>
        /en[-_]US/i.test(v.lang) &&
        /(aaron|alex|daniel|samantha|google us english)/i.test(v.name)
    ) ||
    voices.find((v) => /en[-_]GB/i.test(v.lang) && /(daniel|arthur|serena)/i.test(v.name)) ||
    voices.find((v) => /^en[-_]/i.test(v.lang)) ||
    voices[0];
  cachedVoice = preferred || null;
  return cachedVoice;
}

/**
 * Must be called inside a user tap handler (Start Judging / Connect Stream / Test Call)
 * so iOS Safari and desktop Chrome unlock BOTH Web Audio and SpeechSynthesis for async auto calls.
 */
export function unlockUmpireAudio(): void {
  try {
    const ctx = getAudioContext();
    if (ctx) {
      if (ctx.state === 'suspended') {
        void ctx.resume().catch(() => {});
      }
      const buf = ctx.createBuffer(1, 1, 22050);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.start(0);
    }
  } catch {
    // non-fatal
  }

  try {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      pickBestEnglishVoice();
      // iOS Safari requires at least one speechSynthesis.speak() call inside a user gesture
      // before async speech callbacks (like auto line calls 30s later) are allowed to play!
      if (!speechUnlocked) {
        speechUnlocked = true;
        const primer = new SpeechSynthesisUtterance(' ');
        primer.volume = 0;
        primer.rate = 2;
        window.speechSynthesis.speak(primer);
      }
    }
  } catch {
    // non-fatal
  }
}

/**
 * Loud, high-projection outdoor electronic umpire horn/whistle alert (<10ms latency)
 * engineered to cut through wind & outdoor court noise so players stop immediately.
 * NOTE: Real tennis umpire rule — NEVER beep or shout for IN balls!
 */
export function playCourtAlertTone(kind: 'FAULT' | 'OUT' | 'NET' | 'IN'): void {
  if (kind === 'IN') return; // Silent on IN!
  const ctx = getAudioContext();
  if (!ctx) return;
  try {
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }
    const now = ctx.currentTime + 0.01;
    // Brickwall dynamics compressor maximizes perceived speaker loudness without harsh clipping
    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.setValueAtTime(-18, now);
    compressor.knee.setValueAtTime(4, now);
    compressor.ratio.setValueAtTime(16, now);
    compressor.attack.setValueAtTime(0.001, now);
    compressor.release.setValueAtTime(0.06, now);

    const masterGain = ctx.createGain();
    masterGain.gain.setValueAtTime(1.35, now);
    compressor.connect(masterGain);
    masterGain.connect(ctx.destination);

    const scheduleBlast = (
      startOffset: number,
      duration: number,
      freqA: number,
      freqB: number,
      peakGain: number,
      waveA: OscillatorType = 'sawtooth',
      waveB: OscillatorType = 'square'
    ) => {
      const t0 = now + startOffset;
      const t1 = t0 + duration;
      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.001, t0);
      gain.gain.linearRampToValueAtTime(peakGain, t0 + 0.008);
      gain.gain.setValueAtTime(peakGain, Math.max(t0 + 0.02, t1 - 0.02));
      gain.gain.exponentialRampToValueAtTime(0.001, t1);
      gain.connect(compressor);

      const osc1 = ctx.createOscillator();
      osc1.type = waveA;
      osc1.frequency.setValueAtTime(freqA, t0);
      osc1.connect(gain);

      const osc2 = ctx.createOscillator();
      osc2.type = waveB;
      osc2.frequency.setValueAtTime(freqB, t0);
      osc2.connect(gain);

      osc1.start(t0);
      osc2.start(t0);
      osc1.stop(t1 + 0.02);
      osc2.stop(t1 + 0.02);
    };

    if (kind === 'FAULT') {
      // Piercing 3-pulse FAULT horn blast (cuts across full court outdoors)
      scheduleBlast(0.0, 0.14, 1174.6, 2349.3, 1.0);
      scheduleBlast(0.17, 0.14, 987.8, 1975.5, 1.0);
      scheduleBlast(0.34, 0.24, 880.0, 1760.0, 1.0);
    } else if (kind === 'NET') {
      // Crisp 2-tone electronic NET / LET cord chime-alert
      scheduleBlast(0.0, 0.13, 1480.0, 2960.0, 0.95);
      scheduleBlast(0.16, 0.22, 1174.6, 2349.3, 0.95);
    } else if (kind === 'OUT') {
      // Piercing 2-pulse electronic OUT blast (high outdoor cut, Hawk-Eye Live style)
      scheduleBlast(0.0, 0.16, 1318.5, 2637.0, 1.0);
      scheduleBlast(0.19, 0.28, 1046.5, 2093.0, 1.0);
    }
  } catch {
    // ignore Web Audio restrictions
  }
}

export function getCallLabel(
  call: Pick<TennisLineCall, 'verdict' | 'is_fault' | 'is_net' | 'call_label' | 'shot_type' | 'line_name'>
): 'FAULT' | 'OUT' | 'NET' | 'IN' | 'UNCLEAR' {
  const explicit = (call.call_label || '').toUpperCase();
  const v = (call.verdict || '').toUpperCase();
  const line = (call.line_name || '').toLowerCase();
  const shot = (call.shot_type || '').toLowerCase();
  if (explicit === 'NET' || explicit === 'LET' || v === 'LET' || v === 'NET' || call.is_net) {
    return 'NET';
  }
  // Net hit is ALWAYS a FAULT/foul — NEVER "OUT"!
  if (explicit === 'FAULT' || v === 'FAULT' || line === 'net') {
    return 'FAULT';
  }
  if (v === 'OUT') {
    if (call.is_fault || shot === 'serve' || line.includes('service')) {
      return 'FAULT';
    }
    return 'OUT';
  }
  if (v === 'IN') return 'IN';
  return 'UNCLEAR';
}

export function isFaultOrOut(
  call: Pick<TennisLineCall, 'verdict' | 'is_fault' | 'is_net' | 'call_label'>
): boolean {
  const v = (call.verdict || '').toUpperCase();
  const lbl = (call.call_label || '').toUpperCase();
  return (
    v === 'OUT' ||
    v === 'FAULT' ||
    v === 'LET' ||
    v === 'NET' ||
    lbl === 'OUT' ||
    lbl === 'FAULT' ||
    lbl === 'NET' ||
    Boolean(call.is_fault) ||
    Boolean(call.is_net)
  );
}

/**
 * Screams "OUT!", "FAULT!", or "NET! LET!" loudly with an instant outdoor horn blast
 * so players on BOTH sides of the court hear immediately and stop playing.
 * Completely SILENT on "IN" balls (real tennis umpire rules).
 */
export function announceUmpireCall(params: {
  label: 'FAULT' | 'OUT' | 'NET' | 'IN';
  lineName?: string;
  courtSide?: string;
  margin?: string;
  enabled?: boolean;
  includeStopPlayRepeat?: boolean;
}): void {
  const { label, lineName, courtSide, margin, enabled = true, includeStopPlayRepeat = true } = params;
  // Real tennis rule: NEVER call "IN" aloud — only announce OUT, FAULT, and NET/LET!
  if (!enabled || label === 'IN') return;

  // 1. Immediate maximum-loudness outdoor horn/whistle alert (<10ms) + strong haptics
  playCourtAlertTone(label);
  nativeHaptic('error');
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      navigator.vibrate(label === 'NET' ? [120, 60, 180] : [160, 60, 160, 60, 240]);
    }
  } catch {
    // ignore
  }

  // 2. Crisp projected umpire shout
  let detail = '';
  const cleanLine = (lineName || '').replace(/_/g, ' ').trim();
  const cleanSide =
    courtSide && (courtSide === 'near' || courtSide === 'far') ? courtSide : '';
  const lowMargin = (margin || '').toLowerCase();
  if (cleanLine === 'net') detail = 'net';
  else if (lowMargin.includes('long')) detail = cleanSide ? `${cleanSide} long` : 'long';
  else if (lowMargin.includes('wide')) detail = cleanSide ? `${cleanSide} wide` : 'wide';
  else if (cleanLine && cleanLine !== 'unknown') {
    detail = cleanSide ? `${cleanSide} ${cleanLine}` : cleanLine;
  }

  let phrase: string;
  if (label === 'NET') {
    phrase = includeStopPlayRepeat ? 'NET! LET! SERVE AGAIN!' : 'NET! LET!';
  } else if (label === 'FAULT') {
    if (detail === 'net') {
      phrase = includeStopPlayRepeat ? 'FAULT! NET! FAULT!' : 'FAULT! NET!';
    } else {
      phrase = includeStopPlayRepeat
        ? detail
          ? `FAULT! FAULT! ${detail}!`
          : 'FAULT! FAULT!'
        : detail
          ? `FAULT! ${detail}!`
          : 'FAULT!';
    }
  } else {
    phrase = includeStopPlayRepeat
      ? detail
        ? `OUT! OUT! ${detail}!`
        : 'OUT! OUT!'
      : detail
        ? `OUT! ${detail}!`
        : 'OUT!';
  }

  // Native iOS AVSpeechSynthesizer plays at 100% loudspeaker volume even if hardware mute switch is ON
  if (nativeSpeak(phrase)) {
    return;
  }

  // Web SpeechSynthesis at maximum volume & emphatic umpire pitch/cadence
  try {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(phrase);
    const voice = pickBestEnglishVoice();
    if (voice) utter.voice = voice;
    utter.lang = 'en-US';
    utter.volume = 1.0;
    utter.rate = 0.92;
    utter.pitch = 1.12;
    window.setTimeout(() => {
      try {
        window.speechSynthesis.speak(utter);
      } catch {
        // ignore
      }
    }, 220);
  } catch {
    // ignore speech synthesis restrictions
  }
}
