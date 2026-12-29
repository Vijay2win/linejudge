/**
 * Main-thread client for the on-device YOLOv8n person detector worker.
 * Single in-flight frame, clean drops when busy (never backs up TrackNet).
 */

export interface PersonBox {
  x1: number; // 0..1000
  y1: number;
  x2: number;
  y2: number;
  conf: number;
  overhead?: boolean;          // wrist above nose/head or well above shoulder (serve trophy / smash)
  wristsBelowWaist?: boolean;  // visible wrists below hip line (pre-serve dribble / underarm pass)
  bentOver?: boolean;          // picking ball off court / crouching
  minWristY?: number;          // 0..1000
  headY?: number;              // 0..1000
  hipY?: number;               // 0..1000
  poseConf?: number;           // 0..1 fraction of key upper-body joints confident
}

const S = 640;
const PAD_Y = (S - 360) / 2;

export class PersonDetectorClient {
  private worker: Worker | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private ready = false;
  private failed = false;
  private inFlight = false;
  private seq = 0;
  private pendingNowMs = 0;
  private lastInferMs = 0;
  private onResult: ((persons: PersonBox[], nowMs: number, inferMs: number) => void) | null = null;

  start(onResult: (persons: PersonBox[], nowMs: number, inferMs: number) => void): void {
    this.onResult = onResult;
    if (this.worker) return;
    try {
      const w = new Worker(new URL('./person.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev: MessageEvent) => {
        const msg = ev.data;
        if (!msg || typeof msg !== 'object') return;
        if (msg.type === 'ready') {
          this.ready = true;
          console.log(`[Person] ready backend=${msg.backend} loadMs=${msg.loadMs}`);
        } else if (msg.type === 'result') {
          this.inFlight = false;
          this.lastInferMs = Number(msg.inferMs || 0);
          this.onResult?.((msg.persons as PersonBox[]) || [], this.pendingNowMs || Date.now(), this.lastInferMs);
        } else if (msg.type === 'error') {
          this.inFlight = false;
          if (!this.ready) this.failed = true;
          console.warn('[Person] error:', msg.message);
        }
      };
      w.onerror = () => {
        this.inFlight = false;
        this.failed = true;
      };
      this.worker = w;
      w.postMessage({ type: 'init' });
    } catch {
      this.failed = true;
    }
  }

  isReady(): boolean {
    return this.ready && !this.failed;
  }

  isBusy(): boolean {
    return this.inFlight;
  }

  getLastInferMs(): number {
    return this.lastInferMs;
  }

  submitVideoFrame(video: HTMLVideoElement, nowMs: number): boolean {
    if (!this.worker || !this.ready || this.failed || this.inFlight) return false;
    if (video.videoWidth < 32 || video.readyState < 2) return false;
    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
      this.canvas.width = S;
      this.canvas.height = S;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.ctx) return false;
    try {
      this.ctx.fillStyle = 'rgb(114,114,114)';
      this.ctx.fillRect(0, 0, S, S);
      // Letterbox preserving aspect ratio inside the 640x360 band
      const ar = video.videoWidth / video.videoHeight;
      let dw = S;
      let dh = S / ar;
      if (dh > 360) {
        dh = 360;
        dw = 360 * ar;
      }
      // Worker assumes a 16:9 band; non-16:9 sources are stretched to the band for coordinate simplicity
      this.ctx.drawImage(video, 0, PAD_Y, S, 360);
      void dw;
      const img = this.ctx.getImageData(0, 0, S, S);
      this.inFlight = true;
      this.seq += 1;
      this.pendingNowMs = nowMs;
      this.worker.postMessage({ type: 'frame', seq: this.seq, rgbaBuffer: img.data.buffer }, [img.data.buffer]);
      return true;
    } catch {
      return false;
    }
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.ready = false;
    this.inFlight = false;
    this.canvas = null;
    this.ctx = null;
  }
}
