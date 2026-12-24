/**
 * Persistent IndexedDB store for locally recorded Live Camera & Shared Link match videos.
 * Uploaded video files are intentionally NEVER stored here.
 */

const DB_NAME = 'linejudge_match_videos';
const DB_VERSION = 1;
const STORE_NAME = 'videos';
const MAX_STORED = 10;

interface StoredVideoRecord {
  sessionId: string;
  blob: Blob;
  source: string;
  savedAt: number;
  sizeBytes: number;
}

function openVideoDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'sessionId' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function listAllMeta(db: IDBDatabase): Promise<Array<{ sessionId: string; savedAt: number }>> {
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const rows = (req.result || []) as StoredVideoRecord[];
        resolve(
          rows
            .map((r) => ({ sessionId: r.sessionId, savedAt: Number(r.savedAt || 0) }))
            .sort((a, b) => a.savedAt - b.savedAt)
        );
      };
      req.onerror = () => resolve([]);
    } catch {
      resolve([]);
    }
  });
}

async function pruneOldest(db: IDBDatabase, keepCount: number): Promise<void> {
  const metas = await listAllMeta(db);
  if (metas.length <= keepCount) return;
  const drop = metas.slice(0, metas.length - keepCount);
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      for (const item of drop) {
        store.delete(item.sessionId);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

function putRecord(db: IDBDatabase, rec: StoredVideoRecord): Promise<'ok' | 'quota' | 'error'> {
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const req = tx.objectStore(STORE_NAME).put(rec);
      req.onsuccess = () => resolve('ok');
      req.onerror = () => {
        const name = req.error?.name || '';
        resolve(name === 'QuotaExceededError' ? 'quota' : 'error');
      };
      tx.onerror = () => {
        const name = tx.error?.name || '';
        resolve(name === 'QuotaExceededError' ? 'quota' : 'error');
      };
    } catch {
      resolve('error');
    }
  });
}

export async function saveMatchVideo(
  sessionId: string,
  blob: Blob,
  source = 'live_record'
): Promise<boolean> {
  if (!sessionId || !blob || blob.size === 0) return false;
  const db = await openVideoDb();
  if (!db) return false;
  try {
    const rec: StoredVideoRecord = {
      sessionId,
      blob,
      source,
      savedAt: Date.now(),
      sizeBytes: blob.size,
    };
    let status = await putRecord(db, rec);
    if (status === 'quota') {
      const metas = await listAllMeta(db);
      await pruneOldest(db, Math.floor(metas.length / 2));
      status = await putRecord(db, rec);
    }
    if (status === 'ok') {
      await pruneOldest(db, MAX_STORED);
      return true;
    }
    return false;
  } finally {
    db.close();
  }
}

export async function loadMatchVideo(sessionId: string): Promise<Blob | null> {
  if (!sessionId) return null;
  const db = await openVideoDb();
  if (!db) return null;
  try {
    return await new Promise<Blob | null>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const req = tx.objectStore(STORE_NAME).get(sessionId);
        req.onsuccess = () => {
          const rec = req.result as StoredVideoRecord | undefined;
          resolve(rec?.blob instanceof Blob ? rec.blob : null);
        };
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  } finally {
    db.close();
  }
}

export async function deleteMatchVideo(sessionId: string): Promise<void> {
  if (!sessionId) return;
  const db = await openVideoDb();
  if (!db) return;
  try {
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).delete(sessionId);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch {
        resolve();
      }
    });
  } finally {
    db.close();
  }
}

export async function listStoredMatchVideoIds(): Promise<string[]> {
  const db = await openVideoDb();
  if (!db) return [];
  try {
    const metas = await listAllMeta(db);
    return metas.reverse().map((m) => m.sessionId);
  } finally {
    db.close();
  }
}
