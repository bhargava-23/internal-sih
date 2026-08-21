/**
 * useApi — generic polling hook.
 * Polls a backend endpoint every `intervalMs` and returns {data, loading, error, refresh}.
 * Never recomputes agronomic values — just fetches and stores backend output.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

interface ApiState<T> {
  data: T | null;
  loading: boolean;
  error: string | null;
}

export function useApi<T>(
  fetcher: () => Promise<T>,
  intervalMs = 3000,
): ApiState<T> & { refresh: () => void } {
  const [state, setState] = useState<ApiState<T>>({ data: null, loading: true, error: null });
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const mountedRef = useRef(true);

  const load = useCallback(async () => {
    try {
      const data = await fetcher();
      if (mountedRef.current) setState({ data, loading: false, error: null });
    } catch (e) {
      if (mountedRef.current)
        setState(s => ({ ...s, loading: false, error: (e as Error).message }));
    }
  }, [fetcher]);

  useEffect(() => {
    mountedRef.current = true;
    void load();
    if (intervalMs > 0) {
      timerRef.current = setInterval(() => { void load(); }, intervalMs);
    }
    return () => {
      mountedRef.current = false;
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [load, intervalMs]);

  return { ...state, refresh: load };
}

/**
 * useWebSocket — connects to the /ws/v1/events endpoint.
 * Returns the latest event received from the backend EventBus.
 */
export function useWebSocket() {
  const [lastEvent, setLastEvent] = useState<Record<string, unknown> | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${protocol}://${window.location.host}/ws/v1/events`);

    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onerror = () => setConnected(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data as string) as Record<string, unknown>;
        if (msg.type !== 'heartbeat') setLastEvent(msg);
      } catch { /* ignore malformed */ }
    };

    return () => ws.close();
  }, []);

  return { lastEvent, connected };
}
