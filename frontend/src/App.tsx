/**
 * App.tsx — Root application with React Router v6 routing.
 *
 * Route map (docs/08_APP_FLOW.docx §3 / docs/09_UIUX_BRIEF.docx §2.1):
 *
 *   /                              → redirect to /zones
 *   /zones                         → ZonesPage (Zone Overview Dashboard)
 *   /zones/:zoneId                 → ZoneDetailPage (Zone Detail / Live State)
 *   /zones/:zoneId/prediction      → PredictionPage (24h Prediction)
 *   /zones/:zoneId/decision        → DecisionTracePage (Decision Trace)
 *   /zones/:zoneId/history         → HistoryPage (History & Trends)
 *   /engineering                   → EngineeringPage (Engineering Mode)
 *
 * Rules (AGENTS.md §11):
 *   - AppShell wraps every route.
 *   - No agronomic equations in the browser.
 *   - All routes consume backend API via api.ts.
 */

import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AppShell } from './AppShell';
import { ZonesPage } from './pages/ZonesPage';
import { ZoneDetailPage } from './pages/ZoneDetailPage';
import { PredictionPage } from './pages/PredictionPage';
import { DecisionTracePage } from './pages/DecisionTracePage';
import { HistoryPage } from './pages/HistoryPage';
import { EngineeringPage } from './pages/EngineeringPage';

function App() {
  return (
    <BrowserRouter>
      <AppShell>
        <Routes>
          {/* Default: redirect root to /zones */}
          <Route path="/" element={<Navigate to="/zones" replace />} />

          {/* Zone Overview Dashboard — P0 */}
          <Route path="/zones" element={<ZonesPage />} />

          {/* Zone Detail — P0 */}
          <Route path="/zones/:zoneId" element={<ZoneDetailPage />} />

          {/* 24h Prediction — P0 */}
          <Route path="/zones/:zoneId/prediction" element={<PredictionPage />} />

          {/* Decision Trace — P0 */}
          <Route path="/zones/:zoneId/decision" element={<DecisionTracePage />} />

          {/* History & Trends — P1 */}
          <Route path="/zones/:zoneId/history" element={<HistoryPage />} />

          {/* Engineering Mode — P1 (operator only) */}
          <Route path="/engineering" element={<EngineeringPage />} />

          {/* Catch-all: redirect unknown paths to /zones */}
          <Route path="*" element={<Navigate to="/zones" replace />} />
        </Routes>
      </AppShell>
    </BrowserRouter>
  );
}

export default App;
