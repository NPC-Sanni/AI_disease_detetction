import { useState } from 'react';

const fmt = n => Number(n || 0).toLocaleString();
const risk = s => String(s || '').toLowerCase() === 'critical' ? 'critical' : String(s || '').toLowerCase() === 'alert' ? 'alert' : 'normal';
const monthFmt = s => !s ? '—' : new Intl.DateTimeFormat('en', { month: 'short', year: 'numeric' }).format(new Date(`${String(s).slice(0, 10)}T00:00:00`));

function Badge({ children, kind = '' }) {
  return <span className={`badge ${kind}`}>{children || 'Unknown'}</span>;
}

export default function DataIngestion({ apiBase, onModelsUpdated, say }) {
  const [file, setFile] = useState(null);
  const [csvPreviewName, setCsvPreviewName] = useState('');
  const [csvContent, setCsvContent] = useState('');
  const [mode, setMode] = useState('auto');
  const [diseaseHint, setDiseaseHint] = useState('Auto');
  const [horizon, setHorizon] = useState(6);
  const [applyToDashboard, setApplyToDashboard] = useState(true);
  const [mergeWithLocal, setMergeWithLocal] = useState(false);

  const [csvBusy, setCsvBusy] = useState(false);
  const [syncBusy, setSyncBusy] = useState(false);
  const [resetBusy, setResetBusy] = useState(false);

  const [csvResult, setCsvResult] = useState(null);
  const [syncResult, setSyncResult] = useState(null);
  const [errMsg, setErrMsg] = useState('');

  async function apiCall(path, options = {}) {
    const response = await fetch(`${apiBase}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...options.headers }
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
    return data;
  }

  async function handleFileSelect(event) {
    const picked = event.target.files?.[0];
    if (!picked) return;
    setErrMsg('');
    setFile(picked);
    setCsvPreviewName(picked.name);
    const text = await picked.text();
    setCsvContent(text);
  }

  async function handleCsvEvaluate(event) {
    event.preventDefault();
    if (!csvContent.trim()) {
      setErrMsg('Select a CSV file before running evaluation.');
      return;
    }
    setErrMsg('');
    setCsvBusy(true);
    try {
      const data = await apiCall('/api/v1/ingest/csv', {
        method: 'POST',
        body: JSON.stringify({
          filename: csvPreviewName || file?.name || 'hospital_upload.csv',
          csv_content: csvContent,
          mode,
          disease_hint: diseaseHint,
          horizon: Number(horizon),
          apply_to_dashboard: applyToDashboard
        })
      });
      setCsvResult(data);
      say('CSV evaluated across ML pipeline');
      if (applyToDashboard && data.mode !== 'clinical') {
        onModelsUpdated?.();
      } else if (applyToDashboard && data.mode === 'clinical' && Object.keys(data.surveillance_forecasts || {}).length > 0) {
        onModelsUpdated?.();
      }
    } catch (e) {
      setErrMsg(e.message);
    } finally {
      setCsvBusy(false);
    }
  }

  async function handleDownloadSample(which) {
    setErrMsg('');
    try {
      const data = await apiCall('/api/v1/ingest/sample-templates');
      const tpl = which === 'clinical' ? data.clinical_template : data.surveillance_template;
      const blob = new Blob([tpl.content], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = tpl.filename;
      a.click();
      URL.revokeObjectURL(url);
      say(`Downloaded ${tpl.filename}`);
    } catch (e) {
      setErrMsg(e.message);
    }
  }

  async function handleOpenDengueSync() {
    setErrMsg('');
    setSyncBusy(true);
    try {
      const data = await apiCall('/api/v1/sync/opendengue', {
        method: 'POST',
        body: JSON.stringify({
          horizon: Number(horizon),
          apply_to_dashboard: true,
          merge_with_local: mergeWithLocal
        })
      });
      setSyncResult(data);
      say(`Synced OpenDengue Pakistan (${data.sync_status})`);
      onModelsUpdated?.();
    } catch (e) {
      setErrMsg(e.message);
    } finally {
      setSyncBusy(false);
    }
  }

  async function handleResetBaseline() {
    setErrMsg('');
    setResetBusy(true);
    try {
      await apiCall('/api/v1/surveillance/reset', { method: 'POST' });
      setCsvResult(null);
      setSyncResult(null);
      say('Restored pre-trained baseline models');
      onModelsUpdated?.();
    } catch (e) {
      setErrMsg(e.message);
    } finally {
      setResetBusy(false);
    }
  }

  const tsEntries = csvResult?.results ? Object.entries(csvResult.results) : [];

  return (
    <section className="page active">
      <div className="heading">
        <div>
          <div className="eyebrow">Hospital Batch Ingestion & Global Surveillance</div>
          <h1>Data Upload & External Sync</h1>
          <p>
            Evaluate unseen hospital CSV datasets across Identification, Anomaly Detection, and Forecasting, or pull live Pakistan Dengue records from OpenDengue & WHO Global Observatory.
          </p>
        </div>
        <button className="btn" onClick={handleResetBaseline} disabled={resetBusy}>
          {resetBusy ? 'Resetting…' : '↺ Reset Baseline Models'}
        </button>
      </div>

      {errMsg && <div className="error show">{errMsg}</div>}

      <div className="grid">
        {/* Left Panel: Batch CSV Upload */}
        <article className="card panel">
          <div className="panel-head">
            <div>
              <h2>Hospital CSV Batch Evaluation</h2>
              <p>Supports Clinical Patient records (Random Forest) & Monthly Surveillance counts (Holt-Winters / SARIMA)</p>
            </div>
          </div>

          <div className="sample-btn-row">
            <button type="button" className="btn small" onClick={() => handleDownloadSample('clinical')}>
              ↓ Clinical Patient Sample CSV
            </button>
            <button type="button" className="btn small" onClick={() => handleDownloadSample('surveillance')}>
              ↓ Monthly Surveillance Sample CSV
            </button>
          </div>

          <form onSubmit={handleCsvEvaluate} className="ingest-form">
            <label className="csv-dropzone">
              <input type="file" accept=".csv,text/csv" onChange={handleFileSelect} />
              <strong>{csvPreviewName || 'Click to choose a hospital .csv file'}</strong>
              <small>
                {csvContent
                  ? `${csvContent.trim().split('\n').length - 1} data rows ready for evaluation`
                  : 'Clinical: Age, Gender, Fever_Duration, Skin_Manifestation · Surveillance: ds/Date, y/Cases or Dengue/Typhoid'}
              </small>
            </label>

            <div className="form-grid">
              <label>
                Evaluation Mode
                <select value={mode} onChange={e => setMode(e.target.value)}>
                  <option value="auto">Auto-Detect CSV Type</option>
                  <option value="clinical">Clinical Identification (Random Forest)</option>
                  <option value="single_ts">Single Disease Forecast & Z-Score</option>
                  <option value="dual_ts">Dual Disease Forecast (Dengue + Typhoid)</option>
                </select>
              </label>

              <label>
                Disease (if single series)
                <select value={diseaseHint} onChange={e => setDiseaseHint(e.target.value)}>
                  <option value="Auto">Auto-Detect</option>
                  <option value="Dengue">Dengue (Holt-Winters)</option>
                  <option value="Typhoid">Typhoid (SARIMA)</option>
                </select>
              </label>

              <label>
                Forecast Horizon
                <select value={horizon} onChange={e => setHorizon(Number(e.target.value))}>
                  <option value={3}>3 Months</option>
                  <option value={6}>6 Months</option>
                  <option value={12}>12 Months</option>
                </select>
              </label>
            </div>

            <label className="save-row">
              <span>
                Apply surveillance forecasts to live dashboard
                <small>Updates the Overview chart, Surveillance table, and Alert Centre in memory.</small>
              </span>
              <input
                type="checkbox"
                checked={applyToDashboard}
                onChange={e => setApplyToDashboard(e.target.checked)}
              />
            </label>

            <button className="btn primary" type="submit" disabled={csvBusy || !csvContent}>
              {csvBusy ? 'Evaluating CSV through Models…' : 'Evaluate CSV & Run Models →'}
            </button>
          </form>
        </article>

        {/* Right Panel: OpenDengue / WHO Live Sync */}
        <article className="card panel">
          <div className="panel-head">
            <div>
              <h2>OpenDengue & WHO Global Sync</h2>
              <p>Pull official Pakistan Dengue surveillance extracts from OpenDengue (LSHTM Figshare API) & WHO Global Observatory</p>
            </div>
          </div>

          <div className="sync-info-box">
            <div className="model-row">
              <span>Primary Data Feed</span>
              <b>OpenDengue Repository (Pakistan)</b>
            </div>
            <div className="model-row">
              <span>WHO Metadata Source</span>
              <b>WHO Global Dengue Observatory</b>
            </div>
            <div className="model-row">
              <span>Analytical Pipeline</span>
              <b>Phase 1 Forecast + Phase 2 Z-Score</b>
            </div>
          </div>

          <label className="save-row" style={{ marginTop: 12 }}>
            <span>
              Merge with local 2025–2026 baseline
              <small>Combines OpenDengue records with local seasonal data for full 12-month seasonal fitting.</small>
            </span>
            <input
              type="checkbox"
              checked={mergeWithLocal}
              onChange={e => setMergeWithLocal(e.target.checked)}
            />
          </label>

          <button
            type="button"
            className="btn primary"
            style={{ width: '100%', marginTop: 12 }}
            onClick={handleOpenDengueSync}
            disabled={syncBusy}
          >
            {syncBusy ? 'Syncing OpenDengue & WHO Feeds…' : 'Sync Live Pakistan Dengue Data →'}
          </button>

          {syncResult && (
            <div className="sync-status-panel">
              <div className="sync-meta-row">
                <Badge kind={syncResult.sync_status === 'live' ? '' : 'alert'}>
                  {syncResult.sync_status === 'live' ? 'Live API Synced' : 'Cached Offline Snapshot'}
                </Badge>
                <small>Release {syncResult.dataset_version}</small>
                {syncResult.who_latest_report_date && (
                  <small>WHO Report: {syncResult.who_latest_report_date}</small>
                )}
              </div>
              <div className="model-row">
                <span>Model Applied</span>
                <b>{syncResult.dengue_evaluation?.model_used}</b>
              </div>
              <div className="model-row">
                <span>Monthly Series Window</span>
                <b>
                  {syncResult.dengue_evaluation?.date_range?.start} → {syncResult.dengue_evaluation?.date_range?.end}
                  ({syncResult.dengue_evaluation?.months_ingested} mo)
                </b>
              </div>
              <div className="model-row">
                <span>Historical Anomalies Detected</span>
                <b>{syncResult.dengue_evaluation?.historical_anomalies?.length || 0} months</b>
              </div>
            </div>
          )}
        </article>
      </div>

      {/* CSV Evaluation Output Section */}
      {csvResult?.mode === 'clinical_identification' && (
        <article className="card panel" style={{ marginTop: 18 }}>
          <div className="panel-head">
            <div>
              <h2>Clinical Batch Identification Results · {csvResult.filename}</h2>
              <p>Phase 3 Random Forest Diagnostic Classifier evaluated {fmt(csvResult.total_evaluated)} patient records</p>
            </div>
            <div className="legend">
              <Badge>{fmt(csvResult.summary?.dengue_identified)} Dengue</Badge>
              <Badge kind="typhoid">{fmt(csvResult.summary?.typhoid_identified)} Typhoid</Badge>
              <Badge kind="normal">{Math.round((csvResult.summary?.average_confidence || 0) * 100)}% Avg Confidence</Badge>
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Patient Code</th>
                  <th>Age / Gender</th>
                  <th>Fever Days</th>
                  <th>Skin Rash</th>
                  <th>Predicted Disease</th>
                  <th>Confidence</th>
                  <th>Dengue Prob</th>
                  <th>Typhoid Prob</th>
                </tr>
              </thead>
              <tbody>
                {csvResult.patients?.map((p, idx) => (
                  <tr key={p.patient_code || idx}>
                    <td>{p.patient_code}</td>
                    <td>{p.age} / {p.gender}</td>
                    <td>{p.fever_duration_days} days</td>
                    <td>{p.skin_manifestation ? 'Present' : 'None'}</td>
                    <td>
                      <Badge kind={p.predicted_disease === 'Typhoid' ? 'typhoid' : ''}>
                        {p.predicted_disease}
                      </Badge>
                    </td>
                    <td>{Math.round(p.confidence * 100)}%</td>
                    <td>{Math.round(p.prob_dengue * 100)}%</td>
                    <td>{Math.round(p.prob_typhoid * 100)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="footnote" style={{ marginTop: 12 }}>
            Triage-support prototype only, not a diagnostic device. Training data are non-Pakistani multi-source cohorts (416 Dengue positives); confirm via clinical and laboratory diagnostics.
          </div>

          {Object.entries(csvResult.surveillance_forecasts || {}).map(([diseaseName, evalData]) => (
            <div key={diseaseName} style={{ marginTop: 18 }}>
              <h3 style={{ fontSize: 13, marginBottom: 8 }}>
                Aggregated Monthly {diseaseName} Forecast ({evalData.model_used})
              </h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Forecast Month</th>
                      <th>Projected Cases</th>
                      <th>Baseline Mean</th>
                      <th>Z-Score</th>
                      <th>Risk Level</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalData.forecast_schedule?.map((row, idx) => (
                      <tr key={idx}>
                        <td>{monthFmt(row.Date)}</td>
                        <td>{fmt(row.Predicted_Cases)}</td>
                        <td>{fmt(row.Baseline_Mean)}</td>
                        <td>{Number(row.Z_Score).toFixed(2)}</td>
                        <td><Badge kind={risk(row.Risk_Level)}>{row.Risk_Level}</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </article>
      )}

      {tsEntries.map(([diseaseName, evalData]) => (
        <article className="card panel" key={diseaseName} style={{ marginTop: 18 }}>
          <div className="panel-head">
            <div>
              <h2>{diseaseName} CSV Evaluation · {evalData.model_used}</h2>
              <p>
                Ingested {evalData.months_ingested} months ({evalData.date_range?.start} to {evalData.date_range?.end}) from {csvResult.filename}
              </p>
            </div>
            {evalData.validation_metrics && (
              <div className="legend">
                <Badge>MAE {evalData.validation_metrics.mae}</Badge>
                <Badge>RMSE {evalData.validation_metrics.rmse}</Badge>
                <Badge>MAPE {evalData.validation_metrics.mape}%</Badge>
              </div>
            )}
          </div>

          <div className="grid lower">
            <div>
              <h3 style={{ fontSize: 13, marginBottom: 8 }}>Projected Forecast & Risk Schedule</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Month</th>
                      <th>Predicted Cases</th>
                      <th>Baseline</th>
                      <th>Z-Score</th>
                      <th>Risk</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalData.forecast_schedule?.map((r, i) => (
                      <tr key={i}>
                        <td>{monthFmt(r.Date)}</td>
                        <td>{fmt(r.Predicted_Cases)}</td>
                        <td>{fmt(r.Baseline_Mean)}</td>
                        <td>{Number(r.Z_Score).toFixed(2)}</td>
                        <td><Badge kind={risk(r.Risk_Level)}>{r.Risk_Level}</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h3 style={{ fontSize: 13, marginBottom: 8 }}>
                Historical Anomaly Scan ({evalData.historical_anomalies?.length || 0} spikes detected)
              </h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Month</th>
                      <th>Observed Cases</th>
                      <th>Z-Score</th>
                      <th>Risk</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalData.historical_series?.slice(-8).map((h, i) => (
                      <tr key={i}>
                        <td>{monthFmt(h.ds)}</td>
                        <td>{fmt(h.y)}</td>
                        <td>{Number(h.Z_Score).toFixed(2)}</td>
                        <td><Badge kind={risk(h.Risk_Level)}>{h.Risk_Level}</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </article>
      ))}

      {syncResult?.dengue_evaluation && (
        <article className="card panel" style={{ marginTop: 18 }}>
          <div className="panel-head">
            <div>
              <h2>Synced OpenDengue Pakistan Forecast & Risk Assessment</h2>
              <p>
                {syncResult.provider} · {syncResult.dengue_evaluation.model_used}
              </p>
            </div>
            {syncResult.dengue_evaluation.validation_metrics && (
              <div className="legend">
                <Badge>MAE {syncResult.dengue_evaluation.validation_metrics.mae}</Badge>
                <Badge>MAPE {syncResult.dengue_evaluation.validation_metrics.mape}%</Badge>
              </div>
            )}
          </div>

          <div className="grid lower">
            <div>
              <h3 style={{ fontSize: 13, marginBottom: 8 }}>Projected Monthly Forecast</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Month</th>
                      <th>Predicted Cases</th>
                      <th>Baseline</th>
                      <th>Z-Score</th>
                      <th>Risk</th>
                    </tr>
                  </thead>
                  <tbody>
                    {syncResult.dengue_evaluation.forecast_schedule?.map((r, i) => (
                      <tr key={i}>
                        <td>{monthFmt(r.Date)}</td>
                        <td>{fmt(r.Predicted_Cases)}</td>
                        <td>{fmt(r.Baseline_Mean)}</td>
                        <td>{Number(r.Z_Score).toFixed(2)}</td>
                        <td><Badge kind={risk(r.Risk_Level)}>{r.Risk_Level}</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h3 style={{ fontSize: 13, marginBottom: 8 }}>Recent OpenDengue Monthly Observations</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Month</th>
                      <th>Reported Cases</th>
                      <th>Z-Score</th>
                      <th>Risk</th>
                    </tr>
                  </thead>
                  <tbody>
                    {syncResult.dengue_evaluation.historical_series?.slice(-8).map((h, i) => (
                      <tr key={i}>
                        <td>{monthFmt(h.ds)}</td>
                        <td>{fmt(h.y)}</td>
                        <td>{Number(h.Z_Score).toFixed(2)}</td>
                        <td><Badge kind={risk(h.Risk_Level)}>{h.Risk_Level}</Badge></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </article>
      )}
    </section>
  );
}
