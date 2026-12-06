import React, { useState } from 'react';

export default function Login({ apiBase, onLoginSuccess }) {
  const [mode, setMode] = useState('login'); // 'login' or 'register'
  const [emailOrUser, setEmailOrUser] = useState('');
  const [password, setPassword] = useState('');
  const [rememberMe, setRememberMe] = useState(true);
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Registration form fields
  const [regName, setRegName] = useState('');
  const [regEmail, setRegEmail] = useState('');
  const [regPassword, setRegPassword] = useState('');
  const [regRole, setRegRole] = useState('Chief Epidemiologist');
  const [regCenter, setRegCenter] = useState('Pakistan Institute of Medical Sciences (PIMS)');

  // Process Login strictly via FastAPI backend (no client-side credential checks)
  const handleLogin = async (e) => {
    e?.preventDefault();
    setError('');
    setLoading(true);

    try {
      const res = await fetch(`${apiBase}/api/v1/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email_or_username: emailOrUser.trim(),
          password: password.trim(),
          remember_me: rememberMe
        })
      });

      const data = await res.json().catch(() => ({}));

      if (!res.ok || !data.success || !data.user) {
        throw new Error(data.detail || `Authentication failed (${res.status}).`);
      }

      onLoginSuccess(data.user, data.token);
    } catch (err) {
      setError(err.message || 'Unable to reach authentication server.');
    } finally {
      setLoading(false);
    }
  };

  // Process Registration strictly via FastAPI backend
  const handleRegister = async (e) => {
    e.preventDefault();
    setError('');

    if (!regName.trim() || !regEmail.trim() || !regPassword.trim()) {
      setError('Please complete all required fields.');
      return;
    }

    if (regPassword.length < 6) {
      setError('Password must be at least 6 characters long.');
      return;
    }

    setLoading(true);

    try {
      const res = await fetch(`${apiBase}/api/v1/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          full_name: regName.trim(),
          email: regEmail.trim(),
          password: regPassword.trim(),
          role: regRole,
          institution: regCenter
        })
      });

      const data = await res.json().catch(() => ({}));

      if (!res.ok || !data.success || !data.user) {
        throw new Error(data.detail || `Registration failed (${res.status}).`);
      }

      onLoginSuccess(data.user, data.token);
    } catch (err) {
      setError(err.message || 'Registration failed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-shell">
      {/* Background ambient lighting */}
      <div className="auth-bg-glow glow-1"></div>
      <div className="auth-bg-glow glow-2"></div>

      <div className="auth-wrapper">
        {/* Left Hero & System Intelligence Showcase */}
        <aside className="auth-hero">
          <div className="auth-hero-header">
            <span className="auth-inst-tag">National University of Modern Languages · FYP</span>
            <div className="auth-brand">
              <span className="auth-mark-pulse">✳</span>
              <div>
                <h2>Syndromic Event Early Warning System</h2>
                <span className="auth-brand-sub">PUBLIC HEALTH & CLINICAL INTELLIGENCE</span>
              </div>
            </div>
            <p className="auth-hero-desc">
              AI-driven multi-phase disease detection, predictive time-series forecasting, and outbreak anomaly surveillance platform for Dengue & Typhoid.
            </p>
          </div>

          <div className="auth-feature-cards">
            <div className="auth-feat-item">
              <span className="auth-feat-icon">⌁</span>
              <div>
                <strong>Predictive Time-Series Forecasting</strong>
                <small>Holt-Winters (Dengue) & SARIMA (Typhoid) multi-month projections</small>
              </div>
            </div>

            <div className="auth-feat-item">
              <span className="auth-feat-icon">♢</span>
              <div>
                <strong>Statistical Outbreak Anomaly Scan</strong>
                <small>Z-score risk evaluation with early epidemic alert thresholds</small>
              </div>
            </div>

            <div className="auth-feat-item">
              <span className="auth-feat-icon">⊙</span>
              <div>
                <strong>Random Forest Clinical Screening</strong>
                <small>Rapid differential screening from intake symptoms & fever history</small>
              </div>
            </div>

            <div className="auth-feat-item">
              <span className="auth-feat-icon">♙</span>
              <div>
                <strong>Centralized Epidemiological Registry</strong>
                <small>Encrypted cloud synchronization and real-time surveillance records</small>
              </div>
            </div>
          </div>

          <div className="auth-hero-footer">
            <div className="auth-status-chip">
              <i className="auth-status-dot"></i>
              <span>System Operational · ML Inference Engines Online</span>
            </div>
          </div>
        </aside>

        {/* Right Authentication Panel */}
        <main className="auth-card-panel">
          <div className="auth-card">
            {/* Tab switch */}
            <div className="auth-tabs">
              <button
                type="button"
                className={`auth-tab ${mode === 'login' ? 'active' : ''}`}
                onClick={() => { setMode('login'); setError(''); }}
              >
                <span>Terminal Sign In</span>
              </button>
              <button
                type="button"
                className={`auth-tab ${mode === 'register' ? 'active' : ''}`}
                onClick={() => { setMode('register'); setError(''); }}
              >
                <span>Register Personnel</span>
              </button>
            </div>

            {error && (
              <div className="auth-alert-error" role="alert">
                <span className="auth-alert-icon">⚠️</span>
                <span>{error}</span>
              </div>
            )}

            {mode === 'login' ? (
              <div className="auth-form-wrap">
                <div className="auth-form-header">
                  <h3>Clinical Workstation Access</h3>
                  <p>Authenticate with institutional credentials to access surveillance and diagnostics.</p>
                </div>

                <form onSubmit={handleLogin} className="auth-form">
                  <div className="auth-field">
                    <label htmlFor="auth-email">Institutional Email / Username</label>
                    <div className="auth-input-wrapper">
                      <span className="auth-input-icon">✉</span>
                      <input
                        id="auth-email"
                        type="text"
                        autoComplete="username"
                        required
                        placeholder="e.g. yourname@numl.edu.pk or staff code"
                        value={emailOrUser}
                        onChange={(e) => setEmailOrUser(e.target.value)}
                        disabled={loading}
                      />
                    </div>
                  </div>

                  <div className="auth-field">
                    <div className="auth-label-row">
                      <label htmlFor="auth-password">Security Password</label>
                    </div>
                    <div className="auth-input-wrapper">
                      <span className="auth-input-icon">🔒</span>
                      <input
                        id="auth-password"
                        type={showPassword ? 'text' : 'password'}
                        autoComplete="current-password"
                        required
                        placeholder="Enter your account password"
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                        disabled={loading}
                      />
                      <button
                        type="button"
                        className="auth-pw-toggle"
                        onClick={() => setShowPassword(!showPassword)}
                        title={showPassword ? 'Hide password' : 'Show password'}
                        tabIndex="-1"
                      >
                        {showPassword ? '👁️' : '👁️‍🗨️'}
                      </button>
                    </div>
                  </div>

                  <div className="auth-options-row">
                    <label className="auth-checkbox">
                      <input
                        type="checkbox"
                        checked={rememberMe}
                        onChange={(e) => setRememberMe(e.target.checked)}
                      />
                      <span>Remember this workstation</span>
                    </label>
                  </div>

                  <button
                    type="submit"
                    className="auth-btn-primary"
                    disabled={loading}
                  >
                    {loading ? (
                      <span className="auth-btn-loading">
                        <i className="auth-spinner"></i>
                        <span>Verifying Credentials & Clearances…</span>
                      </span>
                    ) : (
                      <span>Authenticate & Enter Dashboard →</span>
                    )}
                  </button>
                </form>
              </div>
            ) : (
              <div className="auth-form-wrap">
                <div className="auth-form-header">
                  <h3>Register Healthcare Personnel</h3>
                  <p>Provision workspace credentials for hospital officers and epidemiologists.</p>
                </div>

                <form onSubmit={handleRegister} className="auth-form">
                  <div className="auth-field">
                    <label htmlFor="reg-name">Full Professional Name</label>
                    <div className="auth-input-wrapper">
                      <span className="auth-input-icon">👤</span>
                      <input
                        id="reg-name"
                        type="text"
                        required
                        placeholder="e.g. Dr. Zainab Tariq"
                        value={regName}
                        onChange={(e) => setRegName(e.target.value)}
                        disabled={loading}
                      />
                    </div>
                  </div>

                  <div className="auth-field">
                    <label htmlFor="reg-email">Institutional Email</label>
                    <div className="auth-input-wrapper">
                      <span className="auth-input-icon">✉</span>
                      <input
                        id="reg-email"
                        type="email"
                        required
                        placeholder="e.g. zainab.tariq@numl.edu.pk"
                        value={regEmail}
                        onChange={(e) => setRegEmail(e.target.value)}
                        disabled={loading}
                      />
                    </div>
                  </div>

                  <div className="auth-field-grid">
                    <div className="auth-field">
                      <label htmlFor="reg-role">Clinical Role</label>
                      <select
                        id="reg-role"
                        value={regRole}
                        onChange={(e) => setRegRole(e.target.value)}
                        disabled={loading}
                      >
                        <option>Chief Epidemiologist</option>
                        <option>Infectious Disease Specialist</option>
                        <option>Public Health Officer</option>
                        <option>Surveillance Analyst</option>
                        <option>Resident Physician</option>
                      </select>
                    </div>

                    <div className="auth-field">
                      <label htmlFor="reg-center">Healthcare Center</label>
                      <select
                        id="reg-center"
                        value={regCenter}
                        onChange={(e) => setRegCenter(e.target.value)}
                        disabled={loading}
                      >
                        <option>Pakistan Institute of Medical Sciences (PIMS)</option>
                        <option>Holy Family Hospital (Rawalpindi)</option>
                        <option>Benazir Bhutto Hospital (Rawalpindi)</option>
                        <option>Services Hospital (Lahore)</option>
                        <option>Civil Hospital (Karachi)</option>
                      </select>
                    </div>
                  </div>

                  <div className="auth-field">
                    <label htmlFor="reg-password">Password (min 6 characters)</label>
                    <div className="auth-input-wrapper">
                      <span className="auth-input-icon">🔒</span>
                      <input
                        id="reg-password"
                        type="password"
                        required
                        minLength={6}
                        placeholder="Choose a strong password"
                        value={regPassword}
                        onChange={(e) => setRegPassword(e.target.value)}
                        disabled={loading}
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    className="auth-btn-primary"
                    disabled={loading}
                  >
                    {loading ? (
                      <span className="auth-btn-loading">
                        <i className="auth-spinner"></i>
                        <span>Registering Personnel Profile…</span>
                      </span>
                    ) : (
                      <span>Complete Registration & Open Dashboard →</span>
                    )}
                  </button>
                </form>
              </div>
            )}

            <div className="auth-card-footer">
              <span className="auth-footer-shield">🛡️</span>
              <small>
                256-Bit Encrypted Session · Role-Based Access Control (RBAC) · National Health Data Protocol Active
              </small>
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
