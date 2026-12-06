import { useState, useMemo, useEffect, useRef } from 'react';

const PALETTE = {
  dengue: '#1d7862',
  dengueBright: '#2ec4b6',
  typhoid: '#d97706',
  typhoidBright: '#f59e0b',
  critical: '#e11d48',
  alert: '#ea580c',
  normal: '#059669',
  nodata: '#94a3b8',
};

const CARTO_API_KEY = 'cb1_4n75_1_400c07ef8f30c90c1f64022b';
const CARTO_URLS = {
  voyager: `https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=${CARTO_API_KEY}`,
  positron: `https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?key=${CARTO_API_KEY}`,
  dark: `https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png?key=${CARTO_API_KEY}`
};

const GEO_BOUNDS = {
  minLon: 60.5,
  maxLon: 77.8,
  minLat: 23.4,
  maxLat: 37.4,
  width: 900,
  height: 800,
  paddingX: 40,
  paddingY: 35
};

function projectCoords(lat, lon) {
  const { minLon, maxLon, minLat, maxLat, width, height, paddingX, paddingY } = GEO_BOUNDS;
  const usableW = width - (paddingX * 2);
  const usableH = height - (paddingY * 2);
  const x = paddingX + ((lon - minLon) / (maxLon - minLon)) * usableW;
  const y = paddingY + ((maxLat - lat) / (maxLat - minLat)) * usableH;
  return { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
}

function riskSlug(level) {
  return String(level || 'no data').toLowerCase().replace(/\s+/g, '-');
}

function markerColorFor(r) {
  if (r.risk_level === 'Critical') return PALETTE.critical;
  if (r.risk_level === 'Alert') return PALETTE.alert;
  if (r.risk_level === 'No data' || r.primary_disease === 'No data') return PALETTE.nodata;
  return r.primary_disease === 'Dengue' ? PALETTE.dengue : PALETTE.typhoid;
}

export default function DiseaseMap({ apiBase, onSelectForScreening }) {
  const [regions, setRegions] = useState([]);
  const [summaryMetrics, setSummaryMetrics] = useState(null);
  const [isSimulated, setIsSimulated] = useState(false);
  const [demoMode, setDemoMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [fetchError, setFetchError] = useState('');

  const [diseaseFilter, setDiseaseFilter] = useState('ALL');
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [provinceFilter, setProvinceFilter] = useState('ALL');
  const [searchQuery, setSearchQuery] = useState('');

  const [mapType, setMapType] = useState('tiles');
  const [cartoStyle, setCartoStyle] = useState('voyager');
  const [viewMode, setViewMode] = useState('radar');
  const [isExpanded, setIsExpanded] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(true);

  const [selectedId, setSelectedId] = useState('reg-khi');
  const [hoveredRegion, setHoveredRegion] = useState(null);
  const [tooltipPos, setTooltipPos] = useState({ x: 0, y: 0 });
  const mapContainerRef = useRef(null);
  const leafletMapRef = useRef(null);
  const leafletInstanceRef = useRef(null);
  const tileLayerRef = useRef(null);
  const markersGroupRef = useRef(null);

  const fetchRegions = async (useDemo = demoMode) => {
    setLoading(true);
    setFetchError('');
    try {
      const url = `${apiBase}/api/v1/surveillance/regions${useDemo ? '?demo=true' : ''}`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      setRegions(Array.isArray(data.regions) ? data.regions : []);
      setSummaryMetrics(data.summary_metrics || null);
      setIsSimulated(Boolean(data.is_simulated));
    } catch (err) {
      setFetchError(`Failed to load regional surveillance data from API: ${err.message}`);
      setRegions([]);
      setSummaryMetrics(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchRegions(demoMode);
  }, [apiBase, demoMode]);

  const provinces = useMemo(() => {
    return Array.from(new Set(regions.map(r => r.province).filter(Boolean))).sort();
  }, [regions]);

  const filteredRegions = useMemo(() => {
    return regions.filter(r => {
      if (diseaseFilter !== 'ALL' && (r.primary_disease || '').toLowerCase() !== diseaseFilter.toLowerCase()) {
        return false;
      }
      if (riskFilter !== 'ALL' && (r.risk_level || '').toLowerCase() !== riskFilter.toLowerCase()) {
        return false;
      }
      if (provinceFilter !== 'ALL' && r.province !== provinceFilter) {
        return false;
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const inName = (r.name || '').toLowerCase().includes(q);
        const inProv = (r.province || '').toLowerCase().includes(q);
        const inVec = (r.dominant_vector || '').toLowerCase().includes(q);
        const inHosp = (r.sentinel_hospitals || []).some(h => h.toLowerCase().includes(q));
        if (!inName && !inProv && !inVec && !inHosp) return false;
      }
      return true;
    });
  }, [regions, diseaseFilter, riskFilter, provinceFilter, searchQuery]);

  const activeRegion = useMemo(() => {
    return regions.find(r => r.id === selectedId) || filteredRegions[0] || regions[0] || null;
  }, [regions, selectedId, filteredRegions]);

  const metrics = useMemo(() => {
    const withData = regions.filter(r => r.has_data || r.is_simulated);
    return {
      total: summaryMetrics?.total_regions ?? regions.length,
      withDataCount: withData.length,
      dengueCount: summaryMetrics?.dengue_regions_count ?? regions.filter(r => r.primary_disease === 'Dengue').length,
      typhoidCount: summaryMetrics?.typhoid_regions_count ?? regions.filter(r => r.primary_disease === 'Typhoid').length,
      criticalCount: summaryMetrics?.critical_hotspots ?? regions.filter(r => r.risk_level === 'Critical').length,
      alertCount: summaryMetrics?.alert_zones ?? regions.filter(r => r.risk_level === 'Alert').length,
      normalCount: summaryMetrics?.stable_districts ?? regions.filter(r => r.risk_level === 'Normal').length,
      noDataCount: summaryMetrics?.no_data_districts ?? regions.filter(r => r.risk_level === 'No data').length,
      dengueCases: summaryMetrics?.dengue_projected_cases ?? 0,
      typhoidCases: summaryMetrics?.typhoid_projected_cases ?? 0,
      totalConfirmed: summaryMetrics?.total_confirmed_cases ?? 0,
    };
  }, [regions, summaryMetrics]);

  // Quick-focus cities derived directly from regions returned by backend (never hardcoded)
  const focusCities = useMemo(() => {
    return regions.filter(r => r.has_data || r.is_simulated).slice(0, 5);
  }, [regions]);

  useEffect(() => {
    if (mapType !== 'tiles' || !leafletMapRef.current) return;

    const L = window.L;
    if (!L) {
      setMapType('vector');
      return;
    }

    if (!leafletInstanceRef.current) {
      const map = L.map(leafletMapRef.current, {
        center: [30.3753, 69.3451],
        zoom: 5.6,
        minZoom: 5,
        maxZoom: 13,
        zoomControl: true,
        attributionControl: false
      });

      tileLayerRef.current = L.tileLayer(CARTO_URLS[cartoStyle], {
        maxZoom: 19,
        subdomains: 'abcd',
        attribution: '&copy; CARTO &copy; OpenStreetMap contributors'
      }).addTo(map);

      map.fitBounds([
        [23.5, 60.5],
        [37.2, 77.5]
      ]);

      markersGroupRef.current = L.layerGroup().addTo(map);
      leafletInstanceRef.current = map;
    }

    if (tileLayerRef.current && CARTO_URLS[cartoStyle]) {
      tileLayerRef.current.setUrl(CARTO_URLS[cartoStyle]);
    }

    if (markersGroupRef.current) {
      markersGroupRef.current.clearLayers();

      filteredRegions.forEach(r => {
        const isCritical = r.risk_level === 'Critical';
        const isSelected = r.id === activeRegion?.id;
        const color = markerColorFor(r);
        const glyph = r.primary_disease === 'Dengue' ? 'D' : r.primary_disease === 'Typhoid' ? 'T' : '—';

        const iconHtml = `
          <div class="leaflet-custom-marker ${isSelected ? 'selected' : ''} ${isCritical ? 'critical' : ''}">
            ${isCritical ? '<div class="leaflet-pulse-ring"></div>' : ''}
            <div class="leaflet-marker-core" style="background:${color}">
              <span>${glyph}</span>
            </div>
            <div class="leaflet-marker-label">${r.name}</div>
          </div>
        `;

        const customIcon = L.divIcon({
          html: iconHtml,
          className: 'leaflet-marker-wrapper',
          iconSize: [36, 36],
          iconAnchor: [18, 18]
        });

        const marker = L.marker([r.latitude, r.longitude], { icon: customIcon });
        const zStr = r.z_score != null ? `Z ${Number(r.z_score).toFixed(2)}` : 'No data';
        const popupContent = `
          <div class="leaflet-popup-card">
            <h4>${r.name} (${r.province})</h4>
            <div class="popup-disease-tag ${riskSlug(r.primary_disease)}">
              ${r.primary_disease} · ${r.risk_level}
            </div>
            <div class="popup-stats">
              <div>Latest Monthly Cases: <b>${r.has_data || r.is_simulated ? r.projected_cases : 'No data'}</b></div>
              <div>Total Confirmed: <b>${r.confirmed_cases_total || 0}</b></div>
              <div>Anomaly Score: <b>${zStr}</b></div>
              ${r.is_simulated ? '<div><b>SIMULATED DEMO DATA</b></div>' : ''}
            </div>
          </div>
        `;

        marker.bindPopup(popupContent);
        marker.on('click', () => setSelectedId(r.id));
        markersGroupRef.current.addLayer(marker);
      });
    }

    setTimeout(() => {
      leafletInstanceRef.current?.invalidateSize();
    }, 150);
  }, [mapType, cartoStyle, filteredRegions, activeRegion, isExpanded]);

  useEffect(() => {
    if (mapType === 'tiles' && leafletInstanceRef.current && activeRegion) {
      leafletInstanceRef.current.panTo([activeRegion.latitude, activeRegion.longitude], {
        animate: true,
        duration: 0.8
      });
    }
  }, [activeRegion, mapType]);

  const handleMarkerHover = (r, e) => {
    setHoveredRegion(r);
    if (mapContainerRef.current) {
      const rect = mapContainerRef.current.getBoundingClientRect();
      setTooltipPos({ x: e.clientX - rect.left, y: e.clientY - rect.top });
    }
  };

  const resetFullMap = () => {
    if (leafletInstanceRef.current) {
      leafletInstanceRef.current.fitBounds([
        [23.5, 60.5],
        [37.2, 77.5]
      ]);
    }
  };

  return (
    <div className={`disease-map-page ${isExpanded ? 'fullscreen-mode' : ''}`}>
      <div className="heading map-header">
        <div>
          <div className="eyebrow">National Epidemiological Surveillance GIS</div>
          <h1>Pakistan Surveillance & City Coverage Map</h1>
          <p>
            {summaryMetrics?.data_coverage_note || 'City-level surveillance computed from repository datasets.'}
          </p>
        </div>
        <div className="map-top-actions">
          <button
            className={`btn ${demoMode ? 'primary' : ''}`}
            onClick={() => setDemoMode(!demoMode)}
            title="Toggle simulated presentation layer"
          >
            {demoMode ? 'Simulated Demo: ON' : 'Demo Mode (Simulated)'}
          </button>
          <button
            className={`btn ${isExpanded ? 'primary' : ''}`}
            onClick={() => setIsExpanded(!isExpanded)}
          >
            {isExpanded ? 'Collapse View' : 'Expand Full Map'}
          </button>
          <button className="btn" onClick={() => fetchRegions(demoMode)} disabled={loading}>
            {loading ? 'Updating…' : '↻ Refresh Map'}
          </button>
        </div>
      </div>

      {isSimulated && (
        <div className="stale-banner" style={{ background: '#fef2f2', borderColor: '#fca5a5', color: '#991b1b' }}>
          <div>
            <strong>SIMULATED DEMO DATA ACTIVE:</strong> Markers and counts shown below are synthetic presentation scenarios (`is_simulated: true`), not real hospital or surveillance figures.
          </div>
          <button type="button" className="btn small" onClick={() => setDemoMode(false)}>Return to Real Data</button>
        </div>
      )}

      {fetchError && <div className="error show">{fetchError}</div>}

      {/* Top Metrics Ribbon (100% API-driven) */}
      <div className="metrics map-metrics-grid">
        <article className="card metric map-metric-card">
          <div>Monitored Cities</div>
          <strong>{regions.length} <span className="metric-sub">Cities</span></strong>
          <small>{metrics.withDataCount} with real records · {metrics.noDataCount} no data</small>
        </article>

        <article className="card metric map-metric-card dengue-metric">
          <div>Dengue City Feeds</div>
          <strong>{metrics.dengueCount} <span className="metric-sub">Cities</span></strong>
          <small>{metrics.dengueCases.toLocaleString()} latest-month cases</small>
        </article>

        <article className="card metric map-metric-card typhoid-metric">
          <div>Typhoid City Feeds</div>
          <strong>{metrics.typhoidCount} <span className="metric-sub">Cities</span></strong>
          <small>{metrics.typhoidCases.toLocaleString()} latest-mo ({metrics.totalConfirmed.toLocaleString()} total)</small>
        </article>

        <article className="card metric map-metric-card critical-metric">
          <div>Elevated / Critical Cities</div>
          <strong className={metrics.criticalCount > 0 ? 'text-critical' : ''}>
            {metrics.criticalCount} Critical · {metrics.alertCount} Alert
          </strong>
          <small>{metrics.normalCount} normal · {metrics.noDataCount} no data</small>
        </article>
      </div>

      {/* Filter Toolbar */}
      <div className="card map-toolbar-card">
        <div className="toolbar-group">
          <span className="toolbar-label">Map Engine:</span>
          <div className="pill-toggle-group">
            <button className={`pill-btn ${mapType === 'tiles' ? 'active' : ''}`} onClick={() => setMapType('tiles')}>
              Tile Map
            </button>
            <button className={`pill-btn ${mapType === 'vector' ? 'active' : ''}`} onClick={() => setMapType('vector')}>
              Vector GIS
            </button>
          </div>
        </div>

        {mapType === 'tiles' && (
          <div className="toolbar-group">
            <span className="toolbar-label">Style:</span>
            <div className="pill-toggle-group">
              {['voyager', 'positron', 'dark'].map(st => (
                <button key={st} className={`pill-btn ${cartoStyle === st ? 'active' : ''}`} onClick={() => setCartoStyle(st)}>
                  {st}
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="toolbar-group">
          <span className="toolbar-label">Disease:</span>
          <div className="pill-toggle-group">
            <button className={`pill-btn ${diseaseFilter === 'ALL' ? 'active' : ''}`} onClick={() => setDiseaseFilter('ALL')}>
              All ({regions.length})
            </button>
            <button className={`pill-btn dengue ${diseaseFilter === 'Dengue' ? 'active' : ''}`} onClick={() => setDiseaseFilter('Dengue')}>
              Dengue ({metrics.dengueCount})
            </button>
            <button className={`pill-btn typhoid ${diseaseFilter === 'Typhoid' ? 'active' : ''}`} onClick={() => setDiseaseFilter('Typhoid')}>
              Typhoid ({metrics.typhoidCount})
            </button>
          </div>
        </div>

        <div className="toolbar-group">
          <span className="toolbar-label">Risk:</span>
          <div className="pill-toggle-group">
            {['ALL', 'Critical', 'Alert', 'Normal', 'No data'].map(level => (
              <button
                key={level}
                className={`pill-btn ${riskFilter === level ? 'active' : ''} ${riskSlug(level)}`}
                onClick={() => setRiskFilter(level)}
              >
                {level === 'ALL' ? 'All' : level}
              </button>
            ))}
          </div>
        </div>

        <div className="toolbar-group">
          <span className="toolbar-label">Province:</span>
          <select className="map-select" value={provinceFilter} onChange={e => setProvinceFilter(e.target.value)}>
            <option value="ALL">All Provinces</option>
            {provinces.map(p => <option key={p} value={p}>{p}</option>)}
          </select>
        </div>

        <div className="toolbar-group search-group">
          <input
            type="text"
            className="search map-search"
            placeholder="Search city, province, or hospital…"
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
          />
          {searchQuery && <button className="clear-search-btn" onClick={() => setSearchQuery('')}>×</button>}
        </div>
      </div>

      {/* Dynamic Quick Focus Bar */}
      <div className="quick-epicenter-bar">
        <span className="quick-label">Quick Focus:</span>
        {focusCities.map(r => (
          <button
            key={r.id}
            className={`epicenter-chip ${r.risk_level === 'Critical' ? 'critical-chip' : r.risk_level === 'Alert' ? 'alert-chip' : ''}`}
            onClick={() => setSelectedId(r.id)}
          >
            {r.name} · {r.primary_disease} ({r.latest_monthly_cases} mo / {r.risk_level})
          </button>
        ))}
        <button className="epicenter-chip" onClick={resetFullMap}>
          Center Pakistan View
        </button>
      </div>

      <div className={`map-workspace-grid ${isExpanded ? 'expanded-layout' : ''}`}>
        <div className="card map-viewport-card" ref={mapContainerRef}>
          <div className="map-viewport-head">
            <div className="map-title-wrap">
              <h2>{mapType === 'tiles' ? 'Pakistan Interactive Tile Map' : 'Pakistan National Vector GIS'}</h2>
              <p>
                Showing {filteredRegions.length} cities · {isSimulated ? 'SIMULATED DEMO DATA' : 'Computed from verified surveillance CSVs'}
              </p>
            </div>
            <div className="view-mode-tabs">
              {['radar', 'vector', 'hospitals'].map(m => (
                <button key={m} className={`mode-btn ${viewMode === m ? 'active' : ''}`} onClick={() => setViewMode(m)}>
                  {m}
                </button>
              ))}
              {isExpanded && (
                <button className={`mode-btn ${drawerOpen ? 'active' : ''}`} onClick={() => setDrawerOpen(!drawerOpen)}>
                  {drawerOpen ? 'Hide Dossier' : 'Show Dossier'}
                </button>
              )}
            </div>
          </div>

          {mapType === 'tiles' ? (
            <div className="leaflet-map-wrapper">
              <div id="pakistan-leaflet-map" ref={leafletMapRef} className="leaflet-canvas"></div>
              <div className="leaflet-floating-legend">
                <span className="legend-title">SURVEILLANCE LEGEND</span>
                <div><span className="legend-dot dengue"></span> Dengue ({metrics.dengueCount})</div>
                <div><span className="legend-dot typhoid"></span> Typhoid ({metrics.typhoidCount})</div>
                <div><span className="legend-dot critical"></span> Critical ({metrics.criticalCount})</div>
                <div><span className="legend-dot" style={{ background: PALETTE.alert }}></span> Alert ({metrics.alertCount})</div>
                <div><span className="legend-dot" style={{ background: PALETTE.nodata }}></span> No data ({metrics.noDataCount})</div>
              </div>
            </div>
          ) : (
            <div className="svg-map-container">
              <svg viewBox="0 0 900 800" className="pakistan-map-svg" aria-label="Pakistan Surveillance Map">
                <g className="provinces-layer">
                  <path d="M 90,690 L 70,640 L 75,520 L 140,460 L 200,420 L 320,410 L 400,440 L 440,520 L 420,620 L 350,680 L 220,700 Z" className="province-polygon balochistan" />
                  <path d="M 350,680 L 420,620 L 440,520 L 510,510 L 560,570 L 570,670 L 480,720 L 380,710 Z" className="province-polygon sindh" />
                  <path d="M 400,440 L 320,410 L 360,340 L 470,310 L 570,300 L 670,310 L 690,390 L 630,480 L 510,510 L 440,520 Z" className="province-polygon punjab" />
                  <path d="M 360,340 L 320,410 L 270,350 L 290,250 L 400,190 L 480,160 L 520,210 L 470,310 Z" className="province-polygon kpk" />
                  <path d="M 480,160 L 400,190 L 440,110 L 530,70 L 680,80 L 730,140 L 630,190 L 520,210 Z" className="province-polygon gilgit" />
                  <path d="M 520,210 L 630,190 L 690,250 L 670,310 L 570,300 Z" className="province-polygon ajk" />
                </g>

                <g className="markers-layer">
                  {filteredRegions.map(r => {
                    const pt = projectCoords(r.latitude, r.longitude);
                    const isSelected = r.id === activeRegion?.id;
                    const color = markerColorFor(r);
                    const radius = r.risk_level === 'No data' ? 7 : 11;
                    return (
                      <g
                        key={r.id}
                        transform={`translate(${pt.x}, ${pt.y})`}
                        onClick={() => setSelectedId(r.id)}
                        onMouseEnter={e => handleMarkerHover(r, e)}
                        onMouseMove={e => handleMarkerHover(r, e)}
                        onMouseLeave={() => setHoveredRegion(null)}
                        style={{ cursor: 'pointer' }}
                      >
                        <circle r={radius} fill={color} stroke="#ffffff" strokeWidth={isSelected ? '3' : '1.5'} />
                        <text x={radius + 5} y="4" fontSize="10" fill="#172c2a" fontWeight="600">
                          {r.name} {r.has_data || r.is_simulated ? `(${r.projected_cases})` : ''}
                        </text>
                      </g>
                    );
                  })}
                </g>
              </svg>

              {hoveredRegion && (
                <div className="map-floating-tooltip" style={{ left: `${tooltipPos.x + 14}px`, top: `${tooltipPos.y - 12}px` }}>
                  <div className="tooltip-head">
                    <strong>{hoveredRegion.name}</strong>
                    <span className={`tooltip-badge ${riskSlug(hoveredRegion.risk_level)}`}>{hoveredRegion.risk_level}</span>
                  </div>
                  <div className="tooltip-body">
                    <div>Province: <span>{hoveredRegion.province}</span></div>
                    <div>Disease: <b>{hoveredRegion.primary_disease}</b></div>
                    <div>Latest Month Cases: <b>{hoveredRegion.has_data || hoveredRegion.is_simulated ? hoveredRegion.projected_cases : 'No data'}</b></div>
                    <div>Z-Score: <b>{hoveredRegion.z_score != null ? `Z ${Number(hoveredRegion.z_score).toFixed(2)}` : 'No data'}</b></div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Regional Epidemiological Dossier */}
        {(!isExpanded || drawerOpen) && activeRegion && (
          <div className={`card dossier-card ${isExpanded ? 'floating-dossier' : ''}`}>
            <div className="dossier-head">
              <div>
                <span className="dossier-tag">
                  {activeRegion.is_simulated ? 'SIMULATED DEMO DOSSIER' : 'REGIONAL SURVEILLANCE DOSSIER'}
                </span>
                <h2>{activeRegion.name}</h2>
                <span className="dossier-province">
                  {activeRegion.province} · {activeRegion.latitude.toFixed(2)}°N, {activeRegion.longitude.toFixed(2)}°E
                </span>
              </div>
              <div className={`dossier-risk-badge ${riskSlug(activeRegion.risk_level)}`}>
                {activeRegion.risk_level}
              </div>
            </div>

            <div className="dossier-stats-grid">
              <div className="dossier-stat">
                <span className="stat-label">Latest Month Cases</span>
                <div className="stat-val">
                  {activeRegion.has_data || activeRegion.is_simulated ? activeRegion.projected_cases : 'No data'}
                </div>
                <small>{activeRegion.last_observed_month || 'No regional series'}</small>
              </div>

              <div className="dossier-stat">
                <span className="stat-label">Total Confirmed</span>
                <div className="stat-val">{activeRegion.confirmed_cases_total || 0}</div>
                <small>{activeRegion.months_observed || 0} months observed</small>
              </div>

              <div className="dossier-stat">
                <span className="stat-label">Classical Z-Score</span>
                <div className="stat-val text-zscore">
                  {activeRegion.z_score != null ? `Z ${Number(activeRegion.z_score).toFixed(2)}` : 'N/A'}
                </div>
                <small>Data source: {activeRegion.data_source}</small>
              </div>

              <div className="dossier-stat">
                <span className="stat-label">Modified Z-Score</span>
                <div className="stat-val">
                  {activeRegion.modified_z_score != null ? Number(activeRegion.modified_z_score).toFixed(2) : 'N/A'}
                </div>
                <small>{activeRegion.status}</small>
              </div>
            </div>

            {(activeRegion.sentinel_hospitals || []).length > 0 && (
              <div className="dossier-section">
                <div className="section-title"><span>Reporting Sites in Dataset</span></div>
                <div className="hospitals-chip-list">
                  {activeRegion.sentinel_hospitals.map((h, i) => (
                    <div key={i} className="hospital-chip">
                      <div><strong>{h}</strong></div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="dossier-section directive-section">
              <div className="section-title text-directive"><span>Computed Surveillance Summary</span></div>
              <div className="directive-quote-box">
                <p>{activeRegion.public_health_directive}</p>
              </div>
            </div>

            <div className="dossier-actions">
              <button
                className="btn primary dossier-cta-btn"
                onClick={() => onSelectForScreening && onSelectForScreening(activeRegion)}
              >
                Run Patient Intake for {activeRegion.name} →
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Districts Table */}
      <article className="card panel map-table-panel">
        <div className="panel-head">
          <div>
            <h2>City Surveillance Matrix</h2>
            <p>Showing {filteredRegions.length} of {regions.length} monitored cities</p>
          </div>
          <div className="table-filter-stats">
            <span className="badge">With Data: {metrics.withDataCount}</span>
            <span className="badge typhoid">Typhoid: {metrics.typhoidCount}</span>
            <span className="badge critical">Critical: {metrics.criticalCount}</span>
          </div>
        </div>

        <div className="table-wrap">
          <table className="map-districts-table">
            <thead>
              <tr>
                <th>City</th>
                <th>Province</th>
                <th>Disease</th>
                <th>Risk Level</th>
                <th>Latest Mo</th>
                <th>Total Confirmed</th>
                <th>Z-Score</th>
                <th>Modified-Z</th>
                <th>Source</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filteredRegions.map(r => (
                <tr
                  key={r.id}
                  className={`table-row ${r.id === activeRegion?.id ? 'active-row' : ''}`}
                  onClick={() => setSelectedId(r.id)}
                  style={{ cursor: 'pointer' }}
                >
                  <td><strong>{r.name}</strong></td>
                  <td>{r.province}</td>
                  <td>{r.primary_disease}</td>
                  <td><span className={`badge ${riskSlug(r.risk_level)}`}>{r.risk_level}</span></td>
                  <td>{r.has_data || r.is_simulated ? r.projected_cases : 'No data'}</td>
                  <td>{r.confirmed_cases_total || 0}</td>
                  <td>{r.z_score != null ? Number(r.z_score).toFixed(2) : '—'}</td>
                  <td>{r.modified_z_score != null ? Number(r.modified_z_score).toFixed(2) : '—'}</td>
                  <td><small>{r.is_simulated ? 'SIMULATED' : r.data_source}</small></td>
                  <td>
                    <button
                      className="btn small view-btn"
                      onClick={(e) => { e.stopPropagation(); setSelectedId(r.id); }}
                    >
                      Focus
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>
    </div>
  );
}
