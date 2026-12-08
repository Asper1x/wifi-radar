(() => {
  "use strict";

  const NUM_SC = 52;
  const HISTORY_LEN = 300;

  const mainViewportFrame = document.getElementById("mainViewportFrame");
  const waterfallCanvas = document.getElementById("waterfallCanvas");
  const seismoCanvas = document.getElementById("seismoCanvas");
  const profileCanvas = document.getElementById("profileCanvas");

  const viewportTitle = document.getElementById("viewportTitle");
  const waterfallSubtitle = document.getElementById("waterfallSubtitle");
  const colorbarLegend = document.getElementById("colorbarLegend");
  const orbitHint = document.getElementById("orbitHint");
  const locatorDock = document.getElementById("locatorDock");
  const dockButtons = Array.from(document.querySelectorAll(".dock-btn[data-zone]"));
  const clearMapBtn = document.getElementById("clearMapBtn");
  const spyModeBtn = document.getElementById("spyModeBtn");
  const spyExitBtn = document.getElementById("spyExitBtn");
  const trainFullscreenBtn = document.getElementById("trainFullscreenBtn");
  const dockTrainFsBtn = document.getElementById("dockTrainFsBtn");
  const trainFsBar = document.getElementById("trainFsBar");
  const trainFsExitBtn = document.getElementById("trainFsExitBtn");
  const fsRecToggleBtn = document.getElementById("fsRecToggleBtn");
  const fsCoachHint = document.getElementById("fsCoachHint");
  const fsReadyPct = document.getElementById("fsReadyPct");
  const fsVisitedBar = document.getElementById("fsVisitedBar");
  const fsReadyBar = document.getElementById("fsReadyBar");
  const fsVisitedPct = document.getElementById("fsVisitedPct");
  const fsColdSub = document.getElementById("fsColdSub");
  const fsSpeedVal = document.getElementById("fsSpeedVal");
  const fsPaceSub = document.getElementById("fsPaceSub");
  const fsDurVal = document.getElementById("fsDurVal");
  const fsFramesSub = document.getElementById("fsFramesSub");
  const fsCamVal = document.getElementById("fsCamVal");
  const fsObsSub = document.getElementById("fsObsSub");
  const zoneFallbackBtn = document.getElementById("zoneFallbackBtn");
  const ghostToggleBtn = document.getElementById("ghostToggleBtn");
  const obstaclesToggleBtn = document.getElementById("obstaclesToggleBtn");
  const devicesPanelBtn = document.getElementById("devicesPanelBtn");
  const devicesDock = document.getElementById("devicesDock");
  const devSourceBadge = document.getElementById("devSourceBadge");
  const devStatusNote = document.getElementById("devStatusNote");
  const autoPlaceBtn = document.getElementById("autoPlaceBtn");
  const liveRfPlaceBtn = document.getElementById("liveRfPlaceBtn");
  const rfShadowToggleBtn = document.getElementById("rfShadowToggleBtn");
  const swapTxRxBtn = document.getElementById("swapTxRxBtn");
  const resetDevicesBtn = document.getElementById("resetDevicesBtn");
  const trainingDock = document.getElementById("trainingDock");
  const trainViewBtns = Array.from(document.querySelectorAll(".dock-btn[data-train-view]"));
  const trainScopeBtns = Array.from(document.querySelectorAll(".dock-btn[data-train-scope]"));

  const sideTabBtns = Array.from(document.querySelectorAll(".side-tab[data-sidetab]"));
  const sidePaneMonitor = document.getElementById("sidePaneMonitor");
  const sidePaneRecording = document.getElementById("sidePaneRecording");
  const recTabDot = document.getElementById("recTabDot");
  const camStatusPill = document.getElementById("camStatusPill");
  const sessionNameInput = document.getElementById("sessionNameInput");
  const emptySessionCheck = document.getElementById("emptySessionCheck");
  const trimEndsInput = document.getElementById("trimEndsInput");
  const recToggleBtn = document.getElementById("recToggleBtn");
  const recFeedback = document.getElementById("recFeedback");
  const recFramesVal = document.getElementById("recFramesVal");
  const recLabelRateVal = document.getElementById("recLabelRateVal");
  const recValidPctVal = document.getElementById("recValidPctVal");
  const recDurVal = document.getElementById("recDurVal");
  const recCoveragePct = document.getElementById("recCoveragePct");
  const coverageCanvas = document.getElementById("coverageCanvas");
  const coverageFrame = coverageCanvas ? coverageCanvas.parentElement : null;
  const sessionListEl = document.getElementById("sessionList");
  const refreshSessionsBtn = document.getElementById("refreshSessionsBtn");
  const openBigTrainingBtn = document.getElementById("openBigTrainingBtn");
  const sideCovBtns = Array.from(document.querySelectorAll(".mini-seg-btn[data-side-cov]"));
  const sideScopeBtns = Array.from(document.querySelectorAll(".mini-seg-btn[data-side-scope]"));

  const recPaceBadge = document.getElementById("recPaceBadge");
  const recCoachHint = document.getElementById("recCoachHint");
  const recReadyCovVal = document.getElementById("recReadyCovVal");
  const recVisitedBar = document.getElementById("recVisitedBar");
  const recReadyBar = document.getElementById("recReadyBar");
  const recVisitedText = document.getElementById("recVisitedText");
  const recColdCellsText = document.getElementById("recColdCellsText");
  const recGoalDurVal = document.getElementById("recGoalDurVal");
  const recDurBar = document.getElementById("recDurBar");
  const recSpeedVal = document.getElementById("recSpeedVal");
  const recObstaclesVal = document.getElementById("recObstaclesVal");
  const recMatchedSessVal = document.getElementById("recMatchedSessVal");
  const recCalibHashVal = document.getElementById("recCalibHashVal");

  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const simBadge = document.getElementById("simBadge");
  const simWaveBtn = document.getElementById("simWaveBtn");
  const soundBtn = document.getElementById("soundBtn");
  const snapshotBtn = document.getElementById("snapshotBtn");
  const freezeBtn = document.getElementById("freezeBtn");
  const calibrateBtn = document.getElementById("calibrateBtn");
  const calibrateLabel = document.getElementById("calibrateLabel");
  const calProgressFill = document.getElementById("calProgressFill");
  const resetCalBtn = document.getElementById("resetCalBtn");
  const calStatusPill = document.getElementById("calStatusPill");
  const connectionBanner = document.getElementById("connectionBanner");
  const noSignalOverlay = document.getElementById("noSignalOverlay");

  const sensitivitySlider = document.getElementById("sensitivitySlider");
  const sensitivityOut = document.getElementById("sensitivityOut");
  const smoothingSlider = document.getElementById("smoothingSlider");
  const smoothingOut = document.getElementById("smoothingOut");

  const inlineMotionVal = document.getElementById("inlineMotionVal");
  const inlineThresholdVal = document.getElementById("inlineThresholdVal");
  const metricRate = document.getElementById("metricRate");
  const metricRssi = document.getElementById("metricRssi");
  const metricPeak = document.getElementById("metricPeak");
  const metricTotal = document.getElementById("metricTotal");
  const metricMac = document.getElementById("metricMac");
  const txListEl = document.getElementById("txList");
  const txCountPill = document.getElementById("txCountPill");
  const sourceFooterEl = document.getElementById("sourceFooter");
  let lastTxListSignature = "";
  const segButtons = Array.from(document.querySelectorAll(".seg-btn[data-mode]"));
  const detectButtons = Array.from(document.querySelectorAll(".detect-btn[data-detect]"));
  const detectModeHint = document.getElementById("detectModeHint");

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const COLOR_LUT = new Uint8ClampedArray(256 * 3);
  (function buildColorLUT() {
    const stops = [
      [0.0, [11, 21, 38]],
      [0.24, [21, 67, 114]],
      [0.52, [22, 138, 173]],
      [0.78, [244, 162, 38]],
      [1.0, [255, 247, 230]],
    ];
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = stops[0];
      let s1 = stops[stops.length - 1];
      for (let j = 0; j < stops.length - 1; j++) {
        if (t >= stops[j][0] && t <= stops[j + 1][0]) {
          s0 = stops[j];
          s1 = stops[j + 1];
          break;
        }
      }
      const span = s1[0] - s0[0] || 1;
      const u = (t - s0[0]) / span;
      COLOR_LUT[i * 3 + 0] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * u);
      COLOR_LUT[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * u);
      COLOR_LUT[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * u);
    }
  })();

  function lutColor(val, alpha) {
    const idx = Math.min(255, Math.max(0, Math.round(val * 255))) * 3;
    return `rgba(${COLOR_LUT[idx]},${COLOR_LUT[idx + 1]},${COLOR_LUT[idx + 2]},${alpha})`;
  }

  const waterfallDelta = new Float32Array(HISTORY_LEN * NUM_SC);
  const waterfallAmp = new Float32Array(HISTORY_LEN * NUM_SC);
  const motionHistory = new Float32Array(HISTORY_LEN);
  const thresholdHistory = new Float32Array(HISTORY_LEN);

  const liveDeltaSmooth = new Float32Array(NUM_SC);
  const liveSignedShift = new Float32Array(NUM_SC);

  let writePos = 0;
  let filledCount = 0;
  let frozen = false;
  let viewMode = "locator";
  let isSpyMode = false;
  let isTrainFullscreen = false;
  let showZoneFallback = false;
  let showGhostMarker = true;
  let showObstacles = true;
  let showDevicesDock = false;
  let showRfShadow = false;
  let deviceLayoutState = null;
  let deviceHeatmaps = null;
  let draggingDeviceId = null;
  let roomProjCtx = null;
  let lastDeviceHitTargets = [];
  let lastCov2DBox = null;
  let trainingLayout = "split";
  let trainingScope = "combined";
  let sideCoverageView = "2d";
  let activeSideTab = "monitor";
  let liveErrorEma = null;
  let coverageData = {
    cols: 13,
    rows: 10,
    grid: null,
    combinedGrid: null,
    roomW: 4.0,
    roomD: 3.0,
    cellSizeM: 0.30,
    savedSessionsMatched: 0,
    savedDurationS: 0,
    inferredObstacles: [],
    liveTrail: [],
    liveSpeedMps: 0,
  };
  let floorMapData = {
    cols: 0,
    rows: 0,
    roomW: 4.0,
    roomD: 3.0,
    occupancy: [],
    obstacles: [],
    walkablePct: 0,
    source: "none",
  };
  let lastDatasetPollMs = 0;
  let latestSnap = null;
  let settingsSyncTimer = null;
  let userDraggingSlider = false;

  let radarSweep = 0;
  let smoothTargetX = null;
  let smoothTargetY = null;
  let targetHeading = -Math.PI * 0.5;
  let targetWalkPhase = 0;
  let targetSpeed = 0;
  let targetOpacity = 0;
  const targetTrail = [];
  let lastZoneHitRects = [];
  let lastRecState = "idle";

  const DEFAULT_CAM = { yaw: -0.34, pitch: 0.27, zoom: 1.0 };
  const cam = {
    yaw: DEFAULT_CAM.yaw,
    pitch: DEFAULT_CAM.pitch,
    zoom: DEFAULT_CAM.zoom,
    targetYaw: DEFAULT_CAM.yaw,
    targetPitch: DEFAULT_CAM.pitch,
    targetZoom: DEFAULT_CAM.zoom,
    dragging: false,
    userInteracted: false,
    lastX: 0,
    lastY: 0,
  };

  const DEFAULT_ROOM_CAM = { yaw: -0.34, pitch: 0.46, zoom: 1.04 };
  const roomCam = {
    yaw: DEFAULT_ROOM_CAM.yaw,
    pitch: DEFAULT_ROOM_CAM.pitch,
    zoom: DEFAULT_ROOM_CAM.zoom,
    targetYaw: DEFAULT_ROOM_CAM.yaw,
    targetPitch: DEFAULT_ROOM_CAM.pitch,
    targetZoom: DEFAULT_ROOM_CAM.zoom,
    dragging: false,
    downX: 0,
    downY: 0,
    dragMoved: false,
    lastX: 0,
    lastY: 0,
  };

  const DEFAULT_TRAIN_CAM = { yaw: -0.46, pitch: 0.58, zoom: 1.02 };
  const trainCam = {
    yaw: DEFAULT_TRAIN_CAM.yaw,
    pitch: DEFAULT_TRAIN_CAM.pitch,
    zoom: DEFAULT_TRAIN_CAM.zoom,
    targetYaw: DEFAULT_TRAIN_CAM.yaw,
    targetPitch: DEFAULT_TRAIN_CAM.pitch,
    targetZoom: DEFAULT_TRAIN_CAM.zoom,
    dragging: false,
    lastX: 0,
    lastY: 0,
  };

  let simPhase = 0;
  let wavePulsePhase = 0;
  let lastFrameTs = performance.now();

  let soundEnabled = false;
  let audioCtx = null;
  let sonarOsc = null;
  let sonarGain = null;

  function setSoundEnabled(enable) {
    soundEnabled = enable;
    soundBtn.setAttribute("aria-pressed", String(enable));
    soundBtn.textContent = enable ? "Sound On" : "Sound Off";
    if (enable) {
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!audioCtx) {
          audioCtx = new AudioCtx();
          sonarOsc = audioCtx.createOscillator();
          sonarGain = audioCtx.createGain();
          sonarOsc.type = "sine";
          sonarOsc.frequency.value = 260;
          sonarGain.gain.value = 0.0;
          sonarOsc.connect(sonarGain);
          sonarGain.connect(audioCtx.destination);
          sonarOsc.start();
        }
        if (audioCtx.state === "suspended") {
          audioCtx.resume();
        }
      } catch (_err) {
        soundEnabled = false;
        soundBtn.setAttribute("aria-pressed", "false");
        soundBtn.textContent = "Sound Off";
      }
    } else if (sonarGain && audioCtx) {
      sonarGain.gain.setTargetAtTime(0.0, audioCtx.currentTime, 0.05);
    }
  }

  function updateSonarAudio(snap) {
    if (!soundEnabled || !audioCtx || !sonarGain || !sonarOsc) return;
    const now = audioCtx.currentTime;
    if (!snap || !snap.signal_active || snap.calibrating || frozen) {
      sonarGain.gain.setTargetAtTime(0.0, now, 0.08);
      return;
    }
    const thr = snap.threshold || 2.0;
    const motion = snap.motion || 0;
    if (motion >= thr) {
      const excess = Math.min(1.0, (motion - thr) / Math.max(thr * 2.2, 2.0));
      const freq = 260 + excess * 420;
      const gain = 0.025 + excess * 0.065;
      sonarOsc.frequency.setTargetAtTime(freq, now, 0.05);
      sonarGain.gain.setTargetAtTime(gain, now, 0.05);
    } else {
      sonarGain.gain.setTargetAtTime(0.0, now, 0.08);
    }
  }

  const offscreen = document.createElement("canvas");
  offscreen.width = HISTORY_LEN;
  offscreen.height = NUM_SC;
  const offCtx = offscreen.getContext("2d");
  const offImg = offCtx.createImageData(HISTORY_LEN, NUM_SC);

  const STATE_LABELS = {
    no_signal: "No Signal",
    calibrating: "Calibrating Room...",
    calm: "Room Calm",
    motion: "Motion Detected",
    strong_motion: "Strong Motion",
  };

  function setText(el, val) {
    const str = String(val);
    if (el && el.textContent !== str) {
      el.textContent = str;
    }
  }

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { width: rect.width, height: rect.height, dpr };
  }

  function pushSample(snap) {
    const offset = writePos * NUM_SC;
    const delta = snap.delta || [];
    const amp = snap.amp || [];

    for (let i = 0; i < NUM_SC; i++) {
      waterfallDelta[offset + i] = delta[i] || 0;
      const aNorm = Math.min(1, Math.max(0, ((amp[i] || 0) - 0.04) / 0.22));
      waterfallAmp[offset + i] = aNorm;
    }
    motionHistory[writePos] = snap.motion || 0;
    thresholdHistory[writePos] = snap.threshold || 2.0;

    writePos = (writePos + 1) % HISTORY_LEN;
    if (filledCount < HISTORY_LEN) filledCount++;
  }

  function updateHUD(snap) {
    statusDot.dataset.state = snap.state;
    setText(statusText, frozen ? "Frame Frozen" : (STATE_LABELS[snap.state] || snap.state));

    noSignalOverlay.hidden = Boolean(snap.signal_active);

    if (snap.sim_mode) {
      simBadge.hidden = false;
      simWaveBtn.hidden = false;
    }

    if (snap.calibrating) {
      calibrateBtn.classList.add("is-calibrating");
      const pct = Math.round((snap.cal_progress || 0) * 100);
      const nextWidth = `${pct}%`;
      if (calProgressFill.style.width !== nextWidth) {
        calProgressFill.style.width = nextWidth;
      }
      setText(calibrateLabel, `Hold still... ${pct}%`);
    } else {
      calibrateBtn.classList.remove("is-calibrating");
      if (calProgressFill.style.width !== "0%") {
        calProgressFill.style.width = "0%";
      }
      setText(calibrateLabel, "Calibrate Room");
    }

    if (snap.calibrated) {
      setText(calStatusPill, "Calibrated");
      calStatusPill.classList.add("is-calibrated");
    } else {
      setText(calStatusPill, "Auto Baseline");
      calStatusPill.classList.remove("is-calibrated");
    }

    setText(inlineMotionVal, `${(snap.motion || 0).toFixed(2)} σ`);
    setText(inlineThresholdVal, `${(snap.threshold || 0).toFixed(2)} σ`);

    setText(metricRate, `${snap.pkt_rate || 0} Hz`);
    setText(metricRssi, snap.signal_active && snap.rssi ? `${snap.rssi} dBm` : "— dBm");
    setText(metricPeak, `${(snap.peak_motion || 0).toFixed(2)} σ`);
    setText(metricTotal, (snap.total_packets || 0).toLocaleString("en-US"));
    setText(metricMac, snap.mac ? snap.mac : "Waiting...");

    const txs = Array.isArray(snap.transmitters) ? snap.transmitters : [];
    if (txs.length >= 2) {
      const activeCnt = txs.filter((t) => t && t.active).length;
      if (txCountPill) {
        txCountPill.hidden = false;
        txCountPill.textContent = `${activeCnt}/${txs.length} TX`;
        txCountPill.classList.toggle("is-all-active", activeCnt === txs.length);
      }
      if (sourceFooterEl) sourceFooterEl.hidden = true;
      if (txListEl) {
        txListEl.hidden = false;
        const sig = txs
          .map((t) => `${t.id}:${t.mac}:${t.name}:${t.active ? 1 : 0}:${t.pkt_rate}:${t.rssi}`)
          .join("|");
        if (sig !== lastTxListSignature) {
          lastTxListSignature = sig;
          txListEl.textContent = "";
          for (const t of txs) {
            const row = document.createElement("div");
            row.className = `tx-row${t.active ? "" : " is-offline"}`;

            const left = document.createElement("div");
            left.className = "tx-row-left";
            const dot = document.createElement("span");
            dot.className = `tx-dot is-tx${Math.min(3, Math.max(0, Number(t.id || 0)))}`;
            const meta = document.createElement("div");
            meta.className = "tx-meta";
            const nameEl = document.createElement("span");
            nameEl.className = "tx-name";
            nameEl.textContent = t.name || `TX${Number(t.id || 0) + 1}`;
            const macEl = document.createElement("span");
            macEl.className = "tx-mac";
            macEl.textContent = t.mac || "—";
            meta.appendChild(nameEl);
            meta.appendChild(macEl);
            left.appendChild(dot);
            left.appendChild(meta);

            const stats = document.createElement("div");
            stats.className = "tx-stats";
            const rateEl = document.createElement("span");
            rateEl.className = "tx-rate";
            rateEl.textContent = `${t.pkt_rate || 0} Hz`;
            const rssiEl = document.createElement("span");
            rssiEl.className = "tx-rssi";
            rssiEl.textContent = t.active && t.rssi ? `${t.rssi} dBm` : "waiting";
            stats.appendChild(rateEl);
            stats.appendChild(rssiEl);

            row.appendChild(left);
            row.appendChild(stats);
            txListEl.appendChild(row);
          }
        }
      }
    } else {
      if (txCountPill) txCountPill.hidden = true;
      if (txListEl) txListEl.hidden = true;
      if (sourceFooterEl) sourceFooterEl.hidden = false;
      lastTxListSignature = "";
    }

    if (!userDraggingSlider) {
      if (typeof snap.sensitivity_sigma === "number") {
        sensitivitySlider.value = snap.sensitivity_sigma.toFixed(1);
        sensitivityOut.textContent = `${snap.sensitivity_sigma.toFixed(1)} σ`;
      }
      if (typeof snap.ema_alpha === "number") {
        smoothingSlider.value = snap.ema_alpha.toFixed(2);
        smoothingOut.textContent = snap.ema_alpha.toFixed(2);
      }
    }

    if (snap.detect_mode) {
      syncDetectModeUI(snap.detect_mode);
    }

    if (snap.locator) {
      updateLocatorDock(snap.locator);
    }
    if (snap.dataset) {
      updateRecordingHUD(snap.dataset);
    }
    if (snap.devices) {
      syncDeviceLayoutUI(snap.devices);
    }

    updateSonarAudio(snap);
  }

  async function pollDeviceLayout() {
    try {
      const res = await fetch("/api/devices", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (data && data.devices) {
        if (data.heatmaps) {
          deviceHeatmaps = data.heatmaps;
        }
        syncDeviceLayoutUI(data);
      }
    } catch (_err) {

    }
  }

  function getVisibleTxInfo() {
    const txArr = latestSnap && Array.isArray(latestSnap.transmitters) ? latestSnap.transmitters : [];
    const cfgLinks =
      latestSnap && Array.isArray(latestSnap.configured_links) && latestSnap.configured_links.length > 0
        ? latestSnap.configured_links.map((s) => String(s).toLowerCase())
        : deviceLayoutState && Array.isArray(deviceLayoutState.configured_links) && deviceLayoutState.configured_links.length > 0
        ? deviceLayoutState.configured_links.map((s) => String(s).toLowerCase())
        : txArr.map((t) => String(t.link_id || "").toLowerCase()).filter(Boolean);

    const hasExplicit = Boolean(
      (latestSnap && latestSnap.explicit_tx_filter) ||
        (deviceLayoutState && deviceLayoutState.explicit_tx_filter)
    );

    const showPico = cfgLinks.length > 0 ? cfgLinks.some((id) => id !== "esp32") : !hasExplicit;
    const showEsp32 = cfgLinks.includes("esp32");
    const picoInfo = txArr.find((t) => t && String(t.link_id || "").toLowerCase() !== "esp32") || null;
    const esp32Info = txArr.find((t) => t && String(t.link_id || "").toLowerCase() === "esp32") || null;
    return {
      txArr,
      cfgLinks,
      showPico,
      showEsp32,
      hasBoth: showPico && showEsp32,
      picoInfo,
      esp32Info,
    };
  }

  function syncDeviceLayoutUI(devData) {
    if (!devData || !devData.devices) return;
    if (draggingDeviceId) return;
    const prevSource = deviceLayoutState ? deviceLayoutState.source : null;
    const prevUpd = deviceLayoutState ? deviceLayoutState.updated_at : 0;
    deviceLayoutState = devData;
    if (devData.heatmaps) {
      deviceHeatmaps = devData.heatmaps;
    } else if (!devData.has_heatmaps) {
      deviceHeatmaps = null;
    } else if (devData.has_heatmaps && !deviceHeatmaps && (prevSource !== devData.source || prevUpd !== devData.updated_at)) {
      pollDeviceLayout();
    }

    const visTx = getVisibleTxInfo();
    const src = devData.source || "default";
    if (devSourceBadge) {
      devSourceBadge.dataset.source = src;
      let badgeTxt = "DEFAULT";
      if (src === "tomography") {
        badgeTxt = visTx.hasBoth && devData.n_tx_used >= 2 ? "AUTO 2-TX TOMOGRAPHY" : "AUTO 1-TX TOMOGRAPHY";
      } else if (src === "live_rf") {
        badgeTxt = visTx.hasBoth && devData.n_tx_used >= 2 ? "AUTO LIVE 2-TX RF" : "AUTO LIVE RF";
      } else if (src === "manual") {
        badgeTxt = "MANUAL";
      }
      setText(devSourceBadge, badgeTxt);
    }

    if (devStatusNote) {
      const d = devData.devices;
      const rx = d.rx || { x: 0, y: 0 };
      const pc = d.pico || { x: 0, y: 0 };
      const es = d.esp32 || { x: 0, y: 0 };
      const parts = [`RX (${Number(rx.x).toFixed(2)}, ${Number(rx.y).toFixed(2)})`];
      if (visTx.showPico) {
        parts.push(`Pico (${Number(pc.x).toFixed(2)}, ${Number(pc.y).toFixed(2)})`);
      }
      if (visTx.showEsp32) {
        parts.push(`ESP32 (${Number(es.x).toFixed(2)}, ${Number(es.y).toFixed(2)})`);
      }
      const coordTxt = `${parts.join(" · ")} m`;
      const hint = showDevicesDock ? " · Drag nodes to adjust" : "";
      setText(devStatusNote, `${coordTxt}${hint}`);
    }

    if (swapTxRxBtn) {

      swapTxRxBtn.hidden = Boolean(visTx.hasBoth && devData.rx_disambiguated && src === "tomography");
    }
    if (rfShadowToggleBtn) {
      rfShadowToggleBtn.disabled = !devData.has_heatmaps && !deviceHeatmaps;
      rfShadowToggleBtn.setAttribute("aria-pressed", String(showRfShadow && !rfShadowToggleBtn.disabled));
    }
  }

  function getDeviceRoomCoords(roomW, roomD) {
    const rw = Math.max(0.5, Number(roomW) || 4.0);
    const rd = Math.max(0.5, Number(roomD) || 3.0);
    const fallback = {
      rx: { x: Math.max(0.1, rw - 0.18), y: rd * 0.5, z: 0.44 },
      pico: { x: Math.min(rw - 0.1, 0.18), y: rd * 0.5, z: 0.44 },
      esp32: { x: rw * 0.5, y: Math.min(rd - 0.1, 0.18), z: 0.44 },
    };
    if (!deviceLayoutState || !deviceLayoutState.devices) {
      return fallback;
    }
    const srcRw = Math.max(0.5, Number(deviceLayoutState.room_w) || rw);
    const srcRd = Math.max(0.5, Number(deviceLayoutState.room_d) || rd);
    const sx = Math.abs(srcRw - rw) > 0.05 ? rw / srcRw : 1.0;
    const sy = Math.abs(srcRd - rd) > 0.05 ? rd / srcRd : 1.0;
    const out = {};
    for (const k of ["rx", "pico", "esp32"]) {
      const src = deviceLayoutState.devices[k] || fallback[k];
      out[k] = {
        x: Math.max(0, Math.min(rw, Number(src.x) * sx)),
        y: Math.max(0, Math.min(rd, Number(src.y) * sy)),
        z: Math.max(0.1, Math.min(2.0, Number(src.z || 0.44))),
      };
    }
    return out;
  }

  function screenToRoomMeters3D(mx, my) {
    if (!roomProjCtx) return null;
    const { proj, roomW, roomD, ROOM_HX, ROOM_HZ } = roomProjCtx;
    let wx = 0.0;
    let wz = 0.0;
    const wy = 0.44;
    for (let it = 0; it < 5; it++) {
      const p0 = proj(wx, wy, wz);
      const ex = mx - p0.sx;
      const ey = my - p0.sy;
      if (ex * ex + ey * ey < 0.25) break;
      const eps = 0.02;
      const px = proj(wx + eps, wy, wz);
      const pz = proj(wx, wy, wz + eps);
      const j11 = (px.sx - p0.sx) / eps;
      const j21 = (px.sy - p0.sy) / eps;
      const j12 = (pz.sx - p0.sx) / eps;
      const j22 = (pz.sy - p0.sy) / eps;
      const det = j11 * j22 - j12 * j21;
      if (Math.abs(det) < 1e-6) break;
      wx += (j22 * ex - j12 * ey) / det;
      wz += (-j21 * ex + j11 * ey) / det;
    }
    const xM = Math.max(0, Math.min(roomW, ((wx + ROOM_HX) / (ROOM_HX * 2)) * roomW));
    const yM = Math.max(0, Math.min(roomD, ((wz + ROOM_HZ) / (ROOM_HZ * 2)) * roomD));
    return { x: Number(xM.toFixed(2)), y: Number(yM.toFixed(2)) };
  }

  function updateRecordingHUD(ds) {
    const active = Boolean(ds.active);
    if (recTabDot) recTabDot.hidden = !active;
    if (camStatusPill) {
      const online = Boolean(ds.camera_connected);
      camStatusPill.dataset.online = String(online);
      setText(camStatusPill, online ? "Camera ON" : "Camera OFF");
    }
    if (recToggleBtn) {
      recToggleBtn.dataset.recording = String(active);
      setText(recToggleBtn, active ? "Stop & Save .npz" : "Start Recording Session");
    }
    if (fsRecToggleBtn) {
      fsRecToggleBtn.dataset.recording = String(active);
      setText(fsRecToggleBtn, active ? "Stop & Save .npz" : "Start Recording");
    }
    setText(recFramesVal, Number(ds.csi_frames || 0).toLocaleString("en-US"));
    setText(recLabelRateVal, `${ds.label_rate_hz || 0} Hz`);
    setText(recValidPctVal, `${Number(ds.valid_pct || 0).toFixed(1)}%`);
    setText(recDurVal, `${Number(ds.duration_s || 0).toFixed(1)} s`);
    if (typeof ds.live_speed_mps === "number") {
      coverageData.liveSpeedMps = ds.live_speed_mps;
    }
    if (ds.room_width_m > 0.1 && ds.room_depth_m > 0.1) {
      coverageData.roomW = ds.room_width_m;
      coverageData.roomD = ds.room_depth_m;
    }

    updateTrainingCoachUI(ds);

    const nowMs = performance.now();
    if ((activeSideTab === "recording" || viewMode === "training" || active) && nowMs - lastDatasetPollMs > 950) {
      lastDatasetPollMs = nowMs;
      pollDatasetDetails();
    }
  }

  async function pollFloorMap() {
    try {
      const res = await fetch("/api/floor-map", { cache: "no-store" });
      if (!res.ok) return;
      const fm = await res.json();
      if (fm && typeof fm === "object") {
        floorMapData = {
          cols: fm.cols || 0,
          rows: fm.rows || 0,
          roomW: fm.room_width_m || 4.0,
          roomD: fm.room_depth_m || 3.0,
          occupancy: Array.isArray(fm.occupancy) ? fm.occupancy : [],
          obstacles: Array.isArray(fm.obstacles) ? fm.obstacles : [],
          walkablePct: Number(fm.walkable_pct || 0),
          source: fm.source || "none",
        };
      }
    } catch (_err) {

    }
  }

  function getActiveObstacles(rw, rd) {
    if (
      floorMapData.obstacles &&
      floorMapData.obstacles.length > 0 &&
      Math.abs((floorMapData.roomW || rw) - rw) <= 0.25 &&
      Math.abs((floorMapData.roomD || rd) - rd) <= 0.25
    ) {
      return {
        obstacles: floorMapData.obstacles,
        cols: floorMapData.cols || coverageData.cols,
        rows: floorMapData.rows || coverageData.rows,
        source: floorMapData.source || "model",
      };
    }
    if (coverageData.inferredObstacles && coverageData.inferredObstacles.length > 0) {
      return {
        obstacles: coverageData.inferredObstacles,
        cols: coverageData.cols,
        rows: coverageData.rows,
        source: "sessions",
      };
    }
    return { obstacles: [], cols: coverageData.cols, rows: coverageData.rows, source: "none" };
  }

  function getActiveCoverageGrid() {
    const useCombined =
      trainingScope === "combined" &&
      Array.isArray(coverageData.combinedGrid) &&
      coverageData.combinedGrid.length > 0;
    const grid = useCombined ? coverageData.combinedGrid : coverageData.grid;
    const cols = coverageData.cols || 13;
    const rows = coverageData.rows || 10;
    return { grid, cols, rows, isCombined: useCombined };
  }

  function computeCoverageStats(grid, cols, rows, rw, rd, obsInfo) {
    const obsSet = new Set();
    if (obsInfo && obsInfo.obstacles && obsInfo.cols === cols && obsInfo.rows === rows) {
      for (const o of obsInfo.obstacles) {
        if (Array.isArray(o.cells)) {
          for (const rc of o.cells) obsSet.add(`${rc[0]},${rc[1]}`);
        }
      }
    }
    let walkableCells = 0;
    let visitedCells = 0;
    let readyCells = 0;
    let coldZero = 0;
    let coldLow = 0;
    let bestTarget = null;
    let bestScore = Infinity;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const isObs = obsSet.has(`${r},${c}`);
        if (isObs) continue;
        walkableCells++;
        const cnt = grid && grid[r] ? grid[r][c] || 0 : 0;
        if (cnt > 0) visitedCells++;
        if (cnt >= 20) readyCells++;
        else if (cnt === 0) coldZero++;
        else coldLow++;

        if (cnt < 20) {

          let nbCnt = cnt;
          let nbN = 1;
          for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
            const nr = r + dr;
            const nc = c + dc;
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !obsSet.has(`${nr},${nc}`)) {
              nbCnt += grid && grid[nr] ? grid[nr][nc] || 0 : 0;
              nbN++;
            }
          }
          const score = cnt * 2.5 + nbCnt / nbN;
          if (score < bestScore) {
            bestScore = score;
            const mx = ((c + 0.5) / cols) * rw;
            const my = ((r + 0.5) / rows) * rd;
            bestTarget = { r, c, x: mx, y: my, cnt };
          }
        }
      }
    }

    const denom = Math.max(1, walkableCells);
    const visitedPct = Math.round((100 * visitedCells) / denom);
    const readyPct = Math.round((100 * readyCells) / denom);

    let targetZoneText = "";
    if (bestTarget) {
      const fx = bestTarget.x / Math.max(0.1, rw);
      const fy = bestTarget.y / Math.max(0.1, rd);
      const xLabel = fx < 0.35 ? "left edge" : fx > 0.65 ? "right edge" : "center width";
      const yLabel = fy < 0.30 ? "near zone" : fy > 0.70 ? "far zone" : "middle";
      targetZoneText = `${yLabel}, ${xLabel} (${bestTarget.x.toFixed(1)} m, ${bestTarget.y.toFixed(1)} m)`;
    }

    return {
      walkableCells,
      obsSet,
      visitedCells,
      readyCells,
      visitedPct,
      readyPct,
      coldZero,
      coldLow,
      target: bestTarget,
      targetZoneText,
    };
  }

  function updateTrainingCoachUI(ds) {
    const rw = Math.max(0.1, coverageData.roomW || 4.0);
    const rd = Math.max(0.1, coverageData.roomD || 3.0);
    const { grid, cols, rows } = getActiveCoverageGrid();
    const obsInfo = getActiveObstacles(rw, rd);
    const stats = computeCoverageStats(grid, cols, rows, rw, rd, obsInfo);

    setText(recCoveragePct, `${stats.visitedPct}%`);
    setText(recReadyCovVal, `${stats.readyPct}%`);
    if (recVisitedBar) recVisitedBar.style.width = `${stats.visitedPct}%`;
    if (recReadyBar) recReadyBar.style.width = `${stats.readyPct}%`;
    setText(recVisitedText, `Visited: ${stats.visitedPct}% of cells`);
    if (recColdCellsText) {
      setText(
        recColdCellsText,
        stats.coldZero > 0
          ? `Empty: ${stats.coldZero} · Low: ${stats.coldLow}`
          : stats.coldLow > 0
          ? `Need (<20): ${stats.coldLow} cells`
          : "All cells ready!"
      );
    }

    const dur = Number((ds && ds.duration_s) || 0);
    const goalS = 120;
    const durPct = Math.min(100, Math.round((100 * dur) / goalS));
    setText(recGoalDurVal, `${Math.round(dur)} / ${goalS} s`);
    if (recDurBar) recDurBar.style.width = `${durPct}%`;

    const speed = Number((ds && ds.live_speed_mps) || coverageData.liveSpeedMps || 0);
    setText(recSpeedVal, `${speed.toFixed(2)} m/s`);

    const obsList = obsInfo.obstacles || [];
    const obsArea = obsList.reduce((acc, o) => acc + Number(o.area_m2 || 0), 0);
    setText(
      recObstaclesVal,
      obsList.length > 0 ? `${obsList.length} (${obsArea.toFixed(1)} m²)` : "0 (clear)"
    );
    if (recMatchedSessVal) {
      const mCnt = coverageData.savedSessionsMatched || 0;
      const mDur = Math.round(coverageData.savedDurationS || 0);
      setText(recMatchedSessVal, mCnt > 0 ? `${mCnt} (${mDur} s)` : "0");
    }
    if (recCalibHashVal) {
      const h = ds && ds.calibration_hash ? String(ds.calibration_hash).slice(0, 8) : "—";
      setText(recCalibHashVal, h);
    }

    const camOn = Boolean(ds && ds.camera_connected);
    const isRec = Boolean(ds && ds.active);
    const isEmptyMode = Boolean((ds && ds.empty_room) || (emptySessionCheck && emptySessionCheck.checked));
    const trimS = Number((ds && ds.trim_ends_s) || (trimEndsInput ? trimEndsInput.value : 0) || 0);

    let coachTone = "info";
    let coachMsg = "Start recording and walk the room in a snake pattern + diagonals.";
    let paceText = "Waiting";
    let paceLevel = "idle";

    if (isEmptyMode) {
      paceLevel = "info";
      paceText = "Empty Room";
    } else if (!camOn) {
      paceLevel = "warn";
      paceText = "No Camera";
    } else if (speed > 1.35) {
      paceLevel = "warn";
      paceText = "Too Fast";
    } else if (speed >= 0.18) {
      paceLevel = "good";
      paceText = "Ideal Pace";
    } else {
      paceLevel = "info";
      paceText = "Paused / Still";
    }

    if (recPaceBadge) {
      recPaceBadge.dataset.level = paceLevel;
      setText(recPaceBadge, paceText);
    }

    if (isEmptyMode) {
      const cleanDur = Math.max(0, dur - 2 * trimS);
      coachTone = isRec && cleanDur >= 60 ? "good" : "info";
      coachMsg = isRec
        ? `Keep the room empty (±${trimS} s auto-trimmed). Clean recording: ${Math.round(cleanDur)} s.`
        : `Empty room mode: click Start, leave the room, and wait ~90–120 s (±${trimS} s auto-trimmed).`;
    } else if (!camOn) {
      coachTone = "warn";
      coachMsg = "Camera disconnected — run tools/camera_labeler.py on your MacBook.";
    } else if (speed > 1.35) {
      coachTone = "warn";
      coachMsg = `Walking too fast (${speed.toFixed(1)} m/s) — slow down to 0.5–1.0 m/s for crisp 1 s windows.`;
    } else if (stats.readyPct >= 82) {
      coachTone = "good";
      coachMsg = `Great coverage (${stats.readyPct}% ready)! Walk a few diagonals or finish the session.`;
    } else if (stats.target) {
      coachTone = "info";
      const tag = stats.target.cnt === 0 ? "0 samples" : `only ${stats.target.cnt} samples`;
      coachMsg = `Walk to: ${stats.targetZoneText} (${tag}).`;
    }

    if (recCoachHint) {
      recCoachHint.dataset.tone = coachTone;
      setText(recCoachHint, coachMsg);
    }

    if (fsCoachHint) {
      fsCoachHint.dataset.tone = coachTone;
      setText(fsCoachHint, coachMsg);
    }
    setText(fsReadyPct, `${stats.readyPct}%`);
    if (fsVisitedBar) fsVisitedBar.style.width = `${stats.visitedPct}%`;
    if (fsReadyBar) fsReadyBar.style.width = `${stats.readyPct}%`;
    setText(fsVisitedPct, `${stats.visitedPct}%`);
    if (fsColdSub) {
      setText(
        fsColdSub,
        stats.coldZero > 0
          ? `Empty: ${stats.coldZero} · Low: ${stats.coldLow}`
          : stats.coldLow > 0
          ? `Need (<20): ${stats.coldLow}`
          : "All cells ready!"
      );
    }
    setText(fsSpeedVal, `${speed.toFixed(2)} m/s`);
    setText(fsPaceSub, paceText);
    setText(fsDurVal, `${Math.round(dur)} / ${goalS} s`);
    if (fsFramesSub) {
      const nCsi = Number((ds && ds.csi_frames) || 0).toLocaleString("en-US");
      const vPct = Number((ds && ds.valid_pct) || 0).toFixed(0);
      const txs = latestSnap && Array.isArray(latestSnap.transmitters) ? latestSnap.transmitters : [];
      const txTag =
        txs.length >= 2
          ? ` · TX: ${txs.filter((t) => t && t.active).length}/${txs.length}`
          : "";
      setText(fsFramesSub, `CSI: ${nCsi} · Valid: ${vPct}%${txTag}`);
    }
    if (fsCamVal) {
      const rateHz = (ds && ds.label_rate_hz) || 0;
      setText(fsCamVal, camOn ? `ON · ${rateHz} Hz` : "OFF");
    }
    if (fsObsSub) {
      setText(
        fsObsSub,
        obsList.length > 0 ? `Obstacles: ${obsList.length} (${obsArea.toFixed(1)} m²)` : "Obstacles: 0"
      );
    }
  }

  async function pollDatasetDetails() {
    try {
      const res = await fetch("/api/dataset/status", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (data.coverage_grid) {
        coverageData = {
          cols: data.coverage_cols || 13,
          rows: data.coverage_rows || 10,
          grid: data.coverage_grid,
          combinedGrid: data.combined_grid || data.coverage_grid,
          roomW: data.room_width_m || 4.0,
          roomD: data.room_depth_m || 3.0,
          cellSizeM: data.cell_size_m || 0.30,
          savedSessionsMatched: data.saved_sessions_matched || 0,
          savedDurationS: data.saved_duration_s || 0,
          inferredObstacles: Array.isArray(data.inferred_obstacles) ? data.inferred_obstacles : [],
          liveTrail: Array.isArray(data.live_trail) ? data.live_trail : [],
          liveSpeedMps: Number(data.live_speed_mps || 0),
        };
        updateTrainingCoachUI(data);
      }
      if (Array.isArray(data.sessions) && sessionListEl) {
        renderSessionList(data.sessions);
      }
    } catch (_err) {

    }
  }

  function renderSessionList(sessions) {
    if (!sessionListEl) return;
    if (!sessions.length) {
      sessionListEl.innerHTML = '<li class="session-empty">No saved .npz files yet</li>';
      return;
    }
    sessionListEl.innerHTML = sessions
      .slice(0, 10)
      .map((s) => {
        const kb = s.size_bytes >= 1048576
          ? `${(s.size_bytes / 1048576).toFixed(2)} MB`
          : `${Math.max(1, Math.round(s.size_bytes / 1024))} KB`;
        const extra = [];
        if (s.empty_room) extra.push("Empty");
        if (typeof s.duration_s === "number" && s.duration_s > 0) extra.push(`${Math.round(s.duration_s)} s`);
        if (!s.empty_room && typeof s.valid_pct === "number" && s.valid_pct > 0) extra.push(`${Math.round(s.valid_pct)}% valid`);
        extra.push(kb);
        const enc = encodeURIComponent(s.name);
        return (
          `<li class="session-item">` +
          `<div class="session-meta"><span class="session-name">${s.name}.npz</span>` +
          `<span class="session-size">${extra.join(" · ")}</span></div>` +
          `<a class="session-dl" href="/api/dataset/download?session=${enc}" download="${s.name}.npz">Download</a>` +
          `</li>`
        );
      })
      .join("");
  }

  function cellCoverageColor(cnt, isObstacle) {
    if (isObstacle) return "rgba(245, 158, 11, 0.24)";
    if (cnt <= 0) return "rgba(185, 48, 76, 0.22)";
    if (cnt < 20) {
      const u = cnt / 20;
      return `rgba(${Math.round(215 + 25 * u)}, ${Math.round(115 + 55 * u)}, ${Math.round(28 + 18 * u)}, ${0.58 + 0.28 * u})`;
    }
    if (cnt < 60) {
      const u = (cnt - 20) / 40;
      return `rgba(${Math.round(22 - 6 * u)}, ${Math.round(168 + 20 * u)}, ${Math.round(176 - 40 * u)}, 0.86)`;
    }
    return "rgba(16, 185, 129, 0.94)";
  }

  function drawHatchedRect(ctx, x, y, w, h, strokeStyle, spacing) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = 1.2;
    const step = spacing || 7;
    for (let d = -h; d < w + h; d += step) {
      ctx.beginPath();
      ctx.moveTo(x + d, y);
      ctx.lineTo(x + d - h, y + h);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawTagPill(ctx, text, cx, cy, fillBg, textColor, font) {
    ctx.save();
    ctx.font = font || '600 10px "IBM Plex Sans", sans-serif';
    const w = ctx.measureText(text).width + 10;
    const h = 16;
    ctx.fillStyle = fillBg || "rgba(8, 17, 32, 0.82)";
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(cx - w * 0.5, cy - h * 0.5, w, h, 3) : ctx.rect(cx - w * 0.5, cy - h * 0.5, w, h);
    ctx.fill();
    ctx.fillStyle = textColor || "#ffffff";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, cx, cy + 0.5);
    ctx.restore();
  }

  function drawCoverage2D(ctx, boxX, boxY, boxW, boxH, opts) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(boxX, boxY, boxW, boxH);
    ctx.clip();
    const compact = Boolean(opts && opts.compact);
    const rw = Math.max(0.1, coverageData.roomW || 4.0);
    const rd = Math.max(0.1, coverageData.roomD || 3.0);
    const { grid, cols, rows } = getActiveCoverageGrid();
    const obsInfo = getActiveObstacles(rw, rd);
    const stats = computeCoverageStats(grid, cols, rows, rw, rd, obsInfo);

    const padLeft = compact ? 16 : 36;
    const padRight = compact ? 14 : 24;
    const padTop = compact ? 18 : 26;
    const padBottom = compact ? 22 : 30;
    const availW = Math.max(20, boxW - padLeft - padRight);
    const availH = Math.max(20, boxH - padTop - padBottom);
    const scale = Math.min(availW / rw, availH / rd);
    const mapW = rw * scale;
    const mapH = rd * scale;
    const ox = boxX + padLeft + (availW - mapW) * 0.5;
    const oy = boxY + padTop + (availH - mapH) * 0.5;
    const cw = mapW / cols;
    const ch = mapH / rows;

    ctx.fillStyle = "rgba(11, 23, 42, 0.92)";
    ctx.fillRect(ox, oy, mapW, mapH);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cnt = grid && grid[r] ? grid[r][c] || 0 : 0;
        const isObs = showObstacles && stats.obsSet.has(`${r},${c}`);
        const x = ox + c * cw;
        const y = oy + r * ch;
        const innerW = Math.max(1, cw - 1);
        const innerH = Math.max(1, ch - 1);

        ctx.fillStyle = cellCoverageColor(cnt, isObs);
        ctx.fillRect(x + 0.5, y + 0.5, innerW, innerH);

        if (isObs) {
          drawHatchedRect(ctx, x + 0.5, y + 0.5, innerW, innerH, "rgba(251, 191, 36, 0.55)", compact ? 6 : 8);
        } else if (cnt === 0) {
          ctx.strokeStyle = "rgba(248, 113, 113, 0.30)";
          ctx.lineWidth = 0.8;
          ctx.strokeRect(x + 1, y + 1, Math.max(1, innerW - 1), Math.max(1, innerH - 1));
        }

        if (!isObs && !compact && cw >= 22 && ch >= 18) {
          ctx.font = '600 9.5px "IBM Plex Mono", monospace';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = cnt >= 20 ? "#06251f" : cnt > 0 ? "#1b1408" : "rgba(248, 180, 180, 0.55)";
          ctx.fillText(cnt > 999 ? "999+" : String(cnt), x + cw * 0.5, y + ch * 0.5);
        }
      }
    }

    if (showObstacles && obsInfo.obstacles && obsInfo.obstacles.length > 0) {
      for (const o of obsInfo.obstacles) {
        const rx0 = ox + (o.x0 / rw) * mapW;
        const ry0 = oy + (o.y0 / rd) * mapH;
        const rx1 = ox + (o.x1 / rw) * mapW;
        const ry1 = oy + (o.y1 / rd) * mapH;
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.92)";
        ctx.lineWidth = compact ? 1.3 : 1.8;
        ctx.strokeRect(rx0, ry0, Math.max(2, rx1 - rx0), Math.max(2, ry1 - ry0));
        ctx.restore();

        if (!compact && rx1 - rx0 >= 32 && ry1 - ry0 >= 22) {
          ctx.font = '600 10px "IBM Plex Sans", sans-serif';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#fde68a";
          ctx.fillText("OBSTACLE", (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5 - 6);
          ctx.font = '500 9px "IBM Plex Mono", monospace';
          ctx.fillText(`${Number(o.area_m2 || 0).toFixed(1)} m²`, (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5 + 6);
        }
      }
    }

    ctx.strokeStyle = "rgba(148, 197, 255, 0.18)";
    ctx.lineWidth = 1;
    for (let mx = 1; mx < rw - 0.05; mx += 1) {
      const gx = ox + (mx / rw) * mapW;
      ctx.beginPath();
      ctx.moveTo(gx, oy);
      ctx.lineTo(gx, oy + mapH);
      ctx.stroke();
    }
    for (let my = 1; my < rd - 0.05; my += 1) {
      const gy = oy + (my / rd) * mapH;
      ctx.beginPath();
      ctx.moveTo(ox, gy);
      ctx.lineTo(ox + mapW, gy);
      ctx.stroke();
    }

    ctx.strokeStyle = "rgba(125, 211, 252, 0.72)";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(ox, oy, mapW, mapH);

    const trail = coverageData.liveTrail || [];
    if (trail.length >= 2) {
      ctx.beginPath();
      for (let i = 0; i < trail.length; i++) {
        const px = ox + (Math.max(0, Math.min(rw, trail[i][0])) / rw) * mapW;
        const py = oy + (Math.max(0, Math.min(rd, trail[i][1])) / rd) * mapH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "rgba(110, 231, 183, 0.65)";
      ctx.lineWidth = compact ? 1.5 : 2.2;
      ctx.stroke();
    }

    if (stats.target) {
      const tx = ox + (stats.target.x / rw) * mapW;
      const ty = oy + (stats.target.y / rd) * mapH;
      const pulse = 0.5 + 0.5 * Math.sin(simPhase * 3.0);
      const rPulse = (compact ? 6 : 9) + pulse * (compact ? 5 : 8);
      ctx.beginPath();
      ctx.arc(tx, ty, rPulse, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(248, 113, 113, ${0.85 - pulse * 0.45})`;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(tx, ty, compact ? 3 : 4.2, 0, Math.PI * 2);
      ctx.fillStyle = "#f87171";
      ctx.fill();

      if (!compact) {
        drawTagPill(ctx, "WALK HERE", tx, Math.max(oy + 12, ty - rPulse - 9), "rgba(69, 10, 10, 0.85)", "#fecaca");
      }
    }

    const visTx2d = getVisibleTxInfo();
    if (!compact && showRfShadow && deviceHeatmaps && deviceHeatmaps.links) {
      const hmCols = Math.max(1, Number(deviceHeatmaps.cols) || 1);
      const hmRows = Math.max(1, Number(deviceHeatmaps.rows) || 1);
      const cw = mapW / hmCols;
      const ch = mapH / hmRows;
      const pArr = visTx2d.showPico ? (deviceHeatmaps.links.pico || null) : null;
      const eArr = visTx2d.showEsp32 ? (deviceHeatmaps.links.esp32 || null) : null;
      for (let r = 0; r < hmRows; r++) {
        for (let c = 0; c < hmCols; c++) {
          const idx = r * hmCols + c;
          const pv = pArr && idx < pArr.length ? Number(pArr[idx]) : -1;
          const ev = eArr && idx < eArr.length ? Number(eArr[idx]) : -1;
          if (pv > 0.35) {
            ctx.fillStyle = `rgba(16, 185, 129, ${(pv - 0.35) * 0.42})`;
            ctx.fillRect(ox + c * cw, oy + r * ch, cw, ch);
          }
          if (ev > 0.35) {
            ctx.fillStyle = `rgba(56, 189, 248, ${(ev - 0.35) * 0.42})`;
            ctx.fillRect(ox + c * cw, oy + r * ch, cw, ch);
          }
        }
      }
    }

    {
      const devC = getDeviceRoomCoords(rw, rd);
      const to2D = (pt) => ({
        sx: ox + (Math.max(0, Math.min(rw, pt.x)) / rw) * mapW,
        sy: oy + (Math.max(0, Math.min(rd, pt.y)) / rd) * mapH,
      });
      const rx2 = to2D(devC.rx);
      const p2 = to2D(devC.pico);
      const e2 = to2D(devC.esp32);

      if (!compact) {
        lastCov2DBox = {
          ox, oy, mapW, mapH, rw, rd,
          nodes: {
            rx: rx2,
            pico: visTx2d.showPico ? p2 : null,
            esp32: visTx2d.showEsp32 ? e2 : null,
          },
        };
      }

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = compact ? 1.1 : 1.5;
      if (visTx2d.showPico) {
        ctx.strokeStyle = "rgba(74, 222, 128, 0.55)";
        ctx.beginPath();
        ctx.moveTo(p2.sx, p2.sy);
        ctx.lineTo(rx2.sx, rx2.sy);
        ctx.stroke();
      }
      if (visTx2d.showEsp32) {
        ctx.strokeStyle = "rgba(129, 140, 248, 0.60)";
        ctx.beginPath();
        ctx.moveTo(e2.sx, e2.sy);
        ctx.lineTo(rx2.sx, rx2.sy);
        ctx.stroke();
      }
      ctx.restore();

      const drawNode2D = (pt, col, label, isDrag) => {
        const rad = compact ? 4.2 : (showDevicesDock ? 7.2 : 5.5);
        if (showDevicesDock && !compact) {
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, rad + 5, 0, Math.PI * 2);
          ctx.strokeStyle = isDrag ? "#fde68a" : col;
          ctx.lineWidth = isDrag ? 2.0 : 1.2;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, rad, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = "#06101f";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        if (!compact) {
          const ty = pt.sy < oy + 20 ? pt.sy + 14 : pt.sy - 13;
          const tx = Math.max(ox + 26, Math.min(ox + mapW - 26, pt.sx));
          drawTagPill(ctx, label, tx, ty, "rgba(8, 17, 32, 0.86)", col, '600 9.5px "IBM Plex Mono", monospace');
        }
      };

      drawNode2D(rx2, "#38bdf8", "RX", draggingDeviceId === "rx");
      if (visTx2d.showPico) {
        drawNode2D(p2, "#4ade80", visTx2d.hasBoth ? "TX1" : "Pico", draggingDeviceId === "pico");
      }
      if (visTx2d.showEsp32) {
        drawNode2D(e2, "#a5b4fc", visTx2d.hasBoth ? "TX2" : "ESP32", draggingDeviceId === "esp32");
      }
    }

    const ds = latestSnap ? latestSnap.dataset : null;
    if (ds && ds.camera_connected && ds.latest_label && ds.latest_label.valid) {
      const gx = ox + (Math.max(0, Math.min(rw, ds.latest_label.x)) / rw) * mapW;
      const gy = oy + (Math.max(0, Math.min(rd, ds.latest_label.y)) / rd) * mapH;
      ctx.beginPath();
      ctx.arc(gx, gy, compact ? 9 : 13, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(52, 211, 153, 0.25)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(gx, gy, compact ? 5.2 : 6.8, 0, Math.PI * 2);
      ctx.fillStyle = "#34d399";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      if (!compact) {
        const tagTxt = `YOU ${ds.latest_label.x.toFixed(2)}, ${ds.latest_label.y.toFixed(2)}m`;
        const tagX = Math.max(ox + 56, Math.min(ox + mapW - 56, gx));
        const tagY = gy > oy + 26 ? gy - 17 : gy + 19;
        drawTagPill(ctx, tagTxt, tagX, tagY, "rgba(6, 46, 36, 0.88)", "#a7f3d0", '600 10px "IBM Plex Mono", monospace');
      }
    }

    const hdrL = mapW >= 180 ? ox : boxX + 10;
    const hdrR = mapW >= 180 ? ox + mapW : boxX + boxW - 10;
    const hdrY = Math.max(boxY + 4, oy - (compact ? 15 : 19));
    const ftrY = Math.min(boxY + boxH - 14, oy + mapH + 5);

    ctx.font = `${compact ? 10 : 11}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = "#8ca5bf";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("2D FLOOR PLAN", hdrL, hdrY);
    ctx.textAlign = "right";
    ctx.fillText(`${rw.toFixed(1)}×${rd.toFixed(1)} m (${cols}×${rows})`, hdrR, hdrY);

    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("0,0", hdrL, ftrY);
    ctx.textAlign = "right";
    ctx.fillText(`X=${rw.toFixed(1)} m · Y=${rd.toFixed(1)} m`, hdrR, ftrY);
    ctx.restore();
  }

  function drawCoverage3D(ctx, boxX, boxY, boxW, boxH, dt, opts) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(boxX, boxY, boxW, boxH);
    ctx.clip();
    const compact = Boolean(opts && opts.compact);
    const rw = Math.max(0.1, coverageData.roomW || 4.0);
    const rd = Math.max(0.1, coverageData.roomD || 3.0);
    const { grid, cols, rows } = getActiveCoverageGrid();
    const obsInfo = getActiveObstacles(rw, rd);
    const stats = computeCoverageStats(grid, cols, rows, rw, rd, obsInfo);

    const camLerp = Math.min(1, (dt || 0.016) * 10);
    trainCam.yaw += (trainCam.targetYaw - trainCam.yaw) * camLerp;
    trainCam.pitch += (trainCam.targetPitch - trainCam.pitch) * camLerp;
    trainCam.zoom += (trainCam.targetZoom - trainCam.zoom) * camLerp;

    const cosY = Math.cos(trainCam.yaw);
    const sinY = Math.sin(trainCam.yaw);
    const cosP = Math.cos(trainCam.pitch);
    const sinP = Math.sin(trainCam.pitch);

    const cx = boxX + boxW * 0.5;
    const cy = boxY + boxH * (compact ? 0.54 : 0.49);
    const scale = Math.min(boxW * 0.25, boxH * 0.37) * trainCam.zoom;

    const aspect = Math.max(0.32, Math.min(2.4, rw / rd));
    const ROOM_HX = aspect >= 1.0 ? 1.38 : Math.max(0.50, 1.38 * aspect);
    const ROOM_HZ = aspect >= 1.0 ? Math.max(0.65, 1.38 / aspect) : 1.18;
    const ROOM_H = 0.92;
    const FLOOR_SHIFT_Y = -0.28;

    const proj = (x, y, z) =>
      project3D(x, y + FLOOR_SHIFT_Y, z, cx, cy, scale, cosY, sinY, cosP, sinP);

    const mTo3D = (mx, my) => ({
      x: -ROOM_HX + (Math.max(0, Math.min(rw, mx)) / rw) * (ROOM_HX * 2),
      z: -ROOM_HZ + (Math.max(0, Math.min(rd, my)) / rd) * (ROOM_HZ * 2),
    });

    const drawPoly = (pts3d, fill, stroke, lw) => {
      ctx.beginPath();
      for (let i = 0; i < pts3d.length; i++) {
        const p = proj(pts3d[i][0], pts3d[i][1], pts3d[i][2]);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw || 1;
        ctx.stroke();
      }
    };

    drawPoly(
      [
        [-ROOM_HX, 0, -ROOM_HZ],
        [ROOM_HX, 0, -ROOM_HZ],
        [ROOM_HX, 0, ROOM_HZ],
        [-ROOM_HX, 0, ROOM_HZ],
      ],
      "rgba(12, 26, 48, 0.85)",
      "rgba(125, 211, 252, 0.48)",
      1.3
    );

    const centerZ = proj(0, ROOM_H * 0.4, 0).rz;
    const walls = [
      [[-ROOM_HX, 0, -ROOM_HZ], [ROOM_HX, 0, -ROOM_HZ], [ROOM_HX, ROOM_H, -ROOM_HZ], [-ROOM_HX, ROOM_H, -ROOM_HZ]],
      [[-ROOM_HX, 0, ROOM_HZ], [ROOM_HX, 0, ROOM_HZ], [ROOM_HX, ROOM_H, ROOM_HZ], [-ROOM_HX, ROOM_H, ROOM_HZ]],
      [[-ROOM_HX, 0, -ROOM_HZ], [-ROOM_HX, 0, ROOM_HZ], [-ROOM_HX, ROOM_H, ROOM_HZ], [-ROOM_HX, ROOM_H, -ROOM_HZ]],
      [[ROOM_HX, 0, -ROOM_HZ], [ROOM_HX, 0, ROOM_HZ], [ROOM_HX, ROOM_H, ROOM_HZ], [ROOM_HX, ROOM_H, -ROOM_HZ]],
    ];
    for (const q of walls) {
      const wc = proj((q[0][0] + q[2][0]) * 0.5, ROOM_H * 0.5, (q[0][2] + q[2][2]) * 0.5).rz;
      if (wc < centerZ + 0.05) {
        drawPoly(q, "rgba(18, 40, 72, 0.18)", "rgba(120, 168, 218, 0.18)", 1);
      }
    }

    const cellW3 = (ROOM_HX * 2) / cols;
    const cellD3 = (ROOM_HZ * 2) / rows;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cnt = grid && grid[r] ? grid[r][c] || 0 : 0;
        const isObs = showObstacles && stats.obsSet.has(`${r},${c}`);
        if (cnt > 0 || isObs) continue;
        const x0 = -ROOM_HX + c * cellW3 + cellW3 * 0.06;
        const x1 = -ROOM_HX + (c + 1) * cellW3 - cellW3 * 0.06;
        const z0 = -ROOM_HZ + r * cellD3 + cellD3 * 0.06;
        const z1 = -ROOM_HZ + (r + 1) * cellD3 - cellD3 * 0.06;
        drawPoly(
          [[x0, 0.004, z0], [x1, 0.004, z0], [x1, 0.004, z1], [x0, 0.004, z1]],
          "rgba(185, 48, 76, 0.20)",
          "rgba(248, 113, 113, 0.32)",
          0.8
        );
      }
    }

    const items = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cnt = grid && grid[r] ? grid[r][c] || 0 : 0;
        const isObs = showObstacles && stats.obsSet.has(`${r},${c}`);
        if (!isObs && cnt <= 0) continue;
        const bx = -ROOM_HX + (c + 0.5) * cellW3;
        const bz = -ROOM_HZ + (r + 0.5) * cellD3;
        const h = isObs
          ? 0.44
          : 0.04 + 0.42 * Math.min(1, Math.log1p(cnt) / Math.log1p(80));
        items.push({
          kind: isObs ? "obs_cell" : "bar",
          x: bx,
          z: bz,
          h,
          cnt,
          rz: proj(bx, h * 0.5, bz).rz,
        });
      }
    }

    if (stats.target) {
      const tp = mTo3D(stats.target.x, stats.target.y);
      items.push({ kind: "beacon", x: tp.x, z: tp.z, rz: proj(tp.x, 0.25, tp.z).rz });
    }

    const ds = latestSnap ? latestSnap.dataset : null;
    if (ds && ds.camera_connected && ds.latest_label && ds.latest_label.valid) {
      const lp = mTo3D(ds.latest_label.x, ds.latest_label.y);
      items.push({
        kind: "live_cam",
        x: lp.x,
        z: lp.z,
        mx: ds.latest_label.x,
        my: ds.latest_label.y,
        rz: proj(lp.x, 0.35, lp.z).rz,
      });
    }

    items.sort((a, b) => a.rz - b.rz);

    const trail = coverageData.liveTrail || [];
    if (trail.length >= 2) {
      ctx.beginPath();
      for (let i = 0; i < trail.length; i++) {
        const pt3 = mTo3D(trail[i][0], trail[i][1]);
        const p = proj(pt3.x, 0.015, pt3.z);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.strokeStyle = "rgba(110, 231, 183, 0.72)";
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }

    for (const it of items) {
      if (it.kind === "bar") {
        const hx = cellW3 * 0.42;
        const hz = cellD3 * 0.42;
        let fillTop, fillSide, stroke;
        if (it.cnt < 20) {
          fillTop = "rgba(251, 191, 36, 0.88)";
          fillSide = "rgba(180, 102, 18, 0.74)";
          stroke = "rgba(254, 243, 199, 0.42)";
        } else if (it.cnt < 60) {
          fillTop = "rgba(45, 212, 191, 0.90)";
          fillSide = "rgba(15, 118, 110, 0.78)";
          stroke = "rgba(204, 251, 241, 0.45)";
        } else {
          fillTop = "rgba(52, 211, 153, 0.95)";
          fillSide = "rgba(6, 120, 82, 0.82)";
          stroke = "rgba(209, 250, 229, 0.55)";
        }
        draw3DBox(ctx, [it.x, it.h * 0.5, it.z], [hx, it.h * 0.5, hz], proj, fillTop, fillSide, stroke);
      } else if (it.kind === "obs_cell") {
        const hx = cellW3 * 0.48;
        const hz = cellD3 * 0.48;
        draw3DBox(
          ctx,
          [it.x, it.h * 0.5, it.z],
          [hx, it.h * 0.5, hz],
          proj,
          "rgba(245, 158, 11, 0.34)",
          "rgba(71, 85, 105, 0.52)",
          "rgba(251, 191, 36, 0.72)"
        );
      } else if (it.kind === "beacon") {
        const pulse = 0.5 + 0.5 * Math.sin(simPhase * 3.0);
        const rad = 0.08 + pulse * 0.08;
        ctx.beginPath();
        for (let s = 0; s <= 20; s++) {
          const a = (s / 20) * Math.PI * 2;
          const p = proj(it.x + Math.cos(a) * rad, 0.02, it.z + Math.sin(a) * rad);
          if (s === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.strokeStyle = `rgba(248, 113, 113, ${0.9 - pulse * 0.4})`;
        ctx.lineWidth = 2.0;
        ctx.stroke();

        const b0 = proj(it.x, 0.02, it.z);
        const b1 = proj(it.x, 0.62, it.z);
        ctx.strokeStyle = "rgba(248, 113, 113, 0.75)";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(b0.sx, b0.sy);
        ctx.lineTo(b1.sx, b1.sy);
        ctx.stroke();
        if (!compact) {
          drawTagPill(ctx, "WALK HERE", b1.sx, b1.sy - 11, "rgba(69, 10, 10, 0.85)", "#fecaca");
        }
      } else if (it.kind === "live_cam") {
        const foot = proj(it.x, 0.02, it.z);
        const head = proj(it.x, 0.54, it.z);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(foot.sx, foot.sy);
        ctx.lineTo(head.sx, head.sy);
        ctx.stroke();

        const r = compact ? 7 : 10;
        ctx.beginPath();
        ctx.arc(head.sx, head.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = "#34d399";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        if (!compact) {
          drawTagPill(
            ctx,
            `YOU ${it.mx.toFixed(2)}, ${it.my.toFixed(2)}m`,
            head.sx,
            head.sy - r - 11,
            "rgba(6, 46, 36, 0.88)",
            "#a7f3d0",
            '600 10px "IBM Plex Mono", monospace'
          );
        }
      }
    }

    if (showObstacles && !compact && obsInfo.obstacles && obsInfo.obstacles.length > 0) {
      for (const o of obsInfo.obstacles) {
        const mp = mTo3D((o.x0 + o.x1) * 0.5, (o.y0 + o.y1) * 0.5);
        const lp = proj(mp.x, 0.58, mp.z);
        drawTagPill(
          ctx,
          `Obstacle (${Number(o.area_m2 || 0).toFixed(1)} m²)`,
          lp.sx,
          lp.sy - 8,
          "rgba(51, 34, 8, 0.84)",
          "#fde68a"
        );
      }
    }

    ctx.font = `${compact ? 10 : 11}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = "#8ca5bf";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("3D COVERAGE", boxX + 12, boxY + 8);
    if (!compact) {
      ctx.textAlign = "right";
      ctx.fillText("Drag to orbit 3D", boxX + boxW - 12, boxY + 8);
    }
    ctx.restore();
  }

  function renderTrainingStudio(dt) {
    const { width, height, dpr } = resizeCanvas(waterfallCanvas);
    const ctx = waterfallCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (!frozen && !prefersReducedMotion) {
      simPhase += dt * 2.1;
    }

    ctx.fillStyle = "#0b1526";
    ctx.fillRect(0, 0, width, height);

    const rw = Math.max(0.1, coverageData.roomW || 4.0);
    const rd = Math.max(0.1, coverageData.roomD || 3.0);
    const { grid, cols, rows, isCombined } = getActiveCoverageGrid();
    const obsInfo = getActiveObstacles(rw, rd);
    const stats = computeCoverageStats(grid, cols, rows, rw, rd, obsInfo);
    const ds = latestSnap ? latestSnap.dataset : null;
    const speed = Number((ds && ds.live_speed_mps) || coverageData.liveSpeedMps || 0);

    let stageY = 6;
    if (isTrainFullscreen && trainFsBar && !trainFsBar.hidden) {
      const barH = Math.round(trainFsBar.getBoundingClientRect().height || 132);
      stageY = barH + 6;
    } else {
      const hudH = 48;
      ctx.fillStyle = "rgba(8, 17, 32, 0.85)";
      ctx.fillRect(0, 0, width, hudH);
      ctx.strokeStyle = "rgba(125, 211, 252, 0.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, hudH);
      ctx.lineTo(width, hudH);
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = '600 12.5px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = stats.readyPct >= 75 ? "#34d399" : "#7dd3fc";
      const scopeLabel = isCombined ? `All Sessions (${coverageData.savedSessionsMatched || 0})` : "Current Session";
      const obsCnt = (obsInfo.obstacles || []).length;
      ctx.fillText(
        `${scopeLabel}  ·  Ready (≥20): ${stats.readyPct}%  ·  Visited: ${stats.visitedPct}%  ·  Speed: ${speed.toFixed(2)} m/s  ·  Obstacles: ${obsCnt}`,
        14,
        8
      );

      ctx.font = '500 11.5px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = stats.target ? "#fde68a" : "#6ee7b7";
      const guideLine = stats.target
        ? `Next target: ${stats.targetZoneText} (${stats.target.cnt === 0 ? "0 samples" : `${stats.target.cnt} smp`})`
        : "All walkable cells are well covered (≥20 samples)!";
      ctx.fillText(guideLine, 14, 27);
      stageY = hudH + 4;
    }

    const dockPad = 54;
    const stageH = Math.max(80, height - stageY - dockPad);

    if (trainingLayout === "2d") {
      drawCoverage2D(ctx, 8, stageY, width - 16, stageH, { compact: false });
    } else if (trainingLayout === "3d") {
      drawCoverage3D(ctx, 8, stageY, width - 16, stageH, dt, { compact: false });
    } else {
      const splitX = Math.round(width * 0.46);
      drawCoverage2D(ctx, 6, stageY, splitX - 10, stageH, { compact: false });
      ctx.strokeStyle = "rgba(125, 211, 252, 0.20)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(splitX, stageY + 8);
      ctx.lineTo(splitX, stageY + stageH - 8);
      ctx.stroke();
      drawCoverage3D(ctx, splitX + 4, stageY, width - splitX - 10, stageH, dt, { compact: false });
    }
  }

  function renderCoverageHeatmap(dt) {
    if (!coverageCanvas || activeSideTab !== "recording") return;
    const { width, height, dpr } = resizeCanvas(coverageCanvas);
    if (width < 20 || height < 20) return;
    const ctx = coverageCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0b1526";
    ctx.fillRect(0, 0, width, height);

    if (sideCoverageView === "3d") {
      drawCoverage3D(ctx, 0, 0, width, height, dt || 0.016, { compact: true });
    } else {
      drawCoverage2D(ctx, 0, 0, width, height, { compact: true });
    }
  }

  let cueCtx = null;

  function unlockCueAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!cueCtx) cueCtx = new AC();
      if (cueCtx.state === "suspended") cueCtx.resume();
    } catch (_err) {

    }
  }

  function playChime(freq, durSec, delaySec) {
    const ctxRef = audioCtx || cueCtx;
    if (!ctxRef) return;
    try {
      const t0 = ctxRef.currentTime + (delaySec || 0);
      const osc = ctxRef.createOscillator();
      const g = ctxRef.createGain();
      osc.type = "triangle";
      osc.frequency.value = freq;
      g.gain.setValueAtTime(0.06, t0);
      g.gain.exponentialRampToValueAtTime(0.001, t0 + durSec);
      osc.connect(g);
      g.connect(ctxRef.destination);
      osc.start(t0);
      osc.stop(t0 + durSec);
    } catch (_err) {

    }
  }

  function updateLocatorDock(loc) {
    if (lastRecState === "recording" && loc.rec_state === "idle") {
      playChime(740, 0.16, 0);
      playChime(920, 0.2, 0.14);
    } else if (lastRecState === "countdown" && loc.rec_state === "recording") {
      playChime(520, 0.16, 0);
    }
    lastRecState = loc.rec_state;

    const zoneMap = {};
    (loc.zones || []).forEach((z) => {
      zoneMap[z.id] = z;
    });

    dockButtons.forEach((btn) => {
      const zid = btn.dataset.zone;
      const z = zoneMap[zid];
      const isRec = loc.rec_state !== "idle" && loc.rec_zone === zid;
      const isTrained = Boolean(z && z.samples > 0);
      const isPred = Boolean(loc.ready && loc.predicted_zone === zid);

      btn.classList.toggle("is-trained", isTrained);
      btn.classList.toggle("is-recording", isRec);
      btn.classList.toggle("is-predicted", isPred && !isRec);

      const baseLabel = z ? z.short : zid;
      const poses = z && z.poses ? z.poses : 0;
      const poseTag = poses > 1 ? ` ×${poses}` : "";
      if (isRec && loc.rec_state === "countdown") {
        setText(btn, `${baseLabel} (${Math.ceil(loc.rec_remaining)} s)`);
      } else if (isRec && loc.rec_state === "recording") {
        setText(btn, `Rec ${Math.round(loc.rec_progress * 100)}%`);
      } else if (isPred && z) {
        setText(btn, `${baseLabel} ${Math.round(z.prob * 100)}%`);
      } else {
        setText(btn, `${baseLabel}${poseTag}`);
      }
    });
  }

  function renderRoom3D(dt) {
    const { width, height, dpr } = resizeCanvas(waterfallCanvas);
    const ctx = waterfallCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const loc = latestSnap ? latestSnap.locator : null;
    const pos = latestSnap ? latestSnap.position : null;
    const ds = latestSnap ? latestSnap.dataset : null;
    const useContinuous = Boolean(pos && pos.ready);
    const hasSignal = Boolean(latestSnap && latestSnap.signal_active);
    const isMotion = Boolean(
      latestSnap && (latestSnap.state === "motion" || latestSnap.state === "strong_motion")
    );
    const hasCameraGhost = Boolean(
      showGhostMarker &&
        !isSpyMode &&
        ds &&
        ds.camera_connected &&
        ds.latest_label &&
        ds.latest_label.valid &&
        ds.latest_label.x !== null &&
        ds.latest_label.y !== null
    );

    if (!frozen && !prefersReducedMotion) {
      radarSweep = (radarSweep + dt * 1.15) % (Math.PI * 2);
      simPhase += dt * 2.1;
    }

    const targetDelta = latestSnap && hasSignal ? latestSnap.delta : null;
    const lerpD = Math.min(1, dt * 11);
    let meanDelta = 0;
    for (let i = 0; i < NUM_SC; i++) {
      const td = targetDelta ? targetDelta[i] || 0 : 0.04;
      liveDeltaSmooth[i] += (td - liveDeltaSmooth[i]) * lerpD;
      meanDelta += liveDeltaSmooth[i];
    }
    meanDelta /= NUM_SC;

    const camLerp = Math.min(1, dt * 10);
    roomCam.yaw += (roomCam.targetYaw - roomCam.yaw) * camLerp;
    roomCam.pitch += (roomCam.targetPitch - roomCam.pitch) * camLerp;
    roomCam.zoom += (roomCam.targetZoom - roomCam.zoom) * camLerp;

    const cosY = Math.cos(roomCam.yaw);
    const sinY = Math.sin(roomCam.yaw);
    const cosP = Math.cos(roomCam.pitch);
    const sinP = Math.sin(roomCam.pitch);

    const cx = width * 0.5;
    const cy = height * (isSpyMode ? 0.52 : 0.54);
    const scale = Math.min(width * 0.285, height * (isSpyMode ? 0.46 : 0.44)) * roomCam.zoom;

    const roomW =
      pos && pos.ready && pos.room_w > 0.1
        ? pos.room_w
        : ds && ds.room_width_m > 0.1
        ? ds.room_width_m
        : 4.0;
    const roomD =
      pos && pos.ready && pos.room_d > 0.1
        ? pos.room_d
        : ds && ds.room_depth_m > 0.1
        ? ds.room_depth_m
        : 3.0;
    const aspect = Math.max(0.45, Math.min(2.2, roomW / roomD));
    const ROOM_HX = aspect >= 1.0 ? 1.42 : 1.42 * aspect;
    const ROOM_HZ = aspect >= 1.0 ? Math.max(0.72, 1.42 / aspect) : 1.10;
    const ROOM_H = 1.16;
    const FLOOR_SHIFT_Y = -0.34;

    const proj = (x, y, z) =>
      project3D(x, y + FLOOR_SHIFT_Y, z, cx, cy, scale, cosY, sinY, cosP, sinP);

    const metersTo3D = (mx, my) => ({
      x: -ROOM_HX + (Math.max(0, Math.min(roomW, mx)) / roomW) * (ROOM_HX * 2),
      z: -ROOM_HZ + (Math.max(0, Math.min(roomD, my)) / roomD) * (ROOM_HZ * 2),
    });

    const drawSeg = (a, b, color, lw) => {
      const pa = proj(a[0], a[1], a[2]);
      const pb = proj(b[0], b[1], b[2]);
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(pa.sx, pa.sy);
      ctx.lineTo(pb.sx, pb.sy);
      ctx.stroke();
    };

    const drawPoly = (pts3d, fill, stroke, lw) => {
      ctx.beginPath();
      for (let i = 0; i < pts3d.length; i++) {
        const p = proj(pts3d[i][0], pts3d[i][1], pts3d[i][2]);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw || 1;
        ctx.stroke();
      }
    };

    ctx.fillStyle = isSpyMode ? "#050a14" : "#0b1526";
    ctx.fillRect(0, 0, width, height);

    const bgCenter = proj(0, 0.25, 0);
    const bgGrad = ctx.createRadialGradient(
      bgCenter.sx,
      bgCenter.sy,
      10,
      bgCenter.sx,
      bgCenter.sy,
      Math.max(width, height) * 0.56
    );
    bgGrad.addColorStop(
      0,
      isMotion ? "rgba(244, 162, 38, 0.12)" : "rgba(22, 138, 173, 0.11)"
    );
    bgGrad.addColorStop(0.65, "rgba(15, 34, 62, 0.05)");
    bgGrad.addColorStop(1, "rgba(5, 10, 20, 0)");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    drawPoly(
      [
        [-ROOM_HX, 0, -ROOM_HZ],
        [ROOM_HX, 0, -ROOM_HZ],
        [ROOM_HX, 0, ROOM_HZ],
        [-ROOM_HX, 0, ROOM_HZ],
      ],
      isSpyMode ? "rgba(10, 22, 40, 0.78)" : "rgba(14, 30, 54, 0.72)",
      "rgba(120, 172, 224, 0.38)",
      1.35
    );

    const gridStepM = Math.max(roomW, roomD) <= 2.5 ? 0.5 : 1.0;
    for (let mx = gridStepM; mx < roomW - 1e-4; mx += gridStepM) {
      const gx = -ROOM_HX + (mx / roomW) * (ROOM_HX * 2);
      const isWhole = Math.abs(mx - Math.round(mx)) < 1e-3;
      drawSeg(
        [gx, 0.001, -ROOM_HZ],
        [gx, 0.001, ROOM_HZ],
        isWhole ? "rgba(120, 172, 224, 0.20)" : "rgba(105, 148, 196, 0.11)",
        1
      );
    }
    for (let my = gridStepM; my < roomD - 1e-4; my += gridStepM) {
      const gz = -ROOM_HZ + (my / roomD) * (ROOM_HZ * 2);
      const isWhole = Math.abs(my - Math.round(my)) < 1e-3;
      drawSeg(
        [-ROOM_HX, 0.001, gz],
        [ROOM_HX, 0.001, gz],
        isWhole ? "rgba(120, 172, 224, 0.20)" : "rgba(105, 148, 196, 0.11)",
        1
      );
    }

    const c00 = proj(-ROOM_HX, 0.01, -ROOM_HZ);
    const cWD = proj(ROOM_HX, 0.01, ROOM_HZ);
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = "rgba(148, 179, 212, 0.52)";
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText("0,0", c00.sx - 6, c00.sy - 2);
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(`${roomW.toFixed(1)}×${roomD.toFixed(1)} m`, cWD.sx - 2, cWD.sy + 4);

    const visTx = getVisibleTxInfo();
    const txArr = visTx.txArr;
    const showPico = visTx.showPico;
    const showEsp32 = visTx.showEsp32;
    const hasTx2 = visTx.hasBoth;
    const tx1Info = visTx.picoInfo;
    const tx2Info = visTx.esp32Info;

    if (showRfShadow && !isSpyMode && deviceHeatmaps && deviceHeatmaps.links) {
      const hmCols = Math.max(1, Number(deviceHeatmaps.cols) || 1);
      const hmRows = Math.max(1, Number(deviceHeatmaps.rows) || 1);
      const pArr = showPico ? (deviceHeatmaps.links.pico || null) : null;
      const eArr = showEsp32 ? (deviceHeatmaps.links.esp32 || null) : null;
      for (let r = 0; r < hmRows; r++) {
        for (let c = 0; c < hmCols; c++) {
          const idx = r * hmCols + c;
          const pv = pArr && idx < pArr.length ? Number(pArr[idx]) : -1;
          const ev = eArr && idx < eArr.length ? Number(eArr[idx]) : -1;
          if (pv <= 0.30 && ev <= 0.30) continue;
          const x0 = -ROOM_HX + (c / hmCols) * (ROOM_HX * 2);
          const x1 = -ROOM_HX + ((c + 1) / hmCols) * (ROOM_HX * 2);
          const z0 = -ROOM_HZ + (r / hmRows) * (ROOM_HZ * 2);
          const z1 = -ROOM_HZ + ((r + 1) / hmRows) * (ROOM_HZ * 2);
          const quad = [
            [x0, 0.003, z0],
            [x1, 0.003, z0],
            [x1, 0.003, z1],
            [x0, 0.003, z1],
          ];
          if (pv > 0.30 && ev > 0.30) {

            const a = Math.min(0.52, (Math.max(pv, ev) - 0.25) * 0.58);
            drawPoly(quad, `rgba(251, 191, 36, ${a})`, null, 0);
          } else if (pv > 0.30) {
            const a = Math.min(0.45, (pv - 0.28) * 0.52);
            drawPoly(quad, `rgba(16, 185, 129, ${a})`, null, 0);
          } else if (ev > 0.30) {
            const a = Math.min(0.45, (ev - 0.28) * 0.52);
            drawPoly(quad, `rgba(99, 102, 241, ${a})`, null, 0);
          }
        }
      }
    }

    const walls = [
      {
        id: "north",
        center: [0, ROOM_H * 0.5, -ROOM_HZ],
        quad: [
          [-ROOM_HX, 0, -ROOM_HZ],
          [ROOM_HX, 0, -ROOM_HZ],
          [ROOM_HX, ROOM_H, -ROOM_HZ],
          [-ROOM_HX, ROOM_H, -ROOM_HZ],
        ],
      },
      {
        id: "south",
        center: [0, ROOM_H * 0.5, ROOM_HZ],
        quad: [
          [-ROOM_HX, 0, ROOM_HZ],
          [ROOM_HX, 0, ROOM_HZ],
          [ROOM_HX, ROOM_H, ROOM_HZ],
          [-ROOM_HX, ROOM_H, ROOM_HZ],
        ],
      },
      {
        id: "west",
        center: [-ROOM_HX, ROOM_H * 0.5, 0],
        quad: [
          [-ROOM_HX, 0, -ROOM_HZ],
          [-ROOM_HX, 0, ROOM_HZ],
          [-ROOM_HX, ROOM_H, ROOM_HZ],
          [-ROOM_HX, ROOM_H, -ROOM_HZ],
        ],
      },
      {
        id: "east",
        center: [ROOM_HX, ROOM_H * 0.5, 0],
        quad: [
          [ROOM_HX, 0, -ROOM_HZ],
          [ROOM_HX, 0, ROOM_HZ],
          [ROOM_HX, ROOM_H, ROOM_HZ],
          [ROOM_HX, ROOM_H, -ROOM_HZ],
        ],
      },
    ];
    const roomCenterZ = proj(0, ROOM_H * 0.5, 0).rz;

    for (const w of walls) {
      const wz = proj(w.center[0], w.center[1], w.center[2]).rz;
      if (wz < roomCenterZ + 0.05) {
        drawPoly(
          w.quad,
          "rgba(18, 40, 72, 0.24)",
          "rgba(120, 168, 218, 0.22)",
          1
        );

        const q = w.quad;
        drawSeg(
          [q[0][0], ROOM_H * 0.5, q[0][2]],
          [q[1][0], ROOM_H * 0.5, q[1][2]],
          "rgba(120, 168, 218, 0.09)",
          1
        );
      }
    }

    const corners = [
      [-ROOM_HX, -ROOM_HZ],
      [ROOM_HX, -ROOM_HZ],
      [ROOM_HX, ROOM_HZ],
      [-ROOM_HX, ROOM_HZ],
    ];
    for (let i = 0; i < 4; i++) {
      const [c1x, c1z] = corners[i];
      const [c2x, c2z] = corners[(i + 1) % 4];
      drawSeg([c1x, 0, c1z], [c1x, ROOM_H, c1z], "rgba(130, 178, 226, 0.16)", 1);
      drawSeg([c1x, ROOM_H, c1z], [c2x, ROOM_H, c2z], "rgba(130, 178, 226, 0.15)", 1);
    }

    const mapFloor = (nx, ny) => ({
      x: nx * (ROOM_HX * 0.78),
      z: ny * (ROOM_HZ * 1.15),
    });

    const devCoords = getDeviceRoomCoords(roomW, roomD);
    const p3 = metersTo3D(devCoords.pico.x, devCoords.pico.y);
    const e3 = metersTo3D(devCoords.esp32.x, devCoords.esp32.y);
    const r3 = metersTo3D(devCoords.rx.x, devCoords.rx.y);

    const txPos = { x: p3.x, y: devCoords.pico.z, z: p3.z, mx: devCoords.pico.x, my: devCoords.pico.y };
    const tx2Pos = { x: e3.x, y: devCoords.esp32.z, z: e3.z, mx: devCoords.esp32.x, my: devCoords.esp32.y };
    const rxPos = { x: r3.x, y: devCoords.rx.z, z: r3.z, mx: devCoords.rx.x, my: devCoords.rx.y };

    roomProjCtx = { proj, roomW, roomD, ROOM_HX, ROOM_HZ, width, height };
    const rxScr = proj(rxPos.x, rxPos.y, rxPos.z);
    const pScr = proj(txPos.x, txPos.y, txPos.z);
    const eScr = proj(tx2Pos.x, tx2Pos.y, tx2Pos.z);
    lastDeviceHitTargets = [{ id: "rx", sx: rxScr.sx, sy: rxScr.sy, r: 28 }];
    if (showPico) {
      lastDeviceHitTargets.push({ id: "pico", sx: pScr.sx, sy: pScr.sy, r: 28 });
    }
    if (showEsp32) {
      lastDeviceHitTargets.push({ id: "esp32", sx: eScr.sx, sy: eScr.sy, r: 28 });
    }

    const zones = loc && loc.zones ? loc.zones : [];
    const hitRects = [];
    const padR = 0.24;

    if (showZoneFallback && !isSpyMode) {
      for (const z of zones) {
        if (z.x === null || z.y === null) continue;
        const fp = mapFloor(z.x, z.y);
        const centerP = proj(fp.x, 0.008, fp.z);
        const edgeP = proj(fp.x + padR, 0.008, fp.z);
        const screenR = Math.max(22, Math.abs(edgeP.sx - centerP.sx));
        hitRects.push({ id: z.id, sx: centerP.sx, sy: centerP.sy, r: screenR + 6 });

        const trained = z.samples > 0;
        const prob = loc && loc.ready ? z.prob || 0 : 0;
        const isPred = Boolean(loc && loc.ready && loc.predicted_zone === z.id);
        const isRec = Boolean(loc && loc.rec_state !== "idle" && loc.rec_zone === z.id);

        const segs = 32;
        ctx.save();
        if (!trained) ctx.setLineDash([4, 4]);
        ctx.beginPath();
        for (let s = 0; s <= segs; s++) {
          const ang = (s / segs) * Math.PI * 2;
          const p = proj(fp.x + Math.cos(ang) * padR, 0.006, fp.z + Math.sin(ang) * padR);
          if (s === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.closePath();
        ctx.fillStyle = isPred
          ? `rgba(244, 162, 38, ${0.18 + prob * 0.18})`
          : trained
          ? `rgba(22, 138, 173, ${0.10 + prob * 0.22})`
          : "rgba(18, 38, 68, 0.42)";
        ctx.fill();
        ctx.strokeStyle = isRec
          ? "#38bdf8"
          : isPred
          ? "#f4a226"
          : trained
          ? "rgba(56, 189, 248, 0.62)"
          : "rgba(148, 179, 212, 0.30)";
        ctx.lineWidth = isPred || isRec ? 2.1 : 1.2;
        ctx.stroke();
        ctx.restore();

        if (isRec) {
          const prog = Math.max(0.02, loc.rec_progress || 0);
          const arcSteps = Math.max(2, Math.round(segs * prog));
          ctx.beginPath();
          for (let s = 0; s <= arcSteps; s++) {
            const ang = -Math.PI * 0.5 + (s / segs) * Math.PI * 2;
            const p = proj(
              fp.x + Math.cos(ang) * (padR + 0.045),
              0.012,
              fp.z + Math.sin(ang) * (padR + 0.045)
            );
            if (s === 0) ctx.moveTo(p.sx, p.sy);
            else ctx.lineTo(p.sx, p.sy);
          }
          ctx.strokeStyle = loc.rec_state === "countdown" ? "#fbbf24" : "#38bdf8";
          ctx.lineWidth = 3.0;
          ctx.stroke();
        }

        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = '600 11.5px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = isPred ? "#fff7e6" : trained ? "#e6eef8" : "#8aa2bc";
        const poseSuffix = z.poses > 1 ? ` ×${z.poses}` : "";
        ctx.fillText(`${z.short}${poseSuffix}`, centerP.sx, centerP.sy - 6);

        ctx.font = '10px "IBM Plex Mono", monospace';
        if (isRec) {
          ctx.fillStyle = loc.rec_state === "countdown" ? "#fbbf24" : "#7dd3fc";
          ctx.fillText(
            loc.rec_state === "countdown"
              ? `${Math.ceil(loc.rec_remaining)} s`
              : `${Math.round(loc.rec_progress * 100)}%`,
            centerP.sx,
            centerP.sy + 8
          );
        } else if (loc && loc.ready && trained) {
          ctx.fillStyle = isPred ? "#fcd34d" : "#8ab4df";
          ctx.fillText(`${Math.round(prob * 100)}%`, centerP.sx, centerP.sy + 8);
        } else if (trained) {
          ctx.fillStyle = "#34d399";
          ctx.fillText("OK", centerP.sx, centerP.sy + 8);
        } else {
          ctx.fillStyle = "#647a94";
          ctx.fillText("click", centerP.sx, centerP.sy + 8);
        }
      }
    }
    lastZoneHitRects = hitRects;

    if (hasSignal && !isSpyMode) {
      const drawLinkBeam = (fromPos, toPos, isActive, linkMotion, calmRgb, hotRgb, phaseShift) => {
        ctx.save();
        ctx.setLineDash([4, 5]);
        drawSeg(
          [fromPos.x, fromPos.y, fromPos.z],
          [toPos.x, toPos.y, toPos.z],
          isActive ? `rgba(${calmRgb}, 0.26)` : "rgba(148, 163, 184, 0.16)",
          1
        );
        ctx.restore();
        if (!isActive) return;

        const dx = toPos.x - fromPos.x;
        const dz = toPos.z - fromPos.z;
        const len = Math.max(0.001, Math.hypot(dx, dz));
        const perpX = -dz / len;
        const perpZ = dx / len;
        const thr = (latestSnap && latestSnap.threshold) || 2.5;
        const linkHot = linkMotion >= thr || isMotion;
        const mainColor = linkHot ? `rgba(${hotRgb}, 0.44)` : `rgba(${calmRgb}, 0.34)`;
        const sideColor = `rgba(${calmRgb}, 0.17)`;

        for (let strand = -1; strand <= 1; strand++) {
          ctx.beginPath();
          for (let i = 0; i < NUM_SC; i++) {
            const frac = i / (NUM_SC - 1);
            const env = Math.sin(frac * Math.PI);
            const dVal = liveDeltaSmooth[i];
            const wave = Math.sin(frac * 10.0 - simPhase * 1.9 + strand * 1.6 + phaseShift);
            const lat = env * (strand * 0.13 + Math.cos(frac * 8.0 - simPhase + phaseShift) * dVal * 0.085);
            const bx = fromPos.x + dx * frac + perpX * lat;
            const by = fromPos.y + env * (strand * 0.075 + wave * (0.02 + dVal * 0.105));
            const bz = fromPos.z + dz * frac + perpZ * lat;
            const p = proj(bx, by, bz);
            if (i === 0) ctx.moveTo(p.sx, p.sy);
            else ctx.lineTo(p.sx, p.sy);
          }
          ctx.strokeStyle = strand === 0 ? mainColor : sideColor;
          ctx.lineWidth = strand === 0 ? 1.5 + meanDelta * 1.4 : 1.0;
          ctx.stroke();
        }
      };

      if (showPico) {
        const tx1Active = tx1Info ? Boolean(tx1Info.active) : true;
        const tx1Motion = tx1Info ? Number(tx1Info.motion || 0) : (latestSnap ? Number(latestSnap.motion || 0) : 0);
        drawLinkBeam(txPos, rxPos, tx1Active, tx1Motion, "56, 189, 248", "244, 162, 38", 0.0);
      }

      if (showEsp32) {
        const tx2Active = tx2Info ? Boolean(tx2Info.active) : false;
        const tx2Motion = tx2Info ? Number(tx2Info.motion || 0) : 0;
        drawLinkBeam(tx2Pos, rxPos, tx2Active, tx2Motion, "129, 140, 248", "244, 162, 38", 2.1);
      }
    }

    const hasContinuousTarget = Boolean(
      useContinuous && hasSignal && pos.present && pos.x !== null && pos.y !== null
    );
    const hasFallbackTarget = Boolean(
      !useContinuous && showZoneFallback && loc && loc.ready && hasSignal && loc.est_x !== null && loc.est_y !== null
    );
    const hasTarget = hasContinuousTarget || hasFallbackTarget;

    if (!frozen) {
      if (hasTarget) {
        const goal = hasContinuousTarget
          ? metersTo3D(pos.x, pos.y)
          : mapFloor(loc.est_x, loc.est_y);
        targetOpacity = Math.min(1, targetOpacity + dt * 5.0);
        if (smoothTargetX === null || smoothTargetY === null) {
          smoothTargetX = goal.x;
          smoothTargetY = goal.z;
          targetSpeed = 0;
        } else {
          const lerpPos = Math.min(1, dt * 8.0);
          const prevX = smoothTargetX;
          const prevZ = smoothTargetY;
          smoothTargetX += (goal.x - smoothTargetX) * lerpPos;
          smoothTargetY += (goal.z - smoothTargetY) * lerpPos;
          const vx = (smoothTargetX - prevX) / Math.max(0.001, dt);
          const vz = (smoothTargetY - prevZ) / Math.max(0.001, dt);
          const instSpeed = Math.hypot(vx, vz);
          targetSpeed += (instSpeed - targetSpeed) * Math.min(1, dt * 8);
          targetWalkPhase += dt * (2.2 + Math.min(8.0, targetSpeed * 7.5));
        }

        const lastPt = targetTrail[targetTrail.length - 1];
        if (!lastPt || Math.hypot(smoothTargetX - lastPt.x, smoothTargetY - lastPt.y) > 0.012) {
          targetTrail.push({ x: smoothTargetX, y: smoothTargetY });
          if (targetTrail.length > 85) targetTrail.shift();
        }
      } else {
        targetOpacity = Math.max(0, targetOpacity - dt * 3.5);
        if (targetOpacity <= 0.01) {
          smoothTargetX = null;
          smoothTargetY = null;
          if (targetTrail.length > 0) targetTrail.length = 0;
        }
      }
    }

    if (targetTrail.length >= 2 && targetOpacity > 0.05) {
      for (let i = 1; i < targetTrail.length; i++) {
        const frac = i / targetTrail.length;
        const a = proj(targetTrail[i - 1].x, 0.014, targetTrail[i - 1].y);
        const b = proj(targetTrail[i].x, 0.014, targetTrail[i].y);
        const trailCol = isMotion
          ? `rgba(244, 162, 38, ${frac * 0.78 * targetOpacity})`
          : `rgba(56, 189, 248, ${frac * 0.72 * targetOpacity})`;
        ctx.strokeStyle = trailCol;
        ctx.lineWidth = 1.4 + frac * 3.0;
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();
      }
    }

    let ghost3D = null;
    let liveErrM = null;
    if (hasCameraGhost) {
      ghost3D = metersTo3D(ds.latest_label.x, ds.latest_label.y);
      if (hasContinuousTarget) {
        liveErrM = Math.hypot(pos.x - ds.latest_label.x, pos.y - ds.latest_label.y);
        if (!frozen) {
          liveErrorEma = liveErrorEma === null ? liveErrM : 0.12 * liveErrM + 0.88 * liveErrorEma;
        }

        if (smoothTargetX !== null && smoothTargetY !== null) {
          ctx.save();
          ctx.setLineDash([4, 4]);
          drawSeg(
            [smoothTargetX, 0.016, smoothTargetY],
            [ghost3D.x, 0.016, ghost3D.z],
            "rgba(52, 211, 153, 0.78)",
            1.6
          );
          ctx.restore();
        }
      }
    }

    const drawQueue = [];
    const obsPack = showObstacles ? getActiveObstacles(roomW, roomD) : { obstacles: [] };
    if (showObstacles && obsPack.obstacles && obsPack.obstacles.length > 0) {
      const oCols = Math.max(1, obsPack.cols || 12);
      const oRows = Math.max(1, obsPack.rows || 12);
      const cellW3 = (ROOM_HX * 2) / oCols;
      const cellD3 = (ROOM_HZ * 2) / oRows;
      const obsH = 0.42;
      for (const o of obsPack.obstacles) {
        if (Array.isArray(o.cells) && o.cells.length > 0) {
          for (const rc of o.cells) {
            const bx = -ROOM_HX + (rc[1] + 0.5) * cellW3;
            const bz = -ROOM_HZ + (rc[0] + 0.5) * cellD3;
            drawQueue.push({
              kind: "obstacle_cell",
              bx,
              bz,
              hx: cellW3 * 0.49,
              hz: cellD3 * 0.49,
              h: obsH,
              z: proj(bx, obsH * 0.5, bz).rz,
            });
          }
        } else {
          const p0 = metersTo3D(o.x0, o.y0);
          const p1 = metersTo3D(o.x1, o.y1);
          const bx = (p0.x + p1.x) * 0.5;
          const bz = (p0.z + p1.z) * 0.5;
          drawQueue.push({
            kind: "obstacle_cell",
            bx,
            bz,
            hx: Math.max(0.05, Math.abs(p1.x - p0.x) * 0.5),
            hz: Math.max(0.05, Math.abs(p1.z - p0.z) * 0.5),
            h: obsH,
            z: proj(bx, obsH * 0.5, bz).rz,
          });
        }
        if (!isSpyMode) {
          const mc = metersTo3D((o.x0 + o.x1) * 0.5, (o.y0 + o.y1) * 0.5);
          drawQueue.push({
            kind: "obstacle_label",
            bx: mc.x,
            bz: mc.z,
            h: obsH,
            area: Number(o.area_m2 || 0),
            z: proj(mc.x, obsH + 0.14, mc.z).rz + 0.02,
          });
        }
      }
    }
    if (!isSpyMode) {
      if (showPico) {
        drawQueue.push({ kind: "pico_stand", z: proj(txPos.x, 0.25, txPos.z).rz });
      }
      if (showEsp32) {
        drawQueue.push({ kind: "esp32_node", z: proj(tx2Pos.x, 0.25, tx2Pos.z).rz });
      }
      drawQueue.push({ kind: "mac_desk", z: proj(rxPos.x, 0.25, rxPos.z).rz });
    }
    if (ghost3D !== null) {
      drawQueue.push({
        kind: "camera_ghost",
        z: proj(ghost3D.x, 0.28, ghost3D.z).rz,
      });
    }
    if (smoothTargetX !== null && smoothTargetY !== null && targetOpacity > 0.02) {
      drawQueue.push({
        kind: "sphere_target",
        z: proj(smoothTargetX, 0.28, smoothTargetY).rz,
      });
    }
    drawQueue.sort((a, b) => a.z - b.z);

    const drawRoomBox = (center, half, fillTop, fillSide, stroke) => {
      draw3DBox(ctx, center, half, proj, fillTop, fillSide, stroke);
    };

    for (const item of drawQueue) {
      if (item.kind === "obstacle_cell") {

        drawRoomBox(
          [item.bx, item.h * 0.5, item.bz],
          [item.hx, item.h * 0.5, item.hz],
          isSpyMode ? "rgba(30, 58, 95, 0.16)" : "rgba(245, 158, 11, 0.24)",
          isSpyMode ? "rgba(15, 32, 58, 0.22)" : "rgba(51, 65, 85, 0.44)",
          isSpyMode ? "rgba(56, 189, 248, 0.26)" : "rgba(251, 191, 36, 0.62)"
        );
      } else if (item.kind === "obstacle_label") {
        const lp = proj(item.bx, item.h + 0.12, item.bz);
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '600 10.5px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = "rgba(253, 230, 138, 0.92)";
        ctx.fillText("Obstacle", lp.sx, lp.sy);
        if (item.area > 0) {
          ctx.font = '500 9.5px "IBM Plex Mono", monospace';
          ctx.fillStyle = "rgba(251, 191, 36, 0.78)";
          ctx.fillText(`~${item.area.toFixed(1)} m²`, lp.sx, lp.sy + 11);
        }
      } else if (item.kind === "pico_stand") {

        drawSeg([txPos.x, 0.01, txPos.z], [txPos.x, txPos.y - 0.02, txPos.z], "rgba(74, 222, 128, 0.32)", 1.1);
        drawRoomBox(
          [txPos.x, txPos.y, txPos.z],
          [0.085, 0.014, 0.045],
          "#198754",
          "#11633d",
          "#4ade80"
        );
        if (hasSignal && !prefersReducedMotion) {
          const rWave = 0.07 + ((simPhase * 0.14) % 0.24);
          const rAlpha = Math.max(0, 0.50 * (1 - (rWave - 0.07) / 0.24));
          ctx.beginPath();
          for (let s = 0; s <= 24; s++) {
            const a = (s / 24) * Math.PI * 2;
            const p = proj(txPos.x + Math.cos(a) * rWave, txPos.y, txPos.z + Math.sin(a) * rWave);
            if (s === 0) ctx.moveTo(p.sx, p.sy);
            else ctx.lineTo(p.sx, p.sy);
          }
          ctx.strokeStyle = `rgba(74, 222, 128, ${rAlpha})`;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
        const lbl = proj(txPos.x, txPos.y + 0.16, txPos.z);
        if (showDevicesDock && !isSpyMode) {
          const isD = draggingDeviceId === "pico";
          const fp = proj(txPos.x, 0.015, txPos.z);
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.arc(fp.sx, fp.sy, isD ? 18 : 13, 0, Math.PI * 2);
          ctx.strokeStyle = isD ? "#fde68a" : "#4ade80";
          ctx.lineWidth = isD ? 2.2 : 1.4;
          ctx.stroke();
          ctx.restore();
        }
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '600 11px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = "#e6eef8";
        ctx.fillText(hasTx2 ? "Pico 2 W (TX1)" : "Pico 2 W (TX)", lbl.sx, lbl.sy);
        ctx.font = '10px "IBM Plex Mono", monospace';
        ctx.fillStyle = "#4ade80";
        const tx1Sub = showDevicesDock
          ? `(${txPos.mx.toFixed(2)}, ${txPos.my.toFixed(2)}) m`
          : hasTx2 && tx1Info
          ? tx1Info.active
            ? `${tx1Info.pkt_rate || 0} Hz · ${tx1Info.rssi || "—"} dBm`
            : "waiting"
          : "2.4 GHz";
        ctx.fillText(tx1Sub, lbl.sx, lbl.sy + 12);
      } else if (item.kind === "esp32_node") {

        const tx2Active = tx2Info ? Boolean(tx2Info.active) : false;
        drawSeg(
          [tx2Pos.x, 0.01, tx2Pos.z],
          [tx2Pos.x, tx2Pos.y - 0.02, tx2Pos.z],
          tx2Active ? "rgba(56, 189, 248, 0.36)" : "rgba(148, 163, 184, 0.22)",
          1.1
        );
        drawRoomBox(
          [tx2Pos.x, tx2Pos.y, tx2Pos.z],
          [0.075, 0.014, 0.052],
          tx2Active ? "#0284c7" : "#475569",
          tx2Active ? "#0369a1" : "#334155",
          tx2Active ? "#7dd3fc" : "#94a3b8"
        );
        if (hasSignal && tx2Active && !prefersReducedMotion) {
          const rWave = 0.07 + (((simPhase + 0.9) * 0.14) % 0.24);
          const rAlpha = Math.max(0, 0.52 * (1 - (rWave - 0.07) / 0.24));
          ctx.beginPath();
          for (let s = 0; s <= 24; s++) {
            const a = (s / 24) * Math.PI * 2;
            const p = proj(tx2Pos.x + Math.cos(a) * rWave, tx2Pos.y, tx2Pos.z + Math.sin(a) * rWave);
            if (s === 0) ctx.moveTo(p.sx, p.sy);
            else ctx.lineTo(p.sx, p.sy);
          }
          ctx.strokeStyle = `rgba(129, 140, 248, ${rAlpha})`;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
        const lbl = proj(tx2Pos.x, tx2Pos.y + 0.16, tx2Pos.z);
        if (showDevicesDock && !isSpyMode) {
          const isD = draggingDeviceId === "esp32";
          const fp = proj(tx2Pos.x, 0.015, tx2Pos.z);
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.arc(fp.sx, fp.sy, isD ? 18 : 13, 0, Math.PI * 2);
          ctx.strokeStyle = isD ? "#fde68a" : "#7dd3fc";
          ctx.lineWidth = isD ? 2.2 : 1.4;
          ctx.stroke();
          ctx.restore();
        }
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '600 11px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = tx2Active || showDevicesDock ? "#e6eef8" : "#94a3b8";
        ctx.fillText(hasTx2 ? "ESP32 (TX2)" : "ESP32 (TX)", lbl.sx, lbl.sy);
        ctx.font = '10px "IBM Plex Mono", monospace';
        ctx.fillStyle = tx2Active || showDevicesDock ? "#7dd3fc" : "#94a3b8";
        const tx2Sub = showDevicesDock
          ? `(${tx2Pos.mx.toFixed(2)}, ${tx2Pos.my.toFixed(2)}) m`
          : tx2Info && tx2Active
          ? `${tx2Info.pkt_rate || 0} Hz · ${tx2Info.rssi || "—"} dBm`
          : "waiting";
        ctx.fillText(tx2Sub, lbl.sx, lbl.sy + 12);
      } else if (item.kind === "mac_desk") {

        drawSeg([rxPos.x, 0.01, rxPos.z], [rxPos.x, rxPos.y - 0.02, rxPos.z], "rgba(125, 211, 252, 0.32)", 1.1);
        drawRoomBox(
          [rxPos.x, rxPos.y, rxPos.z],
          [0.09, 0.016, 0.06],
          "#1f7a4c",
          "#145334",
          "#52c48c"
        );
        const lbl = proj(rxPos.x, rxPos.y + 0.16, rxPos.z);
        if (showDevicesDock && !isSpyMode) {
          const isD = draggingDeviceId === "rx";
          const fp = proj(rxPos.x, 0.015, rxPos.z);
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.arc(fp.sx, fp.sy, isD ? 18 : 13, 0, Math.PI * 2);
          ctx.strokeStyle = isD ? "#fde68a" : "#38bdf8";
          ctx.lineWidth = isD ? 2.2 : 1.4;
          ctx.stroke();
          ctx.restore();
        }
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '600 11px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = "#e6eef8";
        ctx.fillText("Pi 4B (RX)", lbl.sx, lbl.sy);
        ctx.font = '10px "IBM Plex Mono", monospace';
        ctx.fillStyle = isMotion ? "#fbbf24" : "#8ab4df";
        ctx.fillText(
          showDevicesDock
            ? `(${rxPos.mx.toFixed(2)}, ${rxPos.my.toFixed(2)}) m`
            : hasSignal && latestSnap.rssi
            ? `${latestSnap.rssi} dBm`
            : "Nexmon CSI",
          lbl.sx,
          lbl.sy + 12
        );
      } else if (item.kind === "camera_ghost" && ghost3D !== null) {

        const gx = ghost3D.x;
        const gz = ghost3D.z;
        const gHover = 0.28;

        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        for (let s = 0; s <= 24; s++) {
          const a = (s / 24) * Math.PI * 2;
          const p = proj(gx + Math.cos(a) * 0.14, 0.014, gz + Math.sin(a) * 0.14);
          if (s === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.closePath();
        ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();

        drawSeg([gx, 0.014, gz], [gx, gHover - 0.07, gz], "rgba(52, 211, 153, 0.55)", 1.2);

        const gSphP = proj(gx, gHover, gz);
        const gR = Math.max(10, 16 * gSphP.persp * roomCam.zoom);
        ctx.beginPath();
        ctx.arc(gSphP.sx, gSphP.sy, gR, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(52, 211, 153, 0.24)";
        ctx.fill();
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(110, 231, 183, 0.92)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();

        const gTag = proj(gx, gHover + 0.22, gz);
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '500 10.5px "IBM Plex Mono", monospace';
        ctx.fillStyle = "#6ee7b7";
        ctx.fillText(
          `CAMERA ${ds.latest_label.x.toFixed(2)}m, ${ds.latest_label.y.toFixed(2)}m`,
          gTag.sx,
          gTag.sy
        );
      } else if (item.kind === "sphere_target") {

        const hx = smoothTargetX;
        const hz = smoothTargetY;
        const op = targetOpacity;
        const hoverY = 0.28 + Math.sin(simPhase * 1.6) * 0.02;
        const coreRGB = isMotion ? "244, 162, 38" : "56, 189, 248";

        const pulseWave = 0.10 + ((radarSweep * 0.14) % 0.32);
        const pulseA = Math.max(0, (1 - (pulseWave - 0.10) / 0.32) * 0.65 * op);
        for (const [rad, alpha, dashed] of [
          [0.14, 0.88 * op, false],
          [0.23, 0.45 * op, true],
          [pulseWave, pulseA, false],
        ]) {
          ctx.save();
          if (dashed) ctx.setLineDash([5, 4]);
          ctx.beginPath();
          for (let s = 0; s <= 28; s++) {
            const a = (s / 28) * Math.PI * 2 + (dashed ? radarSweep : 0);
            const p = proj(hx + Math.cos(a) * rad, 0.012, hz + Math.sin(a) * rad);
            if (s === 0) ctx.moveTo(p.sx, p.sy);
            else ctx.lineTo(p.sx, p.sy);
          }
          ctx.closePath();
          ctx.strokeStyle = `rgba(${coreRGB}, ${alpha})`;
          ctx.lineWidth = rad === 0.14 ? 1.8 : 1.2;
          ctx.stroke();
          ctx.restore();
        }

        const footP = proj(hx, 0.012, hz);
        const sphP = proj(hx, hoverY, hz);
        const fGrad = ctx.createRadialGradient(footP.sx, footP.sy, 2, footP.sx, footP.sy, 30);
        fGrad.addColorStop(0, `rgba(${coreRGB}, ${0.50 * op})`);
        fGrad.addColorStop(1, `rgba(${coreRGB}, 0)`);
        ctx.fillStyle = fGrad;
        ctx.beginPath();
        ctx.arc(footP.sx, footP.sy, 30, 0, Math.PI * 2);
        ctx.fill();

        drawSeg([hx, 0.012, hz], [hx, hoverY - 0.09, hz], `rgba(${coreRGB}, ${0.65 * op})`, 1.4);

        const sphR = Math.max(13, 21 * sphP.persp * roomCam.zoom);
        const aura = ctx.createRadialGradient(sphP.sx, sphP.sy, sphR * 0.2, sphP.sx, sphP.sy, sphR * 2.5);
        aura.addColorStop(0, `rgba(${coreRGB}, ${0.52 * op})`);
        aura.addColorStop(0.5, `rgba(${coreRGB}, ${0.18 * op})`);
        aura.addColorStop(1, `rgba(${coreRGB}, 0)`);
        ctx.fillStyle = aura;
        ctx.beginPath();
        ctx.arc(sphP.sx, sphP.sy, sphR * 2.5, 0, Math.PI * 2);
        ctx.fill();

        const bodyGrad = ctx.createRadialGradient(
          sphP.sx - sphR * 0.34,
          sphP.sy - sphR * 0.34,
          sphR * 0.1,
          sphP.sx,
          sphP.sy,
          sphR
        );
        bodyGrad.addColorStop(0, `rgba(255, 252, 240, ${0.96 * op})`);
        bodyGrad.addColorStop(0.35, `rgba(${coreRGB}, ${0.92 * op})`);
        bodyGrad.addColorStop(1, `rgba(12, 34, 62, ${0.92 * op})`);
        ctx.fillStyle = bodyGrad;
        ctx.beginPath();
        ctx.arc(sphP.sx, sphP.sy, sphR, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = `rgba(255, 255, 255, ${0.78 * op})`;
        ctx.lineWidth = 1.4;
        ctx.stroke();

        const ringR = 0.155;
        ctx.beginPath();
        for (let s = 0; s <= 28; s++) {
          const a = (s / 28) * Math.PI * 2 + simPhase * 0.8;
          const p = proj(
            hx + Math.cos(a) * ringR,
            hoverY + Math.sin(a) * 0.03,
            hz + Math.sin(a) * ringR
          );
          if (s === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.strokeStyle = `rgba(255, 247, 230, ${0.42 * op})`;
        ctx.lineWidth = 1.0;
        ctx.stroke();

        const tagP = proj(hx, hoverY + 0.24, hz);
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.font = '600 11.5px "IBM Plex Mono", monospace';
        ctx.fillStyle = `rgba(255, 247, 230, ${0.95 * op})`;
        let tagText = "TARGET";
        if (hasContinuousTarget) {
          tagText = `${pos.x.toFixed(2)}m, ${pos.y.toFixed(2)}m`;
        } else if (loc && loc.predicted_zone) {
          const zPredObj = zones.find((z) => z.id === loc.predicted_zone);
          tagText = zPredObj
            ? `${zPredObj.short.toUpperCase()} ${Math.round((loc.confidence || 0) * 100)}%`
            : "TARGET";
        }
        ctx.fillText(tagText, tagP.sx, tagP.sy);
      }
    }

    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const txHudSuffix = hasTx2
      ? ` · ${txArr.filter((t) => t && t.active).length || (pos && pos.n_tx) || 2} TX`
      : "";
    if (isSpyMode) {
      ctx.font = '600 12px "IBM Plex Mono", monospace';
      ctx.fillStyle = hasContinuousTarget ? (isMotion ? "#fbbf24" : "#7dd3fc") : "#34d399";
      const rateStr = latestSnap ? `${latestSnap.pkt_rate || 0} Hz` : "-- Hz";
      if (hasContinuousTarget) {
        const pct = Math.round((pos.confidence || 0) * 100);
        ctx.fillText(
          `SPY MODE  |  X ${pos.x.toFixed(2)}m   Y ${pos.y.toFixed(2)}m  |  CONF ${pct}%  |  CSI ${rateStr}${txHudSuffix}`,
          18,
          16
        );
      } else if (useContinuous && hasSignal && !pos.present) {
        ctx.fillText(`SPY MODE  |  ROOM EMPTY  |  CSI ${rateStr}${txHudSuffix}`, 18, 16);
      } else {
        ctx.fillText(`SPY MODE  |  WAITING FOR MODEL / SIGNAL  |  CSI ${rateStr}${txHudSuffix}`, 18, 16);
      }
    } else if (showZoneFallback && loc && loc.rec_state === "countdown") {
      const zObj = zones.find((z) => z.id === loc.rec_zone);
      ctx.font = '600 13px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = "#fbbf24";
      ctx.fillText(
        `Move to position: ${zObj ? zObj.name : loc.rec_zone} — recording starts in ${Math.ceil(loc.rec_remaining)} s`,
        14,
        12
      );
    } else if (showZoneFallback && loc && loc.rec_state === "recording") {
      const zObj = zones.find((z) => z.id === loc.rec_zone);
      ctx.font = '600 13px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = "#38bdf8";
      ctx.fillText(
        `Recording fingerprint (${zObj ? zObj.short : ""}) — ${Math.round(loc.rec_progress * 100)}% (until double chime)`,
        14,
        12
      );
    } else if (useContinuous && hasSignal) {
      ctx.font = '600 13px "IBM Plex Sans", sans-serif';
      const nTxLabel = pos.n_tx && pos.n_tx > 1 ? `, ${pos.n_tx} TX` : "";
      if (!pos.present) {
        ctx.fillStyle = "#34d399";
        ctx.fillText(
          `Room Empty (${pos.model_type}${nTxLabel}, ${pos.infer_ms ? pos.infer_ms.toFixed(1) : "0.0"} ms)`,
          14,
          12
        );
      } else {
        ctx.fillStyle = isMotion ? "#fbbf24" : "#7dd3fc";
        const pct = Math.round((pos.confidence || 0) * 100);
        ctx.fillText(
          `CSI Position: x=${pos.x.toFixed(2)} m, y=${pos.y.toFixed(2)} m (${pos.model_type}${nTxLabel}, ${pct}%, ${pos.infer_ms ? pos.infer_ms.toFixed(1) : "0.0"} ms)`,
          14,
          12
        );
      }
    } else if (showZoneFallback && loc && loc.ready && hasSignal) {
      const zObj = zones.find((z) => z.id === loc.predicted_zone);
      const pct = Math.round((loc.confidence || 0) * 100);
      ctx.font = '600 13px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = loc.predicted_zone === "empty" ? "#34d399" : isMotion ? "#fbbf24" : "#7dd3fc";
      ctx.fillText(
        loc.predicted_zone === "empty"
          ? `Room Empty (${pct}%)`
          : `4-Zone Fallback: ${zObj ? zObj.name : ""} (${pct}%)`,
        14,
        12
      );
    } else {
      ctx.font = '500 12px "IBM Plex Sans", sans-serif';
      ctx.fillStyle = "#9ab3cc";
      ctx.fillText(
        "Continuous model (model.npz) not loaded — train a model or enable 4 Zones",
        14,
        12
      );
    }

    if (!isSpyMode && hasTx2 && liveErrM === null) {
      const activeCnt = txArr.filter((t) => t && t.active).length;
      const devSrc = deviceLayoutState ? deviceLayoutState.source : "default";
      const devTag =
        devSrc === "tomography"
          ? ` · Auto ${deviceLayoutState.n_tx_used || 2}-TX Tomography`
          : devSrc === "live_rf"
          ? " · Auto Live RF"
          : devSrc === "manual"
          ? " · Custom Layout"
          : "";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.fillStyle = activeCnt >= 2 ? "#7dd3fc" : "#fbbf24";
      ctx.fillText(
        (activeCnt >= 2
          ? `2 TX active: Pico 2 W + ESP32 → Pi 4B`
          : `Multi-TX mode: ${activeCnt}/${Math.max(2, txArr.length)} active`) + devTag,
        14,
        32
      );
    }

    if (!isSpyMode && liveErrM !== null) {
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = '600 11.5px "IBM Plex Mono", monospace';
      ctx.fillStyle = "#6ee7b7";
      const avgStr = liveErrorEma !== null ? ` (avg ${liveErrorEma.toFixed(2)} m)` : "";
      ctx.fillText(`Error vs camera: ${liveErrM.toFixed(2)} m${avgStr}`, 14, 32);
    }

    if (!isSpyMode) {
      ctx.textAlign = "right";
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillStyle = "rgba(154, 179, 204, 0.72)";
      ctx.fillText("Drag to orbit 3D", width - 14, 13);
    }
  }

  function project3D(x, y, z, cx, cy, scale, cosY, sinY, cosP, sinP) {

    const rx = x * cosY - z * sinY;
    const rz0 = x * sinY + z * cosY;
    const ry = y * cosP - rz0 * sinP;
    const rz = y * sinP + rz0 * cosP;

    const camDist = 3.9;
    const depth = camDist - rz;
    const persp = depth > 0.35 ? camDist / depth : camDist / 0.35;
    return {
      sx: cx + rx * scale * persp,
      sy: cy - ry * scale * persp,
      rz,
      persp,
    };
  }

  function draw3DBox(ctx, center, half, projFn, fillTop, fillSide, strokeColor) {
    const [cx0, cy0, cz0] = center;
    const [hx, hy, hz] = half;
    const corners = [
      [cx0 - hx, cy0 - hy, cz0 - hz],
      [cx0 + hx, cy0 - hy, cz0 - hz],
      [cx0 + hx, cy0 - hy, cz0 + hz],
      [cx0 - hx, cy0 - hy, cz0 + hz],
      [cx0 - hx, cy0 + hy, cz0 - hz],
      [cx0 + hx, cy0 + hy, cz0 - hz],
      [cx0 + hx, cy0 + hy, cz0 + hz],
      [cx0 - hx, cy0 + hy, cz0 + hz],
    ].map(([x, y, z]) => projFn(x, y, z));

    const faces = [
      { idx: [4, 5, 6, 7], color: fillTop },
      { idx: [0, 1, 5, 4], color: fillSide },
      { idx: [2, 3, 7, 6], color: fillSide },
      { idx: [1, 2, 6, 5], color: fillSide },
      { idx: [3, 0, 4, 7], color: fillSide },
    ];

    faces.sort((a, b) => {
      const za = a.idx.reduce((s, k) => s + corners[k].rz, 0) / 4;
      const zb = b.idx.reduce((s, k) => s + corners[k].rz, 0) / 4;
      return za - zb;
    });

    ctx.lineWidth = 1;
    for (const face of faces) {
      ctx.beginPath();
      face.idx.forEach((k, i) => {
        const pt = corners[k];
        if (i === 0) ctx.moveTo(pt.sx, pt.sy);
        else ctx.lineTo(pt.sx, pt.sy);
      });
      ctx.closePath();
      ctx.fillStyle = face.color;
      ctx.fill();
      ctx.strokeStyle = strokeColor;
      ctx.stroke();
    }
  }

  function renderFresnel3D(dt) {
    const { width, height, dpr } = resizeCanvas(waterfallCanvas);
    const ctx = waterfallCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (!cam.dragging && !cam.userInteracted && !prefersReducedMotion) {
      cam.targetYaw = DEFAULT_CAM.yaw + Math.sin(performance.now() * 0.00032) * 0.14;
      cam.targetPitch = DEFAULT_CAM.pitch + Math.cos(performance.now() * 0.00024) * 0.04;
    }
    const ease = Math.min(1, dt * 10);
    cam.yaw += (cam.targetYaw - cam.yaw) * ease;
    cam.pitch += (cam.targetPitch - cam.pitch) * ease;
    cam.zoom += (cam.targetZoom - cam.zoom) * ease;

    const hasSignal = Boolean(latestSnap && latestSnap.signal_active);
    if (!frozen) {
      const lerpRate = Math.min(1, dt * 14);
      const deltaArr = hasSignal && latestSnap.delta ? latestSnap.delta : null;
      const ampArr = hasSignal && latestSnap.amp ? latestSnap.amp : null;
      const baseArr = hasSignal && latestSnap.base ? latestSnap.base : null;

      for (let i = 0; i < NUM_SC; i++) {
        const targetD = deltaArr ? deltaArr[i] || 0 : 0;
        const targetS = ampArr && baseArr ? (ampArr[i] - baseArr[i]) * 18.0 : 0;
        liveDeltaSmooth[i] += (targetD - liveDeltaSmooth[i]) * lerpRate;
        liveSignedShift[i] += (targetS - liveSignedShift[i]) * lerpRate;
      }

      if (!prefersReducedMotion) {
        const pktFactor = hasSignal ? Math.max(0.45, Math.min(1.6, (latestSnap.pkt_rate || 30) / 40)) : 0.25;
        simPhase += dt * (1.8 + pktFactor * 1.1);
        wavePulsePhase = (wavePulsePhase + dt * 0.42 * pktFactor) % 1.0;
      }
    }

    ctx.fillStyle = "#0b1526";
    ctx.fillRect(0, 0, width, height);

    const cx = width * 0.5;
    const cy = height * 0.49;
    const baseScale = Math.min(width * 0.32, height * 0.54) * cam.zoom;

    const cosY = Math.cos(cam.yaw);
    const sinY = Math.sin(cam.yaw);
    const cosP = Math.cos(cam.pitch);
    const sinP = Math.sin(cam.pitch);

    const proj = (x, y, z) => project3D(x, y, z, cx, cy, baseScale, cosY, sinY, cosP, sinP);

    let avgDelta = 0;
    let maxDelta = 0;
    for (let i = 0; i < NUM_SC; i++) {
      avgDelta += liveDeltaSmooth[i];
      if (liveDeltaSmooth[i] > maxDelta) maxDelta = liveDeltaSmooth[i];
    }
    avgDelta /= NUM_SC;
    const isMotion =
      hasSignal && (latestSnap.state === "motion" || latestSnap.state === "strong_motion");
    const energyLevel = Math.min(1, avgDelta * 1.65 + maxDelta * 0.35);

    const centerPt = proj(0, 0, 0);
    const haloRadius = baseScale * (0.95 + energyLevel * 0.35);
    const haloGrad = ctx.createRadialGradient(
      centerPt.sx,
      centerPt.sy,
      8,
      centerPt.sx,
      centerPt.sy,
      haloRadius
    );
    if (isMotion) {
      haloGrad.addColorStop(0, `rgba(244, 162, 38, ${0.14 + energyLevel * 0.16})`);
      haloGrad.addColorStop(0.55, `rgba(22, 138, 173, ${0.08 + energyLevel * 0.08})`);
      haloGrad.addColorStop(1, "rgba(11, 21, 38, 0)");
    } else {
      haloGrad.addColorStop(0, `rgba(22, 138, 173, ${0.10 + energyLevel * 0.12})`);
      haloGrad.addColorStop(0.6, "rgba(21, 67, 114, 0.06)");
      haloGrad.addColorStop(1, "rgba(11, 21, 38, 0)");
    }
    ctx.fillStyle = haloGrad;
    ctx.fillRect(0, 0, width, height);

    const FLOOR_Y = -0.78;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(110, 152, 198, 0.13)";

    for (let gx = -1.6; gx <= 1.601; gx += 0.4) {
      const a = proj(gx, FLOOR_Y, -1.0);
      const b = proj(gx, FLOOR_Y, 1.0);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    }
    for (let gz = -1.0; gz <= 1.001; gz += 0.4) {
      const a = proj(-1.6, FLOOR_Y, gz);
      const b = proj(1.6, FLOOR_Y, gz);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    }

    const HALF_LINK = 1.24;
    const BASE_R = 0.49;
    ctx.beginPath();
    for (let s = 0; s <= 48; s++) {
      const ang = (s / 48) * Math.PI * 2;
      const sx = Math.cos(ang) * HALF_LINK;
      const sz = Math.sin(ang) * BASE_R;
      const p = proj(sx, FLOOR_Y, sz);
      if (s === 0) ctx.moveTo(p.sx, p.sy);
      else ctx.lineTo(p.sx, p.sy);
    }
    ctx.closePath();
    ctx.fillStyle = isMotion ? "rgba(244, 162, 38, 0.07)" : "rgba(22, 138, 173, 0.06)";
    ctx.fill();
    ctx.strokeStyle = "rgba(120, 165, 215, 0.22)";
    ctx.stroke();

    const txAnchor = proj(-HALF_LINK, 0, 0);
    const rxAnchor = proj(HALF_LINK, 0, 0);
    ctx.save();
    ctx.setLineDash([4, 5]);
    ctx.strokeStyle = "rgba(160, 195, 232, 0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(txAnchor.sx, txAnchor.sy);
    ctx.lineTo(rxAnchor.sx, rxAnchor.sy);
    ctx.stroke();
    ctx.restore();

    const THETA_STEPS = 32;
    const MERIDIANS = 14;
    const rings = new Array(NUM_SC);
    const ghostRings = new Array(NUM_SC);

    for (let i = 0; i < NUM_SC; i++) {
      const u = -0.92 + (i / (NUM_SC - 1)) * 1.84;
      const x = u * HALF_LINK;
      const r0 = BASE_R * Math.sqrt(Math.max(0.02, 1 - u * u));
      const d = liveDeltaSmooth[i];
      const shift = Math.max(-1.2, Math.min(1.2, liveSignedShift[i]));

      const pts = new Array(THETA_STEPS);
      const gPts = new Array(THETA_STEPS);
      let zSum = 0;

      for (let t = 0; t < THETA_STEPS; t++) {
        const theta = (t / THETA_STEPS) * Math.PI * 2;
        const cosT = Math.cos(theta);
        const sinT = Math.sin(theta);

        gPts[t] = proj(x, r0 * sinT, r0 * cosT);

        const ripple1 = Math.sin(3 * theta + i * 0.34 - simPhase * 2.1);
        const ripple2 = Math.cos(2 * theta - i * 0.22 + simPhase * 1.4);
        const radialScale =
          1.0 +
          0.26 * d +
          0.06 * shift +
          d * (0.20 * ripple1 + 0.10 * ripple2);
        const r = Math.max(0.05, r0 * radialScale);

        const p = proj(x, r * sinT, r * cosT);
        pts[t] = p;
        zSum += p.rz;
      }

      rings[i] = { i, u, x, d, pts, avgZ: zSum / THETA_STEPS };
      ghostRings[i] = gPts;
    }

    ctx.strokeStyle = "rgba(148, 179, 212, 0.11)";
    ctx.lineWidth = 1;
    for (let m = 0; m < 8; m++) {
      const tIdx = Math.floor((m / 8) * THETA_STEPS);
      ctx.beginPath();
      ctx.moveTo(txAnchor.sx, txAnchor.sy);
      for (let i = 0; i < NUM_SC; i += 2) {
        const p = ghostRings[i][tIdx];
        ctx.lineTo(p.sx, p.sy);
      }
      ctx.lineTo(rxAnchor.sx, rxAnchor.sy);
      ctx.stroke();
    }

    const drawItems = [];

    for (let i = 0; i < NUM_SC; i++) {
      const ring = rings[i];
      if (i % 2 === 0 || ring.d > 0.35) {
        drawItems.push({ kind: "ring", z: ring.avgZ, ring });
      }
    }

    if (hasSignal) {
      for (let pIdx = 0; pIdx < 3; pIdx++) {
        const frac = (wavePulsePhase + pIdx / 3) % 1.0;
        const scFloat = frac * (NUM_SC - 1);
        const scIdx = Math.min(NUM_SC - 1, Math.max(0, Math.round(scFloat)));
        const ring = rings[scIdx];
        const edgeFade = Math.sin(frac * Math.PI);
        drawItems.push({
          kind: "pulse",
          z: ring.avgZ + 0.01,
          ring,
          fade: edgeFade,
        });
      }
    }

    const txDepth = txAnchor.rz;
    const rxDepth = rxAnchor.rz;
    drawItems.push({ kind: "pico", z: txDepth });
    drawItems.push({ kind: "pi4", z: rxDepth });

    drawItems.sort((a, b) => a.z - b.z);

    for (let m = 0; m < MERIDIANS; m++) {
      const tIdx = Math.floor((m / MERIDIANS) * THETA_STEPS);
      for (let i = 0; i < NUM_SC - 1; i++) {
        const p0 = rings[i].pts[tIdx];
        const p1 = rings[i + 1].pts[tIdx];
        const dSeg = (rings[i].d + rings[i + 1].d) * 0.5;
        const depthAlpha = Math.max(0.14, Math.min(0.85, 0.32 + (p0.rz + 0.9) * 0.24));
        const colorVal = Math.min(1, 0.24 + dSeg * 0.76);
        ctx.strokeStyle = lutColor(colorVal, (0.20 + dSeg * 0.52) * depthAlpha);
        ctx.lineWidth = 0.8 + dSeg * 1.25;
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.stroke();
      }

      const firstPt = rings[0].pts[tIdx];
      const lastPt = rings[NUM_SC - 1].pts[tIdx];
      ctx.strokeStyle = "rgba(56, 152, 204, 0.26)";
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(txAnchor.sx, txAnchor.sy);
      ctx.lineTo(firstPt.sx, firstPt.sy);
      ctx.moveTo(lastPt.sx, lastPt.sy);
      ctx.lineTo(rxAnchor.sx, rxAnchor.sy);
      ctx.stroke();
    }

    for (const item of drawItems) {
      if (item.kind === "ring") {
        const { pts, d } = item.ring;
        const colorVal = Math.min(1, 0.22 + d * 0.78);
        const alpha = 0.20 + d * 0.72;
        ctx.beginPath();
        for (let t = 0; t < THETA_STEPS; t++) {
          const p = pts[t];
          if (t === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.closePath();
        if (d > 0.42) {
          ctx.fillStyle = lutColor(colorVal, (d - 0.35) * 0.18);
          ctx.fill();
        }
        ctx.strokeStyle = lutColor(colorVal, alpha);
        ctx.lineWidth = 0.9 + d * 1.9;
        ctx.stroke();
      } else if (item.kind === "pulse") {
        const { pts, d } = item.ring;
        const fade = item.fade;
        ctx.beginPath();
        for (let t = 0; t < THETA_STEPS; t++) {
          const p = pts[t];
          if (t === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.closePath();
        ctx.strokeStyle =
          d > 0.45
            ? `rgba(255, 243, 210, ${0.82 * fade})`
            : `rgba(125, 211, 252, ${0.58 * fade})`;
        ctx.lineWidth = 1.6 + d * 1.4;
        ctx.stroke();
      } else if (item.kind === "pico") {

        const foot = proj(-HALF_LINK - 0.1, FLOOR_Y, 0);
        const top = proj(-HALF_LINK - 0.1, -0.02, 0);
        ctx.strokeStyle = "rgba(148, 179, 212, 0.35)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(foot.sx, foot.sy);
        ctx.lineTo(top.sx, top.sy);
        ctx.stroke();

        const isEspOnly3d = (() => {
          const vt = getVisibleTxInfo();
          return vt.showEsp32 && !vt.showPico;
        })();

        draw3DBox(
          ctx,
          [-HALF_LINK - 0.1, 0, 0],
          [0.12, 0.022, 0.055],
          proj,
          isEspOnly3d ? "#0284c7" : "#198754",
          isEspOnly3d ? "#0369a1" : "#11633d",
          isEspOnly3d ? "#7dd3fc" : "#4ade80"
        );

        draw3DBox(
          ctx,
          [-HALF_LINK + 0.01, 0.015, 0],
          [0.025, 0.01, 0.035],
          proj,
          "#e2e8f0",
          "#94a3b8",
          "#ffffff"
        );

        const ledPt = proj(-HALF_LINK - 0.14, 0.03, 0.02);
        const pulseR = hasSignal ? 3.2 + Math.sin(simPhase * 4.5) * 1.1 : 2.5;
        ctx.beginPath();
        ctx.arc(ledPt.sx, ledPt.sy, pulseR, 0, Math.PI * 2);
        ctx.fillStyle = hasSignal ? (isEspOnly3d ? "#38bdf8" : "#4ade80") : "#64748b";
        ctx.fill();

        const lbl = proj(-HALF_LINK - 0.1, 0.24, 0);
        ctx.font = '600 12px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = "#e6eef8";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(isEspOnly3d ? "ESP32 (TX)" : "Pico 2 W (TX)", lbl.sx, lbl.sy);
        ctx.font = '10.5px "IBM Plex Mono", monospace';
        ctx.fillStyle = "#8ab4df";
        ctx.fillText("2.4 GHz OFDM", lbl.sx, lbl.sy + 14);
      } else if (item.kind === "pi4") {

        const foot = proj(HALF_LINK + 0.14, FLOOR_Y, 0);
        const top = proj(HALF_LINK + 0.14, -0.03, 0);
        ctx.strokeStyle = "rgba(148, 179, 212, 0.35)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(foot.sx, foot.sy);
        ctx.lineTo(top.sx, top.sy);
        ctx.stroke();

        draw3DBox(
          ctx,
          [HALF_LINK + 0.14, 0, 0],
          [0.16, 0.025, 0.11],
          proj,
          "#1f7a4c",
          "#145334",
          "#52c48c"
        );

        draw3DBox(
          ctx,
          [HALF_LINK + 0.12, 0.032, -0.01],
          [0.045, 0.012, 0.045],
          proj,
          "#cbd5e1",
          "#64748b",
          "#f8fafc"
        );
        draw3DBox(
          ctx,
          [HALF_LINK + 0.25, 0.042, 0.03],
          [0.04, 0.028, 0.055],
          proj,
          "#94a3b8",
          "#475569",
          "#e2e8f0"
        );

        const lbl = proj(HALF_LINK + 0.14, 0.26, 0);
        ctx.font = '600 12px "IBM Plex Sans", sans-serif';
        ctx.fillStyle = "#e6eef8";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText("Pi 4B (RX)", lbl.sx, lbl.sy);
        ctx.font = '10.5px "IBM Plex Mono", monospace';
        ctx.fillStyle = isMotion ? "#fbbf24" : "#8ab4df";
        const rssiTxt = hasSignal && latestSnap.rssi ? `${latestSnap.rssi} dBm` : "Nexmon CSI";
        ctx.fillText(rssiTxt, lbl.sx, lbl.sy + 14);
      }
    }

    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#8ca5bf";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("1st Fresnel Zone (52 subcarriers, -26…+26)", 14, 12);
  }

  function renderWaterfall2D() {
    const { width, height, dpr } = resizeCanvas(waterfallCanvas);
    const ctx = waterfallCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padLeft = 44;
    const padRight = 12;
    const padTop = 12;
    const padBottom = 26;
    const plotW = Math.max(10, width - padLeft - padRight);
    const plotH = Math.max(10, height - padTop - padBottom);

    ctx.fillStyle = "#0b1526";
    ctx.fillRect(0, 0, width, height);

    const srcBuf = viewMode === "delta" ? waterfallDelta : waterfallAmp;
    const pixels = offImg.data;
    const startCol = HISTORY_LEN - filledCount;

    for (let x = 0; x < HISTORY_LEN; x++) {
      const hasData = x >= startCol;
      const sampleIdx = hasData
        ? (writePos - filledCount + (x - startCol) + HISTORY_LEN) % HISTORY_LEN
        : -1;

      for (let sc = 0; sc < NUM_SC; sc++) {
        const y = NUM_SC - 1 - sc;
        const pIdx = (y * HISTORY_LEN + x) * 4;
        if (!hasData) {
          pixels[pIdx] = 11;
          pixels[pIdx + 1] = 21;
          pixels[pIdx + 2] = 38;
          pixels[pIdx + 3] = 255;
        } else {
          const val = srcBuf[sampleIdx * NUM_SC + sc];
          const lutIdx = Math.min(255, Math.max(0, Math.round(val * 255))) * 3;
          pixels[pIdx] = COLOR_LUT[lutIdx];
          pixels[pIdx + 1] = COLOR_LUT[lutIdx + 1];
          pixels[pIdx + 2] = COLOR_LUT[lutIdx + 2];
          pixels[pIdx + 3] = 255;
        }
      }
    }

    offCtx.putImageData(offImg, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offscreen, padLeft, padTop, plotW, plotH);

    ctx.strokeStyle = "rgba(180, 205, 232, 0.16)";
    ctx.lineWidth = 1;
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#9ab0c9";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    const yTicks = [
      { label: "+26", frac: 0.0 },
      { label: "+13", frac: 0.25 },
      { label: "DC", frac: 0.5 },
      { label: "-13", frac: 0.75 },
      { label: "-26", frac: 1.0 },
    ];

    for (const tick of yTicks) {
      const y = padTop + tick.frac * plotH;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.fillText(tick.label, padLeft - 7, y);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xTicks = [
      { label: "-15 s", frac: 0.0 },
      { label: "-10 s", frac: 1 / 3 },
      { label: "-5 s", frac: 2 / 3 },
      { label: "Now", frac: 1.0 },
    ];
    for (const tick of xTicks) {
      const x = padLeft + tick.frac * plotW;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
      const alignX = tick.frac === 1.0 ? x - 16 : tick.frac === 0.0 ? x + 16 : x;
      ctx.fillText(tick.label, alignX, padTop + plotH + 7);
    }

    ctx.strokeStyle = "rgba(180, 205, 232, 0.3)";
    ctx.strokeRect(padLeft + 0.5, padTop + 0.5, plotW - 1, plotH - 1);
  }

  function renderSeismograph() {
    const { width, height, dpr } = resizeCanvas(seismoCanvas);
    const ctx = seismoCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padLeft = 44;
    const padRight = 12;
    const padTop = 12;
    const padBottom = 22;
    const plotW = Math.max(10, width - padLeft - padRight);
    const plotH = Math.max(10, height - padTop - padBottom);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);

    const latestIdxForScale = (writePos - 1 + HISTORY_LEN) % HISTORY_LEN;
    const currentThr = filledCount > 0 ? thresholdHistory[latestIdxForScale] : 2.3;
    let maxVal = Math.max(4.5, currentThr * 2.1);
    for (let i = 0; i < filledCount; i++) {
      const idx = (writePos - filledCount + i + HISTORY_LEN) % HISTORY_LEN;
      if (motionHistory[idx] > maxVal) maxVal = motionHistory[idx];
    }
    maxVal = Math.min(35.0, maxVal * 1.15);

    ctx.strokeStyle = "#e6edf4";
    ctx.lineWidth = 1;
    ctx.font = '10.5px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#6c7d92";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let g = 0; g <= 2; g++) {
      const frac = g / 2;
      const y = padTop + plotH * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.fillText((maxVal * frac).toFixed(1), padLeft - 6, y);
    }

    if (filledCount >= 2) {
      const startCol = HISTORY_LEN - filledCount;
      const latestIdx = (writePos - 1 + HISTORY_LEN) % HISTORY_LEN;
      const thr = thresholdHistory[latestIdx];
      const thrY = padTop + plotH * (1 - Math.min(1, thr / maxVal));

      ctx.save();
      ctx.beginPath();
      ctx.rect(padLeft, padTop, plotW, Math.max(0, thrY - padTop));
      ctx.clip();

      ctx.beginPath();
      for (let i = 0; i < filledCount; i++) {
        const idx = (writePos - filledCount + i + HISTORY_LEN) % HISTORY_LEN;
        const x = padLeft + ((startCol + i) / (HISTORY_LEN - 1)) * plotW;
        const y = padTop + plotH * (1 - Math.min(1, motionHistory[idx] / maxVal));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      const lastX = padLeft + plotW;
      const firstX = padLeft + (startCol / (HISTORY_LEN - 1)) * plotW;
      ctx.lineTo(lastX, thrY);
      ctx.lineTo(firstX, thrY);
      ctx.closePath();
      ctx.fillStyle = "rgba(217, 72, 15, 0.20)";
      ctx.fill();
      ctx.restore();

      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#005fcc";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(padLeft, thrY);
      ctx.lineTo(padLeft + plotW, thrY);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      for (let i = 0; i < filledCount; i++) {
        const idx = (writePos - filledCount + i + HISTORY_LEN) % HISTORY_LEN;
        const x = padLeft + ((startCol + i) / (HISTORY_LEN - 1)) * plotW;
        const y = padTop + plotH * (1 - Math.min(1, motionHistory[idx] / maxVal));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      const latestMotion = motionHistory[latestIdx];
      ctx.strokeStyle = latestMotion >= thr ? "#d9480f" : "#142131";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    ctx.font = '10.5px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#6c7d92";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("-15 s", padLeft + 16, padTop + plotH + 5);
    ctx.fillText("-7.5 s", padLeft + plotW * 0.5, padTop + plotH + 5);
    ctx.fillText("Now", padLeft + plotW - 16, padTop + plotH + 5);
  }

  function renderProfile() {
    const { width, height, dpr } = resizeCanvas(profileCanvas);
    const ctx = profileCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padLeft = 34;
    const padRight = 10;
    const padTop = 12;
    const padBottom = 22;
    const plotW = Math.max(10, width - padLeft - padRight);
    const plotH = Math.max(10, height - padTop - padBottom);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);

    const yMax = 0.30;
    ctx.strokeStyle = "#eaeff4";
    ctx.lineWidth = 1;
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#6c7d92";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let g = 0; g <= 3; g++) {
      const val = (yMax * g) / 3;
      const y = padTop + plotH * (1 - g / 3);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), padLeft - 5, y);
    }

    if (latestSnap && latestSnap.signal_active && latestSnap.amp && latestSnap.amp.length === NUM_SC) {
      const amp = latestSnap.amp;
      const base = latestSnap.base || [];

      if (base.length === NUM_SC) {
        ctx.beginPath();
        for (let i = 0; i < NUM_SC; i++) {
          const x = padLeft + (i / (NUM_SC - 1)) * plotW;
          const y = padTop + plotH * (1 - Math.min(1, amp[i] / yMax));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        for (let i = NUM_SC - 1; i >= 0; i--) {
          const x = padLeft + (i / (NUM_SC - 1)) * plotW;
          const y = padTop + plotH * (1 - Math.min(1, base[i] / yMax));
          ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.fillStyle =
          latestSnap.state === "motion" || latestSnap.state === "strong_motion"
            ? "rgba(217, 72, 15, 0.18)"
            : "rgba(0, 95, 204, 0.12)";
        ctx.fill();

        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#7c8b9e";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        for (let i = 0; i < NUM_SC; i++) {
          const x = padLeft + (i / (NUM_SC - 1)) * plotW;
          const y = padTop + plotH * (1 - Math.min(1, base[i] / yMax));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();
      }

      ctx.beginPath();
      for (let i = 0; i < NUM_SC; i++) {
        const x = padLeft + (i / (NUM_SC - 1)) * plotW;
        const y = padTop + plotH * (1 - Math.min(1, amp[i] / yMax));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle =
        latestSnap.state === "motion" || latestSnap.state === "strong_motion" ? "#d9480f" : "#005fcc";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }

    ctx.fillStyle = "#6c7d92";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("-26", padLeft + 8, padTop + plotH + 5);
    ctx.fillText("0", padLeft + plotW * 0.5, padTop + plotH + 5);
    ctx.fillText("+26", padLeft + plotW - 10, padTop + plotH + 5);
  }

  function animationLoop(nowTs) {
    const dt = Math.min(0.05, Math.max(0.001, (nowTs - lastFrameTs) / 1000));
    lastFrameTs = nowTs;

    try {
      if (viewMode === "locator") {
        renderRoom3D(dt);
      } else if (viewMode === "training") {
        renderTrainingStudio(dt);
      } else if (viewMode === "fresnel3d") {
        renderFresnel3D(dt);
      } else {
        renderWaterfall2D();
      }
      renderSeismograph();
      renderProfile();
      renderCoverageHeatmap(dt);
    } catch (err) {
      if (typeof console !== "undefined" && console.error) {
        console.error("Render error:", err);
      }
    }
    window.requestAnimationFrame(animationLoop);
  }

  function setSpyMode(enabled) {
    isSpyMode = Boolean(enabled);
    if (isSpyMode && isTrainFullscreen) {
      setTrainFullscreen(false);
    }
    if (isSpyMode && viewMode !== "locator") {
      viewMode = "locator";
      segButtons.forEach((b) => {
        const active = b.dataset.mode === "locator";
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
    }
    document.body.classList.toggle("is-spy-mode", isSpyMode);
    if (spyModeBtn) spyModeBtn.setAttribute("aria-pressed", String(isSpyMode));
    if (spyExitBtn) spyExitBtn.hidden = !isSpyMode;
    updateViewportModeClasses();
  }

  function setTrainFullscreen(enabled) {
    isTrainFullscreen = Boolean(enabled);
    if (isTrainFullscreen) {
      if (isSpyMode) setSpyMode(false);
      if (viewMode !== "training") {
        viewMode = "training";
        segButtons.forEach((b) => {
          const active = b.dataset.mode === "training";
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
      }
      pollDatasetDetails();
      pollFloorMap();
    }
    document.body.classList.toggle("is-train-fullscreen", isTrainFullscreen);
    if (trainFullscreenBtn) trainFullscreenBtn.setAttribute("aria-pressed", String(isTrainFullscreen));
    if (trainFsBar) trainFsBar.hidden = !isTrainFullscreen;
    if (dockTrainFsBtn) dockTrainFsBtn.textContent = isTrainFullscreen ? "Exit (Esc)" : "Fullscreen (F)";
    updateViewportModeClasses();
  }

  function setViewMode(mode) {
    viewMode = mode;
    segButtons.forEach((b) => {
      const active = b.dataset.mode === mode;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    updateViewportModeClasses();
    if (mode === "training") {
      pollDatasetDetails();
    }
  }

  function updateViewportModeClasses() {
    const isFresnel = viewMode === "fresnel3d";
    const isLoc = viewMode === "locator";
    const isTrain = viewMode === "training";
    mainViewportFrame.classList.toggle("is-3d", isFresnel || isLoc || (isTrain && trainingLayout !== "2d"));
    orbitHint.hidden = !isFresnel || isSpyMode;
    locatorDock.hidden = !(isLoc && showZoneFallback) || isSpyMode;
    if (trainingDock) trainingDock.hidden = !isTrain || isSpyMode;
    if (devicesDock) {
      const canShowDev = (isLoc || isTrain) && showDevicesDock && !isSpyMode && !isTrainFullscreen;
      devicesDock.hidden = !canShowDev;
      const hasBottomDock = (isTrain && trainingDock && !trainingDock.hidden) || (isLoc && locatorDock && !locatorDock.hidden);
      devicesDock.classList.toggle("is-above-dock", Boolean(hasBottomDock));
    }
    if (devicesPanelBtn) {
      devicesPanelBtn.hidden = !(isLoc || isTrain);
      devicesPanelBtn.setAttribute("aria-pressed", String(showDevicesDock));
    }
    colorbarLegend.hidden = isLoc || isTrain || isSpyMode;
    if (zoneFallbackBtn) {
      zoneFallbackBtn.hidden = !isLoc;
      zoneFallbackBtn.setAttribute("aria-pressed", String(showZoneFallback));
    }
    if (ghostToggleBtn) {
      ghostToggleBtn.hidden = !isLoc;
      ghostToggleBtn.setAttribute("aria-pressed", String(showGhostMarker));
    }
    if (obstaclesToggleBtn) {
      obstaclesToggleBtn.hidden = !(isLoc || isTrain);
      obstaclesToggleBtn.setAttribute("aria-pressed", String(showObstacles));
    }

    if (viewMode === "locator") {
      viewportTitle.textContent = "3D Room — Continuous Wi-Fi CSI Tracking";
      waterfallSubtitle.textContent =
        "Smooth 3D sphere tracking in meters via model.npz + detected obstacles";
    } else if (viewMode === "training") {
      viewportTitle.textContent = "Dataset Recording Studio — 2D + 3D Coverage Map";
      waterfallSubtitle.textContent =
        "Large floor coverage map, 3D sample columns, target guidance, and inferred obstacles";
    } else if (viewMode === "fresnel3d") {
      const vt = getVisibleTxInfo();
      const txDesc = vt.hasBoth ? "Pico 2 W / ESP32" : vt.showEsp32 ? "ESP32" : "Pico 2 W";
      viewportTitle.textContent = "3D Fresnel Zone (52 Wi-Fi Subcarriers)";
      waterfallSubtitle.textContent =
        `Volumetric RF field model between ${txDesc} and Pi 4B driven by live CSI data`;
    } else if (viewMode === "delta") {
      viewportTitle.textContent = "52-Subcarrier Spectrogram";
      waterfallSubtitle.textContent = "Real-time RF deviation from the calm room baseline";
    } else {
      viewportTitle.textContent = "52-Subcarrier Spectrogram";
      waterfallSubtitle.textContent = "Normalized amplitude across all 52 active Wi-Fi subcarriers";
    }
  }

  function triggerZoneRecord(zoneId, append) {
    unlockCueAudio();
    const loc = latestSnap ? latestSnap.locator : null;
    if (loc && loc.rec_state !== "idle" && loc.rec_zone === zoneId) {
      postJSON("/api/locator/cancel", {});
      return;
    }
    postJSON("/api/locator/record", {
      zone_id: zoneId,
      countdown: 5.0,
      duration: 4.0,
      append: append !== false,
    });
  }

  dockButtons.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (e.shiftKey) {
        postJSON("/api/locator/clear", { zone_id: btn.dataset.zone });
        return;
      }
      triggerZoneRecord(btn.dataset.zone, true);
    });
    btn.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      e.stopPropagation();
      postJSON("/api/locator/clear", { zone_id: btn.dataset.zone });
    });
  });

  clearMapBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    postJSON("/api/locator/clear", {});
  });

  mainViewportFrame.addEventListener("pointerdown", (e) => {
    if (e.target.closest("button, a, input, label, .locator-dock, .training-dock, .devices-dock, .train-fs-bar, .spy-exit-btn")) return;

    if (showDevicesDock && e.button === 0 && !isSpyMode) {
      const rect = waterfallCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let hitDev = null;
      if (viewMode === "locator") {
        let bestD = 30;
        for (const t of lastDeviceHitTargets) {
          const d = Math.hypot(mx - t.sx, my - t.sy);
          if (d < bestD) {
            bestD = d;
            hitDev = t.id;
          }
        }
      } else if (viewMode === "training" && trainingLayout !== "3d" && lastCov2DBox && lastCov2DBox.nodes) {
        let bestD = 26;
        for (const k of ["rx", "pico", "esp32"]) {
          const pt = lastCov2DBox.nodes[k];
          if (!pt) continue;
          const d = Math.hypot(mx - pt.sx, my - pt.sy);
          if (d < bestD) {
            bestD = d;
            hitDev = k;
          }
        }
      }
      if (hitDev) {
        draggingDeviceId = hitDev;
        mainViewportFrame.classList.add("is-dragging");
        mainViewportFrame.setPointerCapture(e.pointerId);
        return;
      }
    }

    if (viewMode === "fresnel3d") {
      cam.dragging = true;
      cam.userInteracted = true;
      cam.lastX = e.clientX;
      cam.lastY = e.clientY;
      mainViewportFrame.classList.add("is-dragging");
      mainViewportFrame.setPointerCapture(e.pointerId);
    } else if (viewMode === "locator" && e.button === 0) {
      roomCam.dragging = true;
      roomCam.dragMoved = false;
      roomCam.downX = e.clientX;
      roomCam.downY = e.clientY;
      roomCam.lastX = e.clientX;
      roomCam.lastY = e.clientY;
      mainViewportFrame.classList.add("is-dragging");
      mainViewportFrame.setPointerCapture(e.pointerId);
    } else if (viewMode === "training" && trainingLayout !== "2d" && e.button === 0) {
      trainCam.dragging = true;
      trainCam.lastX = e.clientX;
      trainCam.lastY = e.clientY;
      mainViewportFrame.classList.add("is-dragging");
      mainViewportFrame.setPointerCapture(e.pointerId);
    }
  });

  mainViewportFrame.addEventListener("pointermove", (e) => {
    if (draggingDeviceId) {
      const rect = waterfallCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let pt = null;
      let rwCur = 4.0;
      let rdCur = 3.0;
      if (viewMode === "locator" && roomProjCtx) {
        pt = screenToRoomMeters3D(mx, my);
        rwCur = roomProjCtx.roomW;
        rdCur = roomProjCtx.roomD;
      } else if (viewMode === "training" && lastCov2DBox) {
        rwCur = lastCov2DBox.rw;
        rdCur = lastCov2DBox.rd;
        const xM = Math.max(0, Math.min(rwCur, ((mx - lastCov2DBox.ox) / Math.max(1, lastCov2DBox.mapW)) * rwCur));
        const yM = Math.max(0, Math.min(rdCur, ((my - lastCov2DBox.oy) / Math.max(1, lastCov2DBox.mapH)) * rdCur));
        pt = { x: Number(xM.toFixed(2)), y: Number(yM.toFixed(2)) };
      }
      if (pt) {
        if (!deviceLayoutState || !deviceLayoutState.devices) {
          deviceLayoutState = {
            room_w: rwCur,
            room_d: rdCur,
            source: "manual",
            devices: getDeviceRoomCoords(rwCur, rdCur),
          };
        }
        const devs = getDeviceRoomCoords(rwCur, rdCur);
        devs[draggingDeviceId] = { ...devs[draggingDeviceId], x: pt.x, y: pt.y };
        deviceLayoutState = {
          ...deviceLayoutState,
          room_w: rwCur,
          room_d: rdCur,
          source: "manual",
          devices: devs,
        };
        if (devStatusNote) {
          const nm = draggingDeviceId === "rx" ? "Pi 4B (RX)" : draggingDeviceId === "pico" ? "Pico 2 W (TX1)" : "ESP32 (TX2)";
          setText(devStatusNote, `Moving ${nm} → (${pt.x.toFixed(2)}, ${pt.y.toFixed(2)}) m`);
        }
      }
      return;
    }
    if (cam.dragging && viewMode === "fresnel3d") {
      const dx = e.clientX - cam.lastX;
      const dy = e.clientY - cam.lastY;
      cam.lastX = e.clientX;
      cam.lastY = e.clientY;
      cam.targetYaw += dx * 0.008;
      cam.targetPitch = Math.max(-0.85, Math.min(1.15, cam.targetPitch + dy * 0.007));
    } else if (roomCam.dragging && viewMode === "locator") {
      const dx = e.clientX - roomCam.lastX;
      const dy = e.clientY - roomCam.lastY;
      if (Math.hypot(e.clientX - roomCam.downX, e.clientY - roomCam.downY) > 6) {
        roomCam.dragMoved = true;
      }
      roomCam.lastX = e.clientX;
      roomCam.lastY = e.clientY;
      if (roomCam.dragMoved) {
        roomCam.targetYaw += dx * 0.008;
        roomCam.targetPitch = Math.max(0.14, Math.min(1.22, roomCam.targetPitch + dy * 0.006));
      }
    } else if (trainCam.dragging && viewMode === "training") {
      const dx = e.clientX - trainCam.lastX;
      const dy = e.clientY - trainCam.lastY;
      trainCam.lastX = e.clientX;
      trainCam.lastY = e.clientY;
      trainCam.targetYaw += dx * 0.008;
      trainCam.targetPitch = Math.max(0.16, Math.min(1.28, trainCam.targetPitch + dy * 0.006));
    }
  });

  function stopDrag(e) {
    if (draggingDeviceId) {
      const dragged = draggingDeviceId;
      draggingDeviceId = null;
      mainViewportFrame.classList.remove("is-dragging");
      if (deviceLayoutState && deviceLayoutState.devices) {
        postJSON("/api/devices/layout", {
          devices: deviceLayoutState.devices,
          room_w: deviceLayoutState.room_w,
          room_d: deviceLayoutState.room_d,
        }).then((res) => {
          if (res && res.layout) {
            syncDeviceLayoutUI(res.layout);
          }
        });
      }
      void dragged;
      return;
    }
    if (roomCam.dragging && viewMode === "locator" && !roomCam.dragMoved && e) {
      const rect = waterfallCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      for (const z of lastZoneHitRects) {
        const dx = mx - z.sx;
        const dy = my - z.sy;
        if (dx * dx + dy * dy <= z.r * z.r) {
          triggerZoneRecord(z.id, true);
          break;
        }
      }
    }
    cam.dragging = false;
    roomCam.dragging = false;
    trainCam.dragging = false;
    mainViewportFrame.classList.remove("is-dragging");
  }

  mainViewportFrame.addEventListener("pointerup", stopDrag);
  mainViewportFrame.addEventListener("pointercancel", () => {
    draggingDeviceId = null;
    cam.dragging = false;
    roomCam.dragging = false;
    trainCam.dragging = false;
    mainViewportFrame.classList.remove("is-dragging");
  });

  mainViewportFrame.addEventListener(
    "wheel",
    (e) => {
      if (viewMode === "fresnel3d") {
        e.preventDefault();
        cam.userInteracted = true;
        cam.targetZoom = Math.max(0.72, Math.min(1.55, cam.targetZoom - e.deltaY * 0.001));
      } else if (viewMode === "locator") {
        e.preventDefault();
        roomCam.targetZoom = Math.max(0.72, Math.min(1.65, roomCam.targetZoom - e.deltaY * 0.001));
      } else if (viewMode === "training" && trainingLayout !== "2d") {
        e.preventDefault();
        trainCam.targetZoom = Math.max(0.70, Math.min(1.65, trainCam.targetZoom - e.deltaY * 0.001));
      }
    },
    { passive: false }
  );

  mainViewportFrame.addEventListener("dblclick", (e) => {
    if (e.target.closest(".locator-dock, .training-dock, .devices-dock")) return;
    if (viewMode === "fresnel3d") {
      cam.userInteracted = false;
      cam.targetYaw = DEFAULT_CAM.yaw;
      cam.targetPitch = DEFAULT_CAM.pitch;
      cam.targetZoom = DEFAULT_CAM.zoom;
    } else if (viewMode === "locator") {
      roomCam.targetYaw = DEFAULT_ROOM_CAM.yaw;
      roomCam.targetPitch = DEFAULT_ROOM_CAM.pitch;
      roomCam.targetZoom = DEFAULT_ROOM_CAM.zoom;
    } else if (viewMode === "training") {
      trainCam.targetYaw = DEFAULT_TRAIN_CAM.yaw;
      trainCam.targetPitch = DEFAULT_TRAIN_CAM.pitch;
      trainCam.targetZoom = DEFAULT_TRAIN_CAM.zoom;
    }
  });

  if (coverageFrame) {
    coverageFrame.addEventListener("pointerdown", (e) => {
      if (sideCoverageView !== "3d" || e.button !== 0) return;
      trainCam.dragging = true;
      trainCam.lastX = e.clientX;
      trainCam.lastY = e.clientY;
      coverageFrame.classList.add("is-dragging");
      coverageFrame.setPointerCapture(e.pointerId);
    });
    coverageFrame.addEventListener("pointermove", (e) => {
      if (!trainCam.dragging || sideCoverageView !== "3d") return;
      const dx = e.clientX - trainCam.lastX;
      const dy = e.clientY - trainCam.lastY;
      trainCam.lastX = e.clientX;
      trainCam.lastY = e.clientY;
      trainCam.targetYaw += dx * 0.010;
      trainCam.targetPitch = Math.max(0.16, Math.min(1.28, trainCam.targetPitch + dy * 0.007));
    });
    const endSideDrag = () => {
      trainCam.dragging = false;
      coverageFrame.classList.remove("is-dragging");
    };
    coverageFrame.addEventListener("pointerup", endSideDrag);
    coverageFrame.addEventListener("pointercancel", endSideDrag);
    coverageFrame.addEventListener("dblclick", () => {
      if (sideCoverageView === "3d") {
        trainCam.targetYaw = DEFAULT_TRAIN_CAM.yaw;
        trainCam.targetPitch = DEFAULT_TRAIN_CAM.pitch;
        trainCam.targetZoom = DEFAULT_TRAIN_CAM.zoom;
      }
    });
  }

  async function postJSON(url, payload) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload || {}),
      });
      return await res.json();
    } catch (_err) {
      return null;
    }
  }

  function scheduleSettingsSync() {
    window.clearTimeout(settingsSyncTimer);
    settingsSyncTimer = window.setTimeout(() => {
      postJSON("/api/settings", {
        sensitivity_sigma: parseFloat(sensitivitySlider.value),
        ema_alpha: parseFloat(smoothingSlider.value),
      }).finally(() => {
        userDraggingSlider = false;
      });
    }, 90);
  }

  calibrateBtn.addEventListener("click", () => {
    postJSON("/api/calibrate", { duration: 3.0 });
  });

  resetCalBtn.addEventListener("click", () => {
    postJSON("/api/reset", {});
  });

  simWaveBtn.addEventListener("click", () => {
    postJSON("/api/sim-wave", {});
  });

  soundBtn.addEventListener("click", () => {
    setSoundEnabled(!soundEnabled);
  });

  snapshotBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    link.download = `wifi-csi-${viewMode}-${stamp}.png`;
    link.href = waterfallCanvas.toDataURL("image/png");
    link.click();
  });

  function toggleFreeze() {
    frozen = !frozen;
    freezeBtn.setAttribute("aria-pressed", String(frozen));
    freezeBtn.textContent = frozen ? "Resume Feed" : "Freeze Frame";
    if (latestSnap) updateHUD(latestSnap);
  }

  if (spyModeBtn) {
    spyModeBtn.addEventListener("click", () => setSpyMode(!isSpyMode));
  }
  if (spyExitBtn) {
    spyExitBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setSpyMode(false);
    });
  }
  if (trainFullscreenBtn) {
    trainFullscreenBtn.addEventListener("click", () => setTrainFullscreen(!isTrainFullscreen));
  }
  if (dockTrainFsBtn) {
    dockTrainFsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setTrainFullscreen(!isTrainFullscreen);
    });
  }
  if (trainFsExitBtn) {
    trainFsExitBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setTrainFullscreen(false);
    });
  }
  if (fsRecToggleBtn && recToggleBtn) {
    fsRecToggleBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      recToggleBtn.click();
    });
  }
  if (zoneFallbackBtn) {
    zoneFallbackBtn.addEventListener("click", () => {
      showZoneFallback = !showZoneFallback;
      updateViewportModeClasses();
    });
  }
  if (ghostToggleBtn) {
    ghostToggleBtn.addEventListener("click", () => {
      showGhostMarker = !showGhostMarker;
      liveErrorEma = null;
      updateViewportModeClasses();
    });
  }
  if (obstaclesToggleBtn) {
    obstaclesToggleBtn.addEventListener("click", () => {
      showObstacles = !showObstacles;
      updateViewportModeClasses();
    });
  }

  if (devicesPanelBtn) {
    devicesPanelBtn.addEventListener("click", () => {
      showDevicesDock = !showDevicesDock;
      if (showDevicesDock) {
        pollDeviceLayout();
      }
      updateViewportModeClasses();
      if (deviceLayoutState) syncDeviceLayoutUI(deviceLayoutState);
    });
  }

  if (autoPlaceBtn) {
    autoPlaceBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      setText(devStatusNote, "Running automatic 2-TX Fresnel device placement...");
      const res = await postJSON("/api/devices/auto", { mode: "auto" });
      if (res && res.layout) {
        if (res.layout.heatmaps) {
          deviceHeatmaps = res.layout.heatmaps;
          showRfShadow = true;
        }
        syncDeviceLayoutUI(res.layout);
      }
    });
  }

  if (liveRfPlaceBtn) {
    liveRfPlaceBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      setText(devStatusNote, "Estimating positions from live Pico + ESP32 RF telemetry...");
      const res = await postJSON("/api/devices/auto", { mode: "live_rf" });
      if (res && res.layout) {
        syncDeviceLayoutUI(res.layout);
      }
    });
  }

  if (rfShadowToggleBtn) {
    rfShadowToggleBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      showRfShadow = !showRfShadow;
      if (showRfShadow && !deviceHeatmaps) {
        await pollDeviceLayout();
      }
      rfShadowToggleBtn.setAttribute("aria-pressed", String(showRfShadow));
    });
  }

  if (swapTxRxBtn) {
    swapTxRxBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const res = await postJSON("/api/devices/swap", {});
      if (res && res.layout) {
        syncDeviceLayoutUI(res.layout);
      }
    });
  }

  if (resetDevicesBtn) {
    resetDevicesBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      showRfShadow = false;
      deviceHeatmaps = null;
      const res = await postJSON("/api/devices/reset", {});
      if (res && res.layout) {
        syncDeviceLayoutUI(res.layout);
      }
    });
  }

  function syncTrainingScopeUI(scope) {
    trainingScope = scope;
    trainScopeBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.trainScope === scope));
    sideScopeBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.sideScope === scope));
    updateTrainingCoachUI(latestSnap ? latestSnap.dataset : null);
  }

  trainViewBtns.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      trainingLayout = btn.dataset.trainView || "split";
      trainViewBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      updateViewportModeClasses();
    });
  });

  trainScopeBtns.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      syncTrainingScopeUI(btn.dataset.trainScope || "combined");
    });
  });

  sideCovBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      sideCoverageView = btn.dataset.sideCov || "2d";
      sideCovBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  sideScopeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      syncTrainingScopeUI(btn.dataset.sideScope || "combined");
    });
  });

  if (openBigTrainingBtn) {
    openBigTrainingBtn.addEventListener("click", () => {
      setViewMode("training");
    });
  }

  sideTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSideTab = btn.dataset.sidetab;
      sideTabBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      if (sidePaneMonitor) sidePaneMonitor.hidden = activeSideTab !== "monitor";
      if (sidePaneRecording) sidePaneRecording.hidden = activeSideTab !== "recording";
      if (activeSideTab === "recording") {
        pollDatasetDetails();
        pollFloorMap();
        if (!isSpyMode && viewMode !== "training") {
          setViewMode("training");
        }
      } else if (activeSideTab === "monitor" && viewMode === "training") {
        setViewMode("locator");
      }
    });
  });

  if (refreshSessionsBtn) {
    refreshSessionsBtn.addEventListener("click", () => pollDatasetDetails());
  }

  if (emptySessionCheck && trimEndsInput) {
    emptySessionCheck.addEventListener("change", () => {
      if (emptySessionCheck.checked && Number(trimEndsInput.value || 0) === 0) {
        trimEndsInput.value = "15";
      } else if (!emptySessionCheck.checked && Number(trimEndsInput.value || 0) === 15) {
        trimEndsInput.value = "0";
      }
    });
  }

  if (recToggleBtn) {
    recToggleBtn.addEventListener("click", async () => {
      const isRec = recToggleBtn.dataset.recording === "true";
      if (isRec) {
        if (recFeedback) recFeedback.textContent = "Saving .npz to disk...";
        const res = await postJSON("/api/dataset/stop", {});
        if (res && res.ok) {
          if (recFeedback) {
            const trimNote = res.trimmed_ends_s > 0
              ? `, trimmed ${res.trimmed_ends_s} s from each end`
              : (res.trim_skipped ? ", trim skipped (recording too short)" : "");
            recFeedback.textContent = `Saved ${res.file} (${res.csi_frames} frames, ${res.valid_pct}% valid${trimNote}).`;
          }
        } else if (recFeedback) {
          recFeedback.textContent = (res && res.error) || "Failed to stop recording.";
        }
        pollDatasetDetails();
        pollFloorMap();
      } else {
        const rawName = sessionNameInput ? sessionNameInput.value.trim() : "";
        const isEmpty = Boolean(emptySessionCheck && emptySessionCheck.checked);
        const trimEndsS = Math.max(0, Math.min(60, Number(trimEndsInput ? trimEndsInput.value : 0) || 0));
        const defaultName = isEmpty ? "empty_room" : "walk_session";
        const sName = rawName || `${defaultName}_${new Date().toISOString().slice(11, 19).replace(/:/g, "")}`;
        const url = `/api/dataset/start?session=${encodeURIComponent(sName)}&empty=${isEmpty ? "1" : "0"}&trim=${encodeURIComponent(trimEndsS)}`;
        const res = await postJSON(url, { session: sName, empty: isEmpty, trim_ends_s: trimEndsS });
        if (res && res.ok) {
          if (sessionNameInput && !rawName) sessionNameInput.value = res.session;
          if (recFeedback) {
            recFeedback.textContent = trimEndsS > 0
              ? `Recording: ${res.session} (auto-trim ±${trimEndsS} s start/end)...`
              : `Recording: ${res.session}...`;
          }
        } else if (recFeedback) {
          recFeedback.textContent = (res && res.error) || "Failed to start recording.";
        }
        pollDatasetDetails();
      }
    });
  }

  freezeBtn.addEventListener("click", toggleFreeze);

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.code === "Escape") {
      if (isTrainFullscreen) {
        e.preventDefault();
        setTrainFullscreen(false);
        return;
      }
      if (isSpyMode) {
        e.preventDefault();
        setSpyMode(false);
        return;
      }
    }
    if (e.code === "KeyF" && e.target.tagName !== "BUTTON" && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      setTrainFullscreen(!isTrainFullscreen);
      return;
    }
    if (e.code === "KeyS" && e.target.tagName !== "BUTTON" && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      setSpyMode(!isSpyMode);
      return;
    }
    if (e.code === "Space" && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      toggleFreeze();
    }
  });

  function syncDetectModeUI(mode) {
    detectButtons.forEach((b) => {
      const active = b.dataset.detect === mode;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    if (detectModeHint) {
      detectModeHint.textContent =
        mode === "presence"
          ? "Compares against the calibrated snapshot: detects someone in the room even when completely still."
          : "Reacts only to active movement; returns to calm ~1.5 s after stopping in a new spot.";
    }
  }

  detectButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.detect;
      syncDetectModeUI(mode);
      postJSON("/api/settings", { detect_mode: mode });
    });
  });

  segButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      setViewMode(btn.dataset.mode);
    });
  });

  sensitivitySlider.addEventListener("input", () => {
    userDraggingSlider = true;
    sensitivityOut.textContent = `${parseFloat(sensitivitySlider.value).toFixed(1)} σ`;
    scheduleSettingsSync();
  });

  smoothingSlider.addEventListener("input", () => {
    userDraggingSlider = true;
    smoothingOut.textContent = parseFloat(smoothingSlider.value).toFixed(2);
    scheduleSettingsSync();
  });

  function connectSSE() {
    const es = new EventSource("/events");
    es.onopen = () => {
      connectionBanner.hidden = true;
    };
    es.onmessage = (event) => {
      try {
        const snap = JSON.parse(event.data);
        latestSnap = snap;
        if (!frozen) {
          pushSample(snap);
        }
        updateHUD(snap);
      } catch (_err) {

      }
    };
    es.onerror = () => {
      connectionBanner.hidden = false;
    };
  }

  updateViewportModeClasses();
  pollFloorMap();
  pollDatasetDetails();
  pollDeviceLayout();
  connectSSE();
  window.requestAnimationFrame(animationLoop);
})();
