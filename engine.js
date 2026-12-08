/* Browser copy of the final models (EE 5331 project). Reproduces the scikit-learn preprocessing
   (median imputation + missing flags, scaling for LR, one-hot with rare/unseen grouping) and the
   Logistic Regression and XGBoost predictions. Verified against Python by test_engine.js. */
(function (root) {
  const WIDTH0 = ["deck_width_m", "roadway_width_m", "max_span_m", "main_spans"];
  const isNum = v => v !== null && v !== undefined && v !== "" && Number.isFinite(+v);

  // friendly record (year built, ADT, ...) -> the 29 predictors plus the zero-ADT flag
  function features(b, base) {
    const x = {};
    for (const k of ["deck_rating", "super_rating", "sub_rating", "truck_pct", "deck_width_m", "roadway_width_m",
      "max_span_m", "structure_len_m", "main_spans", "lanes_on", "skew_deg", "inspect_freq_months"]) {
      x[k] = isNum(b[k]) ? +b[k] : null;
    }
    for (const k of WIDTH0) if (x[k] === 0) x[k] = null; // zero is coded as missing, as in training
    x.bridge_age = isNum(b.yb) && +b.yb >= 1700 && +b.yb <= base ? base - b.yb : null;
    const rs = b.recon_status || "unknown";
    x.recon_status = rs;
    x.years_since_recon = rs === "reconstructed" && isNum(b.yr) && +b.yr >= 1700 && +b.yr <= base ? base - b.yr : null;
    if (rs === "reconstructed" && x.years_since_recon === null) x.recon_status = "unknown";
    const adt = isNum(b.adt) ? +b.adt : null;
    x.log_adt = adt === null ? null : Math.log1p(adt);
    x.zero_adt = adt === 0 ? 1 : 0;
    x.adt_count_age = isNum(b.adty) && +b.adty >= 1900 && +b.adty <= base ? base - b.adty : null;
    for (const k of ["channel_rating", "material_043A", "design_type_043B", "deck_type_107", "wearing_surface_108A",
      "membrane_108B", "deck_protection_108C", "functional_class_026", "owner_022", "maintenance_021",
      "design_load_031", "nhs_104"]) x[k] = b[k] == null || b[k] === "" ? "MISSING" : String(b[k]);
    return x;
  }

  // predictors -> model input vector, plus which predictor each column belongs to
  function transform(x, M, m) {
    const v = [], miss = [], grp = [];
    M.numeric.forEach((k, i) => { const ok = x[k] !== null; v.push(ok ? x[k] : m.medians[i]); miss.push(ok ? 0 : 1); grp.push(k); });
    m.indicators.forEach(i => { v.push(miss[i]); grp.push(M.numeric[i]); });
    if (m.mean) for (let i = 0; i < v.length; i++) v[i] = (v[i] - m.mean[i]) / m.scale[i];
    m.cats.forEach(c => {
      const j = c.keep.indexOf(x[c.name]);
      c.keep.forEach((_, q) => { v.push(q === j ? 1 : 0); grp.push(c.name); });
      if (c.infrequent) { v.push(j < 0 ? 1 : 0); grp.push(c.name); }
    });
    M.flags.forEach(k => { v.push(x[k]); grp.push("log_adt"); });
    return { v, grp };
  }

  const sig = z => 1 / (1 + Math.exp(-z));

  function predictLR(x, M) {
    const m = M.lr, t = transform(x, M, m);
    let z = m.intercept;
    const contrib = {};
    t.v.forEach((val, i) => {
      z += m.coef[i] * val;
      const g = t.grp[i];
      contrib[g] = (contrib[g] || 0) + m.coef[i] * (val - m.ref[i]);
    });
    return { p: sig(z), contrib };
  }

  function predictXGB(x, M) {
    const m = M.xgb, v = transform(x, M, m).v.map(Math.fround);
    if (!m.f32) { m.trees.forEach(t => { t[1] = t[1].map(Math.fround); }); m.f32 = true; } // float32 split values, as XGBoost compares
    let z = m.base_margin;
    for (const [f, thr, yes, no, val] of m.trees) {
      let i = 0;
      while (f[i] >= 0) i = v[f[i]] < thr[i] ? yes[i] : no[i];
      z += val[i];
    }
    return sig(z);
  }

  root.BridgeEngine = { features, transform, predictLR, predictXGB };
})(typeof window !== "undefined" ? window : globalThis);
