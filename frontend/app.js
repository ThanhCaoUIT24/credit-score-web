"use strict";

const FALLBACK_OPTIONS = {
  Occupation: [
    "Accountant", "Architect", "Developer", "Doctor", "Engineer",
    "Entrepreneur", "Journalist", "Lawyer", "Manager", "Mechanic",
    "Media_Manager", "Musician", "Scientist", "Teacher", "Writer"
  ],
  Month: [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
  ],
  Credit_Mix: ["Good", "Standard", "Bad"],
  Payment_of_Min_Amount: ["No", "Yes", "NM"],
  Spent: ["High", "Low"],
  Value_Payments: ["Small", "Medium", "Large"],
  loan_vocab: [
    "Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan",
    "Home Equity Loan", "Mortgage Loan", "Not Specified",
    "Payday Loan", "Personal Loan", "Student Loan"
  ]
};

const BUILTIN_SAMPLE = {
  Month: "January",
  Age: 32,
  Occupation: "Engineer",
  Annual_Income: 60000,
  Monthly_Inhand_Salary: 4800,
  Num_Bank_Accounts: 2,
  Num_Credit_Card: 3,
  Interest_Rate: 10.5,
  Num_of_Loan: 2,
  Type_of_Loan: ["Auto Loan", "Personal Loan"],
  Delay_from_due_date: 5,
  Num_of_Delayed_Payment: 1,
  Changed_Credit_Limit: 12.0,
  Num_Credit_Inquiries: 2,
  Credit_Mix: "Good",
  Outstanding_Debt: 12000,
  Credit_Utilization_Ratio: 30.0,
  Credit_History_Years: 10,
  Credit_History_Months_Part: 6,
  Payment_of_Min_Amount: "No",
  Total_EMI_per_month: 480,
  Amount_invested_monthly: 240,
  Spent: "High",
  Value_Payments: "Small",
  Monthly_Balance: 960
};

let serverSamples = [];
let sampleCursor = 0;

function populateSelect(selectId, options, defaultValue = null) {
  const select = document.getElementById(selectId);
  if (!select) return;
  select.replaceChildren();
  options.forEach((optVal) => {
    const opt = document.createElement("option");
    opt.value = optVal;
    opt.textContent = optVal;
    select.appendChild(opt);
  });
  if (defaultValue && options.includes(defaultValue)) {
    select.value = defaultValue;
  }
}

function renderLoanCheckboxes(loanVocab) {
  const container = document.getElementById("loan-checkboxes");
  container.replaceChildren();
  loanVocab.forEach((loanName) => {
    const label = document.createElement("label");
    label.className = "flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-xs text-slate-700 hover:bg-slate-50 cursor-pointer";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.name = "loan_type";
    cb.value = loanName;
    cb.className = "rounded border-slate-300 text-indigo-600 focus:ring-indigo-500";

    const span = document.createElement("span");
    span.textContent = loanName;

    label.appendChild(cb);
    label.appendChild(span);
    container.appendChild(label);
  });
}

function updateStatusBadge(isReady, text) {
  const badge = document.getElementById("status-badge");
  const dot = document.getElementById("status-dot");
  const label = document.getElementById("status-text");
  label.textContent = text;
  if (isReady) {
    badge.className = "inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200";
    dot.className = "w-2 h-2 rounded-full bg-emerald-500";
  } else {
    badge.className = "inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium bg-amber-50 text-amber-700 border border-amber-200";
    dot.className = "w-2 h-2 rounded-full bg-amber-500";
  }
}

function renderModelInfo(schema) {
  const card = document.getElementById("model-info-card");
  const metricsEl = document.getElementById("model-metrics");
  const featuresEl = document.getElementById("top-features");

  metricsEl.replaceChildren();
  featuresEl.replaceChildren();

  const metrics = schema.validation_metrics || {};
  Object.entries(metrics).forEach(([k, v]) => {
    const row = document.createElement("div");
    row.textContent = `${k}: ${Number(v).toFixed(4)}`;
    metricsEl.appendChild(row);
  });

  (schema.top_features || []).slice(0, 8).forEach((item) => {
    const tag = document.createElement("span");
    tag.className = "px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 text-xs";
    tag.textContent = `${item.feature} (${Number(item.importance).toFixed(1)})`;
    featuresEl.appendChild(tag);
  });

  if (Object.keys(metrics).length > 0 || (schema.top_features || []).length > 0) {
    card.classList.remove("hidden");
  }
}

async function initApp() {
  // Populate safe fallback options immediately so form is usable
  populateSelect("Occupation", FALLBACK_OPTIONS.Occupation, "Engineer");
  populateSelect("Month", FALLBACK_OPTIONS.Month, "January");
  populateSelect("Credit_Mix", FALLBACK_OPTIONS.Credit_Mix, "Good");
  populateSelect("Payment_of_Min_Amount", FALLBACK_OPTIONS.Payment_of_Min_Amount, "No");
  populateSelect("Spent", FALLBACK_OPTIONS.Spent, "High");
  populateSelect("Value_Payments", FALLBACK_OPTIONS.Value_Payments, "Small");
  renderLoanCheckboxes(FALLBACK_OPTIONS.loan_vocab.filter((x) => x !== "Not Specified"));

  try {
    const readyRes = await fetch("/ready");
    if (!readyRes.ok) {
      updateStatusBadge(false, "Chờ nạp model artifacts (503)");
      return;
    }
    const readyData = await readyRes.json();
    updateStatusBadge(true, `Model Ready (v${readyData.model_version || "1.0.0"})`);

    const [schemaRes, samplesRes] = await Promise.all([
      fetch("/api/v1/schema"),
      fetch("/api/v1/samples")
    ]);

    if (schemaRes.ok) {
      const schema = await schemaRes.json();
      const cat = schema.categorical_options || {};
      if (cat.Occupation?.length) populateSelect("Occupation", cat.Occupation);
      if (cat.Month?.length) populateSelect("Month", cat.Month);
      if (cat.Credit_Mix?.length) populateSelect("Credit_Mix", cat.Credit_Mix);
      if (cat.Payment_of_Min_Amount?.length) populateSelect("Payment_of_Min_Amount", cat.Payment_of_Min_Amount);
      if (cat.Spent?.length) populateSelect("Spent", cat.Spent);
      if (cat.Value_Payments?.length) populateSelect("Value_Payments", cat.Value_Payments);
      if (schema.loan_vocab?.length) renderLoanCheckboxes(schema.loan_vocab);
      renderModelInfo(schema);
    }

    if (samplesRes.ok) {
      serverSamples = await samplesRes.json();
    }
  } catch (_err) {
    updateStatusBadge(false, "Không kết nối được tới API");
  }
}

function cleanNumForForm(val) {
  if (val === null || val === undefined) return "";
  if (typeof val === "number") return Number.isFinite(val) ? String(val) : "";
  const cleaned = String(val).replace(/[^0-9.\-]/g, "");
  const num = Number(cleaned);
  return cleaned !== "" && Number.isFinite(num) ? String(num) : "";
}

function applySampleToForm(raw) {
  const numericFields = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary",
    "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate", "Num_of_Loan",
    "Delay_from_due_date", "Num_of_Delayed_Payment", "Changed_Credit_Limit",
    "Num_Credit_Inquiries", "Outstanding_Debt", "Credit_Utilization_Ratio",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"
  ];
  numericFields.forEach((field) => {
    const el = document.getElementById(field);
    if (el && raw[field] !== undefined) {
      el.value = cleanNumForForm(raw[field]);
    }
  });

  ["Occupation", "Month", "Credit_Mix", "Payment_of_Min_Amount"].forEach((field) => {
    const el = document.getElementById(field);
    if (el && raw[field]) {
      const exists = Array.from(el.options).some((o) => o.value === raw[field]);
      if (exists) el.value = raw[field];
    }
  });

  // Credit History Age (either friendly fields or raw Kaggle string)
  if (raw.Credit_History_Years !== undefined) {
    document.getElementById("Credit_History_Years").value = raw.Credit_History_Years ?? 0;
    document.getElementById("Credit_History_Months_Part").value = raw.Credit_History_Months_Part ?? 0;
  } else if (raw.Credit_History_Age) {
    const yMatch = String(raw.Credit_History_Age).match(/(\d+)\s*Years?/);
    const mMatch = String(raw.Credit_History_Age).match(/(\d+)\s*Months?/);
    document.getElementById("Credit_History_Years").value = yMatch ? yMatch[1] : 0;
    document.getElementById("Credit_History_Months_Part").value = mMatch ? mMatch[1] : 0;
  }

  // Payment Behaviour
  if (raw.Spent && raw.Value_Payments) {
    document.getElementById("Spent").value = raw.Spent;
    document.getElementById("Value_Payments").value = raw.Value_Payments;
  } else if (raw.Payment_Behaviour && String(raw.Payment_Behaviour).includes("_")) {
    const parts = String(raw.Payment_Behaviour).split("_");
    if (parts[0]) document.getElementById("Spent").value = parts[0];
    if (parts[2]) document.getElementById("Value_Payments").value = parts[2];
  }

  // Loans
  let activeLoans = [];
  if (Array.isArray(raw.Type_of_Loan)) {
    activeLoans = raw.Type_of_Loan;
  } else if (typeof raw.Type_of_Loan === "string") {
    activeLoans = raw.Type_of_Loan
      .replace(/ and /g, ", ")
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s && s !== "Not Specified");
  }
  document.querySelectorAll('input[name="loan_type"]').forEach((cb) => {
    cb.checked = activeLoans.includes(cb.value);
  });
}

function collectFormData() {
  const numVal = (id) => {
    const raw = document.getElementById(id)?.value;
    if (raw === "" || raw === undefined || raw === null) return null;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? parsed : null;
  };
  const intVal = (id) => {
    const v = numVal(id);
    return v === null ? null : Math.trunc(v);
  };
  const strVal = (id) => document.getElementById(id)?.value || null;

  const loans = Array.from(document.querySelectorAll('input[name="loan_type"]:checked'))
    .map((cb) => cb.value);

  return {
    Month: strVal("Month"),
    Age: numVal("Age"),
    Occupation: strVal("Occupation"),
    Annual_Income: numVal("Annual_Income"),
    Monthly_Inhand_Salary: numVal("Monthly_Inhand_Salary"),
    Num_Bank_Accounts: numVal("Num_Bank_Accounts"),
    Num_Credit_Card: numVal("Num_Credit_Card"),
    Interest_Rate: numVal("Interest_Rate"),
    Num_of_Loan: numVal("Num_of_Loan"),
    Type_of_Loan: loans,
    Delay_from_due_date: numVal("Delay_from_due_date"),
    Num_of_Delayed_Payment: numVal("Num_of_Delayed_Payment"),
    Changed_Credit_Limit: numVal("Changed_Credit_Limit"),
    Num_Credit_Inquiries: numVal("Num_Credit_Inquiries"),
    Credit_Mix: strVal("Credit_Mix"),
    Outstanding_Debt: numVal("Outstanding_Debt"),
    Credit_Utilization_Ratio: numVal("Credit_Utilization_Ratio"),
    Credit_History_Years: intVal("Credit_History_Years"),
    Credit_History_Months_Part: intVal("Credit_History_Months_Part"),
    Payment_of_Min_Amount: strVal("Payment_of_Min_Amount"),
    Total_EMI_per_month: numVal("Total_EMI_per_month"),
    Amount_invested_monthly: numVal("Amount_invested_monthly"),
    Spent: strVal("Spent"),
    Value_Payments: strVal("Value_Payments"),
    Monthly_Balance: numVal("Monthly_Balance")
  };
}

function showError(message) {
  const errBox = document.getElementById("error-box");
  errBox.textContent = message;
  errBox.classList.remove("hidden");
}

function clearError() {
  const errBox = document.getElementById("error-box");
  errBox.textContent = "";
  errBox.classList.add("hidden");
}

function renderResult(data) {
  document.getElementById("empty-state").classList.add("hidden");
  document.getElementById("result-card").classList.remove("hidden");

  const badge = document.getElementById("score-badge");
  const styles = {
    Good: "px-4 py-1.5 rounded-full text-lg font-bold bg-emerald-100 text-emerald-800 border border-emerald-200",
    Standard: "px-4 py-1.5 rounded-full text-lg font-bold bg-amber-100 text-amber-800 border border-amber-200",
    Poor: "px-4 py-1.5 rounded-full text-lg font-bold bg-rose-100 text-rose-800 border border-rose-200"
  };
  badge.className = styles[data.credit_score] || "px-4 py-1.5 rounded-full text-lg font-bold bg-slate-100 text-slate-800";
  badge.textContent = data.credit_score;

  document.getElementById("confidence-text").textContent =
    `Độ tin cậy: ${(data.confidence * 100).toFixed(1)}%`;
  document.getElementById("meta-version").textContent = `Model v${data.model_version}`;
  document.getElementById("meta-latency").textContent = `${data.latency_ms} ms • ID: ${data.request_id}`;

  // Probability bars
  const probaEl = document.getElementById("proba-bars");
  probaEl.replaceChildren();
  const barColors = {
    Good: "bg-emerald-500",
    Standard: "bg-amber-500",
    Poor: "bg-rose-500"
  };
  const order = ["Good", "Standard", "Poor"];
  const entries = Object.entries(data.probabilities || {}).sort(
    ([a], [b]) => (order.indexOf(a) === -1 ? 99 : order.indexOf(a)) - (order.indexOf(b) === -1 ? 99 : order.indexOf(b))
  );

  entries.forEach(([cls, prob]) => {
    const pct = (prob * 100).toFixed(1);
    const wrapper = document.createElement("div");

    const topRow = document.createElement("div");
    topRow.className = "flex justify-between text-xs font-medium text-slate-700 mb-1";
    const nameSpan = document.createElement("span");
    nameSpan.textContent = cls;
    const pctSpan = document.createElement("span");
    pctSpan.textContent = `${pct}%`;
    topRow.appendChild(nameSpan);
    topRow.appendChild(pctSpan);

    const track = document.createElement("div");
    track.className = "w-full h-2.5 bg-slate-100 rounded-full overflow-hidden";
    const fill = document.createElement("div");
    fill.className = `h-full rounded-full transition-all duration-300 ${barColors[cls] || "bg-indigo-500"}`;
    fill.style.width = `${Math.min(100, Math.max(0, prob * 100))}%`;
    track.appendChild(fill);

    wrapper.appendChild(topRow);
    wrapper.appendChild(track);
    probaEl.appendChild(wrapper);
  });

  // Financial summary
  const grid = document.getElementById("financial-grid");
  grid.replaceChildren();
  const fs = data.financial_summary || {};
  const metricCards = [
    ["Nợ / Thu nhập năm", fs.debt_to_income != null ? `${(fs.debt_to_income * 100).toFixed(1)}%` : "N/A"],
    ["EMI / Lương tháng", fs.emi_to_salary != null ? `${(fs.emi_to_salary * 100).toFixed(1)}%` : "N/A"],
    ["Đầu tư / Lương tháng", fs.investment_to_salary != null ? `${(fs.investment_to_salary * 100).toFixed(1)}%` : "N/A"],
    ["Số dư / Lương tháng", fs.balance_to_salary != null ? `${(fs.balance_to_salary * 100).toFixed(1)}%` : "N/A"],
    ["Số loại khoản vay", fs.loan_type_count != null ? String(fs.loan_type_count) : "0"],
    ["Tuổi lịch sử tín dụng", fs.credit_history_months != null ? `${fs.credit_history_months} tháng` : "N/A"]
  ];

  metricCards.forEach(([label, val]) => {
    const box = document.createElement("div");
    box.className = "rounded-lg bg-slate-50 border border-slate-100 p-3";
    const lblEl = document.createElement("div");
    lblEl.className = "text-xs text-slate-500";
    lblEl.textContent = label;
    const valEl = document.createElement("div");
    valEl.className = "text-sm font-semibold text-slate-900 mt-0.5";
    valEl.textContent = val;
    box.appendChild(lblEl);
    box.appendChild(valEl);
    grid.appendChild(box);
  });
}

document.getElementById("fill-sample-btn").addEventListener("click", () => {
  clearError();
  if (serverSamples.length > 0) {
    const item = serverSamples[sampleCursor % serverSamples.length];
    sampleCursor += 1;
    applySampleToForm(item.raw_input || BUILTIN_SAMPLE);
  } else {
    applySampleToForm(BUILTIN_SAMPLE);
  }
});

document.getElementById("reset-form-btn").addEventListener("click", () => {
  clearError();
  document.getElementById("predict-form").reset();
  document.getElementById("result-card").classList.add("hidden");
  document.getElementById("empty-state").classList.remove("hidden");
});

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();

  const btn = document.getElementById("submit-btn");
  btn.disabled = true;
  btn.textContent = "Đang phân tích...";

  try {
    const res = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectFormData())
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(body.detail || `Lỗi HTTP ${res.status}`);
    }
    renderResult(body);
  } catch (err) {
    showError(err.message || "Không thể dự đoán, vui lòng thử lại.");
  } finally {
    btn.disabled = false;
    btn.textContent = "Dự đoán Điểm Tín Dụng";
  }
});

initApp();
