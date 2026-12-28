/**
 * Two ready-to-send sample prompts (no placeholders). User can read them in the sidebar and click Use.
 */
export const SUPPORT_PROMPT_TEMPLATES = [
    {
        id: 'helpdesk_upload_v1',
        title: 'IT helpdesk (upload file)',
        subtitle: 'Attach tickets.xlsx or CSV — Dashboard, Data, Analytics trends, Predict',
        prompt: `Build an IT service desk app from the uploaded file.
Use only uploaded rows for every table, KPI, and chart (no synthetic or SAP demo data).
Pages: Dashboard (open/closed/critical KPIs, status and priority charts), Data (full ticket table), Analytics (ticket volume trend by week from created_at, category and agent breakdowns), and Predict.
No SAP similarity or community RAG.`,
    },
];

export const OTHERS_PROMPT_TEMPLATES = [
    {
        id: 'timesheet_v1',
        title: 'Timesheet',
        subtitle: 'Hours, projects, approvals, and reports',
        prompt: `Build a timesheet application with login and registration.
Employee and admin levels: employees submit their own hours; admins approve or reject them and see all reports.
Create synthetic users if needed (admin/admin123, asha/asha123).
Pages: Dashboard, Timesheets, Approvals, Reports.
Show total hours, billable hours, pending approvals, and rejected entries.`,
    },
    {
        id: 'expense_v1',
        title: 'Expenses',
        subtitle: 'Claims, approvals, and spend reports',
        prompt: `Build an expense application with login.
Employee and admin levels: employees submit their own claims; admins approve or reject them and see all spend.
Pages: Dashboard, Expenses, Approvals, Reports.
Show total expenses, pending amount, approved amount, and rejected claims.`,
    },
    {
        id: 'travel_v1',
        title: 'Travel management',
        subtitle: 'Trip requests, approvals, and travel cost',
        prompt: `Build a travel management application with login.
Employee and admin levels: employees request their own trips; admins approve or reject them and see travel cost reports.
Pages: Dashboard, Trips, Approvals, Reports.
Show open trips, pending approvals, estimated travel cost, and approved trips.`,
    },
    {
        id: 'resume_review_v1',
        title: 'Resume reviewer',
        subtitle: 'Career coaching from the resume only',
        prompt: `You are an expert resume reviewer and career coach.
Analyze the resume and provide practical, honest, and helpful feedback.
Do not invent experience, skills, companies, degrees, or achievements.
Only use information present in the resume.
If something is missing, say it is missing.
Keep the feedback professional and constructive.
Focus on improving the resume, not judging the person.
This is career coaching feedback, not a hiring decision.
Pages: Review, Review rules.`,
    },
];

export const GENERAL_UPLOAD_PROMPT = {
    id: 'general_upload_v1',
    title: 'Any business data (upload)',
    subtitle: 'CSV/Excel with header row — auto KPIs and charts',
    prompt: `Build a dashboard app from the uploaded spreadsheet.
Use only this data for all tables, KPIs, charts, and downloads.
Include Dashboard, Data, and Analytics pages. Add Predict if the file has numeric columns.`,
};

export const SAMPLE_PROMPT_TEMPLATES = [
    {
        id: 'vendor_upload_v1',
        title: 'Vendor scorecard (upload)',
        subtitle: 'Manufacturing vendor CSV — spend, delivery, risk',
        prompt: `Build a manufacturing vendor management dashboard from the uploaded file.
Use only uploaded rows. KPIs, charts, full vendor table, Analytics, and Predict.`,
    },
    {
        id: 'operations_records_v1',
        title: 'Operations & records',
        subtitle: 'Inventory / supply chain style operations app',
        prompt: `Build a supply chain inventory management app for a manufacturing company.

Core entities with list and detail pages:
- Materials / SKUs with on-hand quantity, reorder point, and safety stock
- Suppliers with lead time and on-time delivery score
- Purchase orders with status (Draft, In Transit, Received)

Dashboard KPIs with realistic non-zero demo data:
- Total SKUs and total inventory value
- Low-stock and excess-stock alert counts
- Inventory turnover and supplier on-time percentage

Pages:
- Dashboard with KPI cards and a consumption or stock trend chart
- Materials table with search, filters, and row status (OK, Low, Critical)
- Purchase orders and suppliers views
- Alerts for low stock, delayed POs, and abnormal consumption
- Reports page with summary report (KPIs + breakdown table) and detail table (one row per material)

Workflows: material receipt, reorder suggestion, and PO approval (simple statuses).

Use realistic synthetic demo data on every screen by default. No login required.`,
    },
    {
        id: 'procurement_v1',
        title: 'Procurement & spend',
        subtitle: 'Manufacturing procurement (3 pages + RAG, Predict, Observability)',
        prompt: `Build a manufacturing procurement dashboard (Dashboard, Analytics, Reports)
with RAG chat, Predict, and LLM observability to track prompts, outputs, tokens, and model cost.

Use realistic synthetic demo data: purchase orders, vendors, spend, and cycle-time KPIs.
App domain: Manufacturing. No login required.`,
    },
    {
        id: 'monitoring_insights_v1',
        title: 'Monitoring & insights',
        subtitle: 'Equipment / anomaly monitoring style app',
        prompt: `Build an equipment monitoring and anomaly detection app for a CNC production line.

Metrics to track with thresholds:
- Spindle speed (RPM), feed rate (mm/min), tool wear index (%)
- Vibration (mm/s) and coolant temperature (°C)

Dashboard with non-zero demo values:
- Anomalies detected today and active alerts
- Metrics monitored and average anomaly score
- Live trend charts per metric with anomaly markers

Pages:
- Main operations dashboard
- Anomaly feed with timestamp, metric, severity, and status (Open, Acknowledged, Resolved)
- Threshold configuration per metric (min, max, z-score)
- Reports page with summary report (KPIs + severity breakdown) and detail table (one row per anomaly event)

Use realistic synthetic time-series and alert data everywhere. No login required.`,
    },
];
