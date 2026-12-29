import { useEffect, useMemo, useState } from "react";
import {
  LayoutDashboard,
  Boxes,
  TrendingUp,
  ChartNoAxesCombined,
  AlertTriangle,
  ClipboardList,
  Settings,
  Search,
  Bell,
  ArrowUpRight,
  Package,
  Activity,
  CalendarDays,
  ChevronDown,
  Download,
  Clock,
  RefreshCw,
  CircleCheck,
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
} from "recharts";
import {
  getDashboard,
  getForecast,
  getInventory,
  getDemandSummary,
} from "./services/api";
import "./App.css";
import Inventory from "./components/Inventory";
const number = (value) =>
  Number(value || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 });

const dateLabel = (value) => {
  if (!value) return "";
  return new Date(`${value}T00:00:00`).toLocaleDateString("en-IN", {
    day: "2-digit",
    month: "short",
  });
};

function Brand() {
  return (
    <div className="brand">
      <div>
        <div className="brand-name">INVENTRA</div>
        <div className="brand-caption">INVENTORY INTELLIGENCE</div>
      </div>
    </div>
  );
}
// =========================================
// FLOATING CASH BACKGROUND
// =========================================

function CashBackground() {
  const bills = [
    { label: "₹500", serial: "IN-08421", x: "4%", y: "15%", delay: "-3s", duration: "26s", rotation: "-14deg", scale: "1", blur: "1.1px", opacity: ".25" },
    { label: "₹200", serial: "IN-19283", x: "22%", y: "43%", delay: "-12s", duration: "31s", rotation: "12deg", scale: ".85", blur: "1.6px", opacity: ".20" },
    { label: "₹500", serial: "IN-38472", x: "43%", y: "12%", delay: "-7s", duration: "28s", rotation: "8deg", scale: "1.1", blur: "1.3px", opacity: ".24" },
    { label: "₹100", serial: "IN-52831", x: "67%", y: "30%", delay: "-18s", duration: "34s", rotation: "-9deg", scale: ".9", blur: "1.8px", opacity: ".19" },
    { label: "₹500", serial: "IN-72910", x: "83%", y: "55%", delay: "-5s", duration: "29s", rotation: "16deg", scale: "1.05", blur: "1.2px", opacity: ".26" },
    { label: "₹200", serial: "IN-61382", x: "12%", y: "76%", delay: "-15s", duration: "32s", rotation: "9deg", scale: ".95", blur: "1.5px", opacity: ".21" },
    { label: "₹500", serial: "IN-92831", x: "35%", y: "82%", delay: "-9s", duration: "27s", rotation: "-12deg", scale: ".8", blur: "1.9px", opacity: ".18" },
    { label: "₹100", serial: "IN-24619", x: "57%", y: "68%", delay: "-21s", duration: "35s", rotation: "13deg", scale: "1", blur: "1.3px", opacity: ".23" },
    { label: "₹500", serial: "IN-57103", x: "77%", y: "10%", delay: "-11s", duration: "30s", rotation: "-7deg", scale: ".9", blur: "1.7px", opacity: ".20" },
    { label: "₹200", serial: "IN-83925", x: "91%", y: "83%", delay: "-2s", duration: "33s", rotation: "15deg", scale: ".85", blur: "1.4px", opacity: ".22" },
  ];

  return (
    <div className="cash-background" aria-hidden="true">
      {bills.map((bill, index) => (
        <div
          key={index}
          className="cash-bill"
          style={{
            "--bill-x": bill.x,
            "--bill-y": bill.y,
            "--bill-delay": bill.delay,
            "--bill-duration": bill.duration,
            "--bill-rotation": bill.rotation,
            "--bill-scale": bill.scale,
            "--bill-blur": bill.blur,
            "--bill-opacity": bill.opacity,
          }}
        >
          <div className="cash-bill-inner">
            <span className="cash-label">RESERVE NOTE</span>

            <span className="cash-denomination cash-left">
              {bill.label}
            </span>

            <div className="cash-seal">
              ₹
            </div>

            <span className="cash-denomination cash-right">
              {bill.label}
            </span>

            <span className="cash-serial">
              {bill.serial}
            </span>

            <span className="cash-footer">
              INVENTRA · SECURE VALUE
            </span>
          </div>
        </div>
      ))}
    </div>
  );
}
function Sidebar({ highRiskCount, activePage, onNavigate }) {
 const links = [
  { label: "Dashboard", icon: LayoutDashboard, href: "#dashboard", page: "dashboard" },
  { label: "Inventory", icon: Boxes, href: "#inventory", page: "inventory" },
  { label: "Demand Forecast", icon: TrendingUp, href: "#forecast", page: "forecast" },
  { label: "Analytics", icon: ChartNoAxesCombined, href: "#analytics", page: "analytics" },
  { label: "Stock Alerts", icon: AlertTriangle, href: "#alerts", page: "alerts", count: highRiskCount },
  { label: "Replenishment", icon: ClipboardList, href: "#replenishment", page: "replenishment" },
];

  return (
    <aside className="sidebar">
      <Brand />
      <div className="sidebar-section-label">WORKSPACE</div>

      <nav className="sidebar-nav" aria-label="Main navigation">
       {links.map(({ label, icon: Icon, href, page, count }) => (
  <a
    key={label}
    className={`nav-item ${page && activePage === page ? "active" : ""}`}
    href={href}
    onClick={(event) => {
  event.preventDefault();
  onNavigate(page);
}}
  >
            <Icon size={18} strokeWidth={1.8} />
            <span>{label}</span>
            {count > 0 && <span className="nav-count">{number(count)}</span>}
          </a>
        ))}
      </nav>

      <div className="sidebar-bottom">
        <div className="sidebar-section-label">PREFERENCES</div>
        <a
  className={`nav-item ${activePage === "settings" ? "active" : ""}`}
  href="#settings"
  onClick={(event) => {
    event.preventDefault();
    onNavigate("settings");
  }}
>
          <Settings size={18} strokeWidth={1.8} />
          <span>Settings</span>
        </a>

        <div className="profile-card">
          <div className="profile-avatar">EB</div>
          <div className="profile-copy">
            <strong>Administrator</strong>
            <span>Workspace owner</span>
          </div>
          <ChevronDown size={15} />
        </div>
      </div>
    </aside>
  );
}

function MetricCard({ title, value, note, icon: Icon, tone }) {
  return (
    <article className="metric-card glass-card">
      <div className="metric-heading">
        <span>{title}</span>
        <span className={`metric-icon ${tone}`}>
          <Icon size={19} strokeWidth={1.8} />
        </span>
      </div>

      <div className="metric-value">{value}</div>

      <div className="metric-foot">
        <span className="metric-indicator">
          <ArrowUpRight size={14} /> Live metric
        </span>
        <span>{note}</span>
      </div>
    </article>
  );
}

function SectionTitle({ title, subtitle, action }) {
  return (
    <div className="panel-heading">
      <div>
        <h2>{title}</h2>
        <p>{subtitle}</p>
      </div>
      {action}
    </div>
  );
}

function Dashboard() {
  const [dashboardData, setDashboardData] = useState(null);
  const [forecastData, setForecastData] = useState([]);
  const [inventoryData, setInventoryData] = useState([]);
  const [demandData, setDemandData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [searchTerm, setSearchTerm] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);

  async function loadDashboard() {
    try {
      setLoading(true);
      setError("");

      const [dashboard, forecast, inventory, demand] = await Promise.all([
        getDashboard(),
        getForecast(),
        getInventory(),
        getDemandSummary(),
      ]);

      setDashboardData(dashboard || {});
      setForecastData(Array.isArray(forecast?.data) ? forecast.data : []);
      setInventoryData(Array.isArray(inventory?.data) ? inventory.data : []);
      setDemandData(Array.isArray(demand?.data) ? demand.data : []);
      setLastUpdated(new Date());
    } catch (err) {
      console.error("INVENTRA dashboard loading error:", err);
      setError(
        "The dashboard could not connect to the INVENTRA API. Check that the FastAPI server is running, then try again."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  const highRiskCount = Number(dashboardData?.high_stockout_risk || 0);

  const filteredInventory = useMemo(() => {
    const term = searchTerm.trim().toLowerCase();

    if (!term) return inventoryData;

    return inventoryData.filter((item) =>
      String(item.StockCode ?? "").toLowerCase().includes(term)
    );
  }, [inventoryData, searchTerm]);

  const productData = useMemo(() => {
    const totals = {};

    forecastData.forEach((item) => {
      const code = String(item.StockCode ?? "Unknown");
      totals[code] =
        (totals[code] || 0) + Number(item.Predicted_Demand || 0);
    });

    return Object.entries(totals)
      .map(([code, demand]) => ({
        name: code,
        demand: Number(demand.toFixed(2)),
      }))
      .sort((a, b) => b.demand - a.demand)
      .slice(0, 6);
  }, [forecastData]);

  const chartData = useMemo(() => {
    const historicalByDate = {};

    demandData.forEach((item) => {
      const date = String(item.Date || "").slice(0, 10);
      if (!date) return;

      historicalByDate[date] =
        (historicalByDate[date] || 0) + Number(item.Daily_Demand || 0);
    });

    const forecastByDate = {};

    forecastData.forEach((item) => {
      const date = String(item.Date || "").slice(0, 10);
      if (!date) return;

      forecastByDate[date] =
        (forecastByDate[date] || 0) + Number(item.Predicted_Demand || 0);
    });

    const historicalDates = Object.keys(historicalByDate).sort();
    const recentHistorical = historicalDates.slice(-45);
    const futureDates = Object.keys(forecastByDate).sort();

    return [
      ...recentHistorical.map((date) => ({
        date,
        actual: Number(historicalByDate[date].toFixed(2)),
        forecast: null,
      })),
      ...futureDates.map((date) => ({
        date,
        actual: null,
        forecast: Number(forecastByDate[date].toFixed(2)),
      })),
    ];
  }, [demandData, forecastData]);

  const exportInventory = () => {
    if (!inventoryData.length) return;

    const headers = Object.keys(inventoryData[0]);

    const escapeCsv = (value) =>
      `"${String(value ?? "").replaceAll('"', '""')}"`;

    const rows = inventoryData.map((item) =>
      headers.map((header) => escapeCsv(item[header])).join(",")
    );

    const csv = [
      headers.map(escapeCsv).join(","),
      ...rows,
    ].join("\r\n");

    const blob = new Blob([csv], {
      type: "text/csv;charset=utf-8;",
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "inventra_inventory_report.csv";

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <main className="main-content">
        <div className="state-card glass-card">
          <div className="loading-mark">
            <RefreshCw size={22} />
          </div>
          <h2>Preparing your workspace</h2>
          <p>
            Connecting to the INVENTRA inventory intelligence engine...
          </p>
        </div>
      </main>
    );
  }

  if (error) {
    return (
      <main className="main-content">
        <div className="state-card glass-card error-state">
          <div className="loading-mark">
            <AlertTriangle size={22} />
          </div>
          <h2>Dashboard temporarily unavailable</h2>
          <p>{error}</p>

          <button className="primary-button" onClick={loadDashboard}>
            <RefreshCw size={16} /> Retry connection
          </button>
        </div>
      </main>
    );
  }

  const metrics = dashboardData || {};

  return (
    <main className="main-content">
      <header className="topbar">
        <div className="breadcrumb">
          Workspace <span>/</span> Overview
        </div>

        <div className="topbar-right">
          <label className="search-box">
            <Search size={17} />
            <input
              aria-label="Search products"
              placeholder="Search product code..."
              value={searchTerm}
              onChange={(event) => setSearchTerm(event.target.value)}
            />
            <kbd>⌘ K</kbd>
          </label>

          <button className="icon-utility" aria-label="Notifications">
            <Bell size={19} />
            {highRiskCount > 0 && (
              <span className="notification-dot" />
            )}
          </button>

          <div className="top-avatar">EB</div>
        </div>
      </header>

      <section className="dashboard" id="dashboard">
        <div className="welcome-row">
          <div>
            <div className="eyebrow">INVENTORY OVERVIEW</div>
            <h1>Good evening, Administrator</h1>
            <p className="welcome-subtitle">
              A clear view of demand, stock health and replenishment.
            </p>
          </div>

          <div className="header-actions">
            <div className="date-chip">
              <CalendarDays size={16} />
              Next 30 days
              <ChevronDown size={15} />
            </div>

            <button className="primary-button" onClick={exportInventory}>
              <Download size={16} /> Export report
            </button>
          </div>
        </div>

        <div className="data-notice glass-card">
          <span className="notice-icon">
            <Activity size={16} />
          </span>
          <span>
            Live data connected to the INVENTRA forecasting and inventory engine.
          </span>
          <span className="live-indicator">
            <i /> LIVE
          </span>
        </div>

        <div className="section-intro">
          <div>
            <h2>Business snapshot</h2>
            <p>Key inventory performance indicators</p>
          </div>

          {lastUpdated && (
            <span className="updated-label">
              <CircleCheck size={14} />
              Updated{" "}
              {lastUpdated.toLocaleTimeString("en-IN", {
                hour: "2-digit",
                minute: "2-digit",
              })}
            </span>
          )}
        </div>

        <div className="metrics-grid">
          <MetricCard
            title="Products monitored"
            value={number(metrics.products_monitored)}
            note="Products in forecast cohort"
            icon={Package}
            tone="sage"
          />

          <MetricCard
            title="Forecasted demand"
            value={number(metrics.forecasted_demand)}
            note="Predicted units · 30 days"
            icon={TrendingUp}
            tone="lavender"
          />

          <MetricCard
            title="Stock alerts"
            value={number(highRiskCount)}
            note="Items requiring attention"
            icon={AlertTriangle}
            tone="amber"
          />

          <MetricCard
            title="Replenishment"
            value={number(metrics.total_replenishment)}
            note="Recommended order quantity"
            icon={Boxes}
            tone="mint"
          />
        </div>

        <div className="charts-grid">
          <section className="panel glass-card" id="forecast">
            <SectionTitle
              title="Demand intelligence"
              subtitle="Historical demand and upcoming forecast"
            />

            <div className="chart-legend">
              <span>
                <i className="legend-dot actual" /> Historical demand
              </span>
              <span>
                <i className="legend-dot forecast" /> Forecast demand
              </span>
            </div>

            <div className="chart-container">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={chartData}
                  margin={{ top: 10, right: 12, left: -12, bottom: 0 }}
                >
                  <defs>
                    <linearGradient
                      id="actualFill"
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop
                        offset="0%"
                        stopColor="#6d8f7d"
                        stopOpacity={0.22}
                      />
                      <stop
                        offset="100%"
                        stopColor="#6d8f7d"
                        stopOpacity={0.015}
                      />
                    </linearGradient>

                    <linearGradient
                      id="forecastFill"
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop
                        offset="0%"
                        stopColor="#9b8bc4"
                        stopOpacity={0.18}
                      />
                      <stop
                        offset="100%"
                        stopColor="#9b8bc4"
                        stopOpacity={0.01}
                      />
                    </linearGradient>
                  </defs>

                  <CartesianGrid
                    stroke="#e7e9e3"
                    strokeDasharray="3 5"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="date"
                    tickFormatter={dateLabel}
                    tick={{ fill: "#7d857d", fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                    minTickGap={28}
                  />

                  <YAxis
                    tick={{ fill: "#7d857d", fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                    width={48}
                  />

                  <Tooltip
                    labelFormatter={dateLabel}
                    formatter={(value, name) => [number(value), name]}
                    contentStyle={{
                      background: "rgba(255,255,252,.96)",
                      border: "1px solid #e2e5dc",
                      borderRadius: 12,
                      color: "#303a32",
                      boxShadow: "0 8px 28px rgba(36,48,38,.10)",
                    }}
                  />

                  <Area
                    type="monotone"
                    dataKey="actual"
                    name="Historical demand"
                    stroke="#6d8f7d"
                    strokeWidth={2.4}
                    fill="url(#actualFill)"
                    connectNulls
                  />

                  <Area
                    type="monotone"
                    dataKey="forecast"
                    name="Forecast demand"
                    stroke="#9b8bc4"
                    strokeWidth={2.4}
                    strokeDasharray="6 5"
                    fill="url(#forecastFill)"
                    connectNulls
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="panel glass-card" id="analytics">
            <SectionTitle
              title="Top forecasted products"
              subtitle="Highest predicted demand · next 30 days"
            />

            <div className="bar-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={productData}
                  layout="vertical"
                  margin={{ top: 8, right: 12, left: 8, bottom: 0 }}
                >
                  <CartesianGrid
                    stroke="#e7e9e3"
                    strokeDasharray="3 5"
                    horizontal={false}
                  />

                  <XAxis
                    type="number"
                    tick={{ fill: "#7d857d", fontSize: 10 }}
                    tickLine={false}
                    axisLine={false}
                  />

                  <YAxis
                    dataKey="name"
                    type="category"
                    width={76}
                    tick={{ fill: "#59645b", fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                  />

                  <Tooltip
                    formatter={(value) => [number(value), "Predicted units"]}
                    contentStyle={{
                      background: "rgba(255,255,252,.96)",
                      border: "1px solid #e2e5dc",
                      borderRadius: 12,
                      color: "#303a32",
                    }}
                  />

                  <Bar
                    dataKey="demand"
                    name="Predicted demand"
                    fill="#829b89"
                    radius={[0, 7, 7, 0]}
                    barSize={18}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>

        <section className="panel glass-card inventory-panel" id="inventory">
          <SectionTitle
            title="Inventory risk monitor"
            subtitle="Current stock position and risk classifications"
            action={
              <button className="subtle-button" onClick={exportInventory}>
                <Download size={15} /> Export CSV
              </button>
            }
          />

          <div className="table-toolbar">
            <span>{filteredInventory.length} products shown</span>
            <span className="table-hint">
              Stock coverage is measured in days
            </span>
          </div>

          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>PRODUCT CODE</th>
                  <th>CURRENT STOCK</th>
                  <th>DAILY FORECAST</th>
                  <th>STOCK COVERAGE</th>
                  <th>STATUS</th>
                  <th>ACTION</th>
                </tr>
              </thead>

              <tbody>
                {filteredInventory.map((item) => {
                  const status = String(
                    item.Inventory_Status || "Review required"
                  );

                  const highRisk = status
                    .toUpperCase()
                    .includes("HIGH STOCKOUT RISK");

                  return (
                    <tr key={item.StockCode}>
                      <td>
                        <strong className="product-code">
                          {item.StockCode}
                        </strong>
                      </td>

                      <td>
                        {number(item.Current_Stock)}{" "}
                        <span className="unit-label">units</span>
                      </td>

                      <td>
                        {number(item.Average_Daily_Forecast)}{" "}
                        <span className="unit-label">units/day</span>
                      </td>

                      <td>
                        {number(item.Days_of_Cover)}{" "}
                        <span className="unit-label">days</span>
                      </td>

                      <td>
                        <span
                          className={`status-pill ${
                            highRisk ? "danger" : "warning"
                          }`}
                        >
                          <i />
                          {highRisk ? "High risk" : status}
                        </span>
                      </td>

                      <td>
                        <a className="row-action" href="#replenishment">
                          Review <ArrowUpRight size={14} />
                        </a>
                      </td>
                    </tr>
                  );
                })}

                {filteredInventory.length === 0 && (
                  <tr>
                    <td colSpan="6" className="empty-row">
                      No matching products found.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <footer className="footer">
          <span>INVENTRA © 2026</span>
          <span>Inventory intelligence platform</span>
          <span>
            <Clock size={13} /> Forecast workspace
          </span>
        </footer>
      </section>
    </main>
  );
}
function WorkspacePage({ page }) {
  const [forecast, setForecast] = useState([]);
  const [inventory, setInventory] = useState([]);
  const [demand, setDemand] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedProduct, setSelectedProduct] = useState("all");
  const [alertFilter, setAlertFilter] = useState("all");

  async function loadData() {
    try {
      setLoading(true);
      setError("");

      const [forecastResult, inventoryResult, demandResult] =
        await Promise.all([
          getForecast(),
          getInventory(),
          getDemandSummary(),
        ]);

      setForecast(Array.isArray(forecastResult?.data) ? forecastResult.data : []);
      setInventory(Array.isArray(inventoryResult?.data) ? inventoryResult.data : []);
      setDemand(Array.isArray(demandResult?.data) ? demandResult.data : []);
    } catch (err) {
      console.error("Workspace loading error:", err);
      setError("Unable to load workspace data. Check that the backend is running.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadData();
  }, [page]);

  const products = [...new Set(forecast.map((item) => String(item.StockCode)))];

  const filteredForecast =
    selectedProduct === "all"
      ? forecast
      : forecast.filter((item) => String(item.StockCode) === selectedProduct);

  const forecastChart = filteredForecast.reduce((result, item) => {
    const date = item.Date;
    const existing = result.find((row) => row.Date === date);

    if (existing) {
      existing.Predicted_Demand += Number(item.Predicted_Demand || 0);
    } else {
      result.push({
        Date: date,
        Predicted_Demand: Number(item.Predicted_Demand || 0),
      });
    }

    return result;
  }, []);

  const totalForecast = filteredForecast.reduce(
    (sum, item) => sum + Number(item.Predicted_Demand || 0),
    0
  );

  const alerts = inventory.filter((item) =>
    ["HIGH STOCKOUT RISK", "REORDER REQUIRED", "STOCK BELOW TARGET"].includes(
      String(item.Inventory_Status || "").toUpperCase()
    )
  );

  const filteredAlerts =
    alertFilter === "all"
      ? alerts
      : alerts.filter(
          (item) =>
            String(item.Inventory_Status || "").toUpperCase() === alertFilter
        );

  const replenishment = inventory
    .filter((item) => Number(item.Recommended_Order_Quantity || 0) > 0)
    .sort(
      (a, b) =>
        Number(b.Recommended_Order_Quantity || 0) -
        Number(a.Recommended_Order_Quantity || 0)
    );

  const totalReplenishment = replenishment.reduce(
    (sum, item) => sum + Number(item.Recommended_Order_Quantity || 0),
    0
  );

  const analyticsProducts = Object.values(
    forecast.reduce((result, item) => {
      const code = String(item.StockCode);

      if (!result[code]) {
        result[code] = { StockCode: code, Demand: 0 };
      }

      result[code].Demand += Number(item.Predicted_Demand || 0);
      return result;
    }, {})
  )
    .sort((a, b) => b.Demand - a.Demand)
    .slice(0, 10);

  const historicalTotal = demand.reduce(
    (sum, item) => sum + Number(item.Daily_Demand || 0),
    0
  );

  const pageInfo = {
    forecast: {
      title: "Demand Forecast",
      subtitle: "Explore predicted product demand over the next 30 days.",
    },
    analytics: {
      title: "Analytics",
      subtitle: "Understand demand patterns and inventory performance.",
    },
    alerts: {
      title: "Stock Alerts",
      subtitle: "Identify products that need inventory attention.",
    },
    replenishment: {
      title: "Replenishment",
      subtitle: "Review recommended stock replenishment quantities.",
    },
  };

  const info = pageInfo[page] || {
  title: "INVENTRA Workspace",
  subtitle: "Your inventory intelligence workspace.",
};

  if (loading) {
    return (
      <main className="main-content workspace-page">
        <div className="workspace-message">Loading INVENTRA workspace...</div>
      </main>
    );
  }

  if (error) {
    return (
      <main className="main-content workspace-page">
        <div className="workspace-message">
          <p>{error}</p>
          <button className="workspace-button" onClick={loadData}>
            <RefreshCw size={15} /> Retry
          </button>
        </div>
      </main>
    );
  }

  return (
    <main className="main-content workspace-page">
      <section className="welcome-row">
        <div>
          <p className="eyebrow">INVENTRA WORKSPACE</p>
          <h1>{info.title}</h1>
          <p className="welcome-subtitle">{info.subtitle}</p>
        </div>

        <button className="workspace-button" onClick={loadData}>
          <RefreshCw size={15} /> Refresh data
        </button>
      </section>

      {page === "forecast" && (
        <>
          <div className="workspace-metrics">
            <article className="workspace-metric">
              <span>Products forecasted</span>
              <strong>{products.length}</strong>
            </article>
            <article className="workspace-metric">
              <span>Total predicted demand</span>
              <strong>{number(totalForecast)}</strong>
            </article>
            <article className="workspace-metric">
              <span>Forecast records</span>
              <strong>{number(filteredForecast.length)}</strong>
            </article>
          </div>

          <section className="workspace-panel">
            <div className="workspace-heading">
              <div>
                <h2>Product demand forecast</h2>
                <p>Daily predicted demand across the forecast period.</p>
              </div>

              <select
                value={selectedProduct}
                onChange={(event) => setSelectedProduct(event.target.value)}
              >
                <option value="all">All products</option>
                {products.map((code) => (
                  <option key={code} value={code}>
                    Product {code}
                  </option>
                ))}
              </select>
            </div>

            <div className="workspace-chart">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={forecastChart}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="Date" tickFormatter={dateLabel} />
                  <YAxis />
                  <Tooltip />
                  <Area
                    type="monotone"
                    dataKey="Predicted_Demand"
                    name="Predicted demand"
                    stroke="#718c79"
                    fill="#a8c2a9"
                    fillOpacity={0.35}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}

      {page === "analytics" && (
        <>
          <div className="workspace-metrics">
            <article className="workspace-metric">
              <span>Products monitored</span>
              <strong>{products.length}</strong>
            </article>
            <article className="workspace-metric">
              <span>Predicted demand</span>
              <strong>{number(totalForecast)}</strong>
            </article>
            <article className="workspace-metric">
              <span>Historical demand records total</span>
              <strong>{number(historicalTotal)}</strong>
            </article>
          </div>

          <section className="workspace-panel">
            <div className="workspace-heading">
              <div>
                <h2>Top 10 products by predicted demand</h2>
                <p>Products ranked by their total forecasted demand.</p>
              </div>
            </div>

            <div className="workspace-chart">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analyticsProducts} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" />
                  <YAxis dataKey="StockCode" type="category" width={85} />
                  <Tooltip />
                  <Bar
                    dataKey="Demand"
                    name="Predicted demand"
                    fill="#718c79"
                    radius={[0, 5, 5, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}

      {page === "alerts" && (
        <section className="workspace-panel">
          <div className="workspace-heading">
            <div>
              <h2>Inventory attention required</h2>
              <p>{alerts.length} products currently require attention.</p>
            </div>

            <select
              value={alertFilter}
              onChange={(event) => setAlertFilter(event.target.value)}
            >
              <option value="all">All alerts</option>
              <option value="HIGH STOCKOUT RISK">High stockout risk</option>
              <option value="REORDER REQUIRED">Reorder required</option>
              <option value="STOCK BELOW TARGET">Stock below target</option>
            </select>
          </div>

          <div className="workspace-table-wrap">
            <table className="workspace-table">
              <thead>
                <tr>
                  <th>Product</th>
                  <th>Current stock</th>
                  <th>Days of cover</th>
                  <th>Reorder point</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {filteredAlerts.map((item) => (
                  <tr key={item.StockCode}>
                    <td>{item.StockCode}</td>
                    <td>{number(item.Current_Stock)}</td>
                    <td>{number(item.Days_of_Cover)}</td>
                    <td>{number(item.Reorder_Point)}</td>
                    <td>
                      <span className="workspace-status">
                        {item.Inventory_Status}
                      </span>
                    </td>
                  </tr>
                ))}
                {filteredAlerts.length === 0 && (
                  <tr>
                    <td colSpan="5">No matching alerts found.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {page === "replenishment" && (
        <>
          <div className="workspace-metrics">
            <article className="workspace-metric">
              <span>Products to replenish</span>
              <strong>{replenishment.length}</strong>
            </article>
            <article className="workspace-metric">
              <span>Total recommended units</span>
              <strong>{number(totalReplenishment)}</strong>
            </article>
          </div>

          <section className="workspace-panel">
            <div className="workspace-heading">
              <div>
                <h2>Recommended replenishment</h2>
                <p>Products sorted by recommended order quantity.</p>
              </div>

              <button
                className="workspace-button"
                onClick={() => {
                  const rows = [
                    ["StockCode", "Current Stock", "Order Quantity", "Lead Time"],
                    ...replenishment.map((item) => [
                      item.StockCode,
                      item.Current_Stock,
                      item.Recommended_Order_Quantity,
                      item.Lead_Time_Days,
                    ]),
                  ];

                  const csv = rows
                    .map((row) => row.map((value) => `"${value ?? ""}"`).join(","))
                    .join("\n");

                  const blob = new Blob([csv], { type: "text/csv" });
                  const url = URL.createObjectURL(blob);
                  const link = document.createElement("a");
                  link.href = url;
                  link.download = "inventra_replenishment.csv";
                  link.click();
                  URL.revokeObjectURL(url);
                }}
              >
                <Download size={15} /> Export CSV
              </button>
            </div>

            <div className="workspace-table-wrap">
              <table className="workspace-table">
                <thead>
                  <tr>
                    <th>Product</th>
                    <th>Current stock</th>
                    <th>Lead time</th>
                    <th>Reorder point</th>
                    <th>Recommended order</th>
                  </tr>
                </thead>
                <tbody>
                  {replenishment.map((item) => (
                    <tr key={item.StockCode}>
                      <td>{item.StockCode}</td>
                      <td>{number(item.Current_Stock)}</td>
                      <td>{number(item.Lead_Time_Days)} days</td>
                      <td>{number(item.Reorder_Point)}</td>
                      <td>
                        <strong>
                          {number(item.Recommended_Order_Quantity)}
                        </strong>
                      </td>
                    </tr>
                  ))}
                  {replenishment.length === 0 && (
                    <tr>
                      <td colSpan="5">No replenishment recommendations available.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      <footer className="footer">
        <span>INVENTRA © 2026</span>
        <span>Inventory intelligence platform</span>
        <span>Workspace · {info.title}</span>
      </footer>
    </main>
  );
}
function SettingsPage() {
  const [settings, setSettings] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("inventra_settings")) || {
        workspaceName: "INVENTRA",
        currency: "INR",
        timezone: "Asia/Kolkata",
        notifications: {
          stockRisk: true,
          reorder: true,
          lowStock: true,
        },
      };
    } catch {
      return {
        workspaceName: "INVENTRA",
        currency: "INR",
        timezone: "Asia/Kolkata",
        notifications: {
          stockRisk: true,
          reorder: true,
          lowStock: true,
        },
      };
    }
  });

  const [saved, setSaved] = useState(false);

  function updateSetting(key, value) {
    setSettings((previous) => ({
      ...previous,
      [key]: value,
    }));
    setSaved(false);
  }

  function updateNotification(key, value) {
    setSettings((previous) => ({
      ...previous,
      notifications: {
        ...previous.notifications,
        [key]: value,
      },
    }));
    setSaved(false);
  }

  function saveSettings() {
    localStorage.setItem("inventra_settings", JSON.stringify(settings));
    setSaved(true);
  }

  return (
    <main className="main-content workspace-page">
      <section className="welcome-row">
        <div>
          <p className="eyebrow">INVENTRA CONFIGURATION</p>
          <h1>Settings</h1>
          <p className="welcome-subtitle">
            Manage your workspace preferences.
          </p>
        </div>

        <button className="workspace-button" onClick={saveSettings}>
          <CircleCheck size={16} />
          Save settings
        </button>
      </section>

      {saved && (
        <div className="settings-success">
          Settings saved successfully.
        </div>
      )}

      <section className="workspace-panel settings-section">
        <h2>General preferences</h2>
        <p>Configure your INVENTRA workspace.</p>

        <label>
          Workspace name
          <input
            value={settings.workspaceName}
            onChange={(e) =>
              updateSetting("workspaceName", e.target.value)
            }
          />
        </label>

        <label>
          Default currency
          <select
            value={settings.currency}
            onChange={(e) => updateSetting("currency", e.target.value)}
          >
            <option value="INR">Indian Rupee (₹)</option>
            <option value="USD">US Dollar ($)</option>
            <option value="EUR">Euro (€)</option>
          </select>
        </label>

        <label>
          Time zone
          <select
            value={settings.timezone}
            onChange={(e) => updateSetting("timezone", e.target.value)}
          >
            <option value="Asia/Kolkata">India Standard Time</option>
            <option value="UTC">UTC</option>
            <option value="Europe/London">London</option>
          </select>
        </label>
      </section>

      <section className="workspace-panel settings-section">
        <h2>Notification preferences</h2>
        <p>Choose which notification preferences you want enabled.</p>

        {[
          ["stockRisk", "High stockout risk alerts"],
          ["reorder", "Reorder notifications"],
          ["lowStock", "Low-stock notifications"],
        ].map(([key, label]) => (
          <div className="settings-toggle-row" key={key}>
            <span>{label}</span>
            <input
              type="checkbox"
              checked={settings.notifications[key]}
              onChange={(e) =>
                updateNotification(key, e.target.checked)
              }
            />
          </div>
        ))}
      </section>

      <section className="workspace-panel settings-section">
        <h2>About INVENTRA</h2>
        <p>Inventory and demand intelligence platform.</p>

        <div className="settings-about">
          <span>Platform</span>
          <strong>INVENTRA</strong>

          <span>Frontend</span>
          <strong>React + Vite</strong>

          <span>Backend</span>
          <strong>Python + FastAPI</strong>

          <span>Forecasting</span>
          <strong>Machine Learning</strong>
        </div>
      </section>
    </main>
  );
}
export default function App() {
  const [highRiskCount, setHighRiskCount] = useState(0);
  const [activePage, setActivePage] = useState("dashboard");

  useEffect(() => {
    getDashboard()
      .then((data) =>
        setHighRiskCount(Number(data?.high_stockout_risk || 0))
      )
      .catch((error) =>
        console.error("Sidebar metric loading error:", error)
      );
  }, []);

  return (
    <div className="app-layout">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />

      <CashBackground />

      <Sidebar
        highRiskCount={highRiskCount}
        activePage={activePage}
        onNavigate={setActivePage}
      />

     {activePage === "dashboard" ? (
  <Dashboard />
) : activePage === "inventory" ? (
  <Inventory />
) : activePage === "settings" ? (
  <SettingsPage />
) : (
  <WorkspacePage page={activePage} />
)}
    </div>
  );
}