import { useEffect, useMemo, useState } from "react";
import {
Search,
RefreshCw,
Package,
AlertTriangle,
CheckCircle2,
Clock,
X,
Save,
History,
Boxes,
ArrowUpRight,
} from "lucide-react";

import {
getInventory,
updateStock,
getStockHistory,
} from "../services/api";

const formatNumber = (value) =>
Number(value || 0).toLocaleString("en-IN", {
maximumFractionDigits: 2,
});

function getStatus(item) {
  const status = String(
    item.Inventory_Status || "Review required"
  ).toUpperCase();

  if (status.includes("HIGH STOCKOUT RISK")) {
    return "High risk";
  }

  if (status.includes("REORDER REQUIRED")) {
    return "Reorder required";
  }

  if (status.includes("STOCK BELOW TARGET")) {
    return "Stock below target";
  }

  if (status.includes("HEALTHY STOCK")) {
    return "Healthy";
  }

  return "Review required";
}

export default function Inventory() {
const [products, setProducts] = useState([]);
const [search, setSearch] = useState("");
const [filter, setFilter] = useState("All");
const [loading, setLoading] = useState(true);
const [error, setError] = useState("");
const [selectedProduct, setSelectedProduct] = useState(null);

const [quantity, setQuantity] = useState("");
const [reason, setReason] = useState("");
const [saving, setSaving] = useState(false);
const [message, setMessage] = useState("");

const [history, setHistory] = useState([]);
const [historyLoading, setHistoryLoading] = useState(false);

async function loadInventory() {
  try {
    setLoading(true);
    setError("");

    const response = await getInventory();
    setProducts(Array.isArray(response?.data) ? response.data : []);
  } catch (err) {
    setError(err.message || "Unable to load inventory.");
  } finally {
    setLoading(false);
  }
}

useEffect(() => {
  loadInventory();
}, []);

const filteredProducts = useMemo(() => {
  return products.filter((item) => {
    const matchesSearch = String(item.StockCode)
      .toLowerCase()
      .includes(search.toLowerCase());

    const status = getStatus(item).toLowerCase();

    const matchesFilter =
  filter === "All" ||
  (filter === "High risk" && status === "high risk") ||
  (filter === "Reorder required" && status === "reorder required") ||
  (filter === "Stock below target" && status === "stock below target") ||
  (filter === "Healthy" && status === "healthy");

    return matchesSearch && matchesFilter;
  });
}, [products, search, filter]);

const highRiskCount = products.filter(
  (item) => getStatus(item) === "High risk"
).length;

const reorderCount = products.filter(
  (item) => getStatus(item) === "Reorder required"
).length;

const belowTargetCount = products.filter(
  (item) => getStatus(item) === "Stock below target"
).length;

const healthyCount = products.filter(
  (item) => getStatus(item) === "Healthy"
).length;

function openStockEditor(product) {
  setSelectedProduct(product);
  setQuantity(String(product.Current_Stock ?? 0));
  setReason("");
  setMessage("");
  setHistory([]);
}

async function loadHistory(stockCode) {
  try {
    setHistoryLoading(true);

    const response = await getStockHistory(stockCode);
    setHistory(Array.isArray(response?.data) ? response.data : []);
  } catch (err) {
    setMessage(`Could not load history: ${err.message}`);
  } finally {
    setHistoryLoading(false);
  }
}

async function handleStockUpdate(event) {
  event.preventDefault();

  if (!selectedProduct || !reason.trim()) {
    setMessage("Please provide a reason for the stock adjustment.");
    return;
  }

  if (Number(quantity) < 0 || quantity === "") {
    setMessage("Please enter a valid stock quantity.");
    return;
  }

  try {
    setSaving(true);
    setMessage("");

    await updateStock(
      selectedProduct.StockCode,
      Number(quantity),
      reason.trim()
    );

    await loadInventory();

    setMessage("Stock updated successfully.");

    await loadHistory(selectedProduct.StockCode);

    const refreshed = await getInventory();
    const updatedProduct = refreshed.data.find(
      (item) =>
        String(item.StockCode) === String(selectedProduct.StockCode)
    );

    if (updatedProduct) {
      setSelectedProduct(updatedProduct);
      setQuantity(String(updatedProduct.Current_Stock));
    }
  } catch (err) {
    setMessage(err.message || "Stock update failed.");
  } finally {
    setSaving(false);
  }
}
return (
<main className="main-content inventory-page">

  <header className="topbar">
    <div className="breadcrumb">
      Workspace <span>/</span> Inventory Management
    </div>

    <button className="subtle-button" onClick={loadInventory}>
      <RefreshCw size={15} />
      Refresh inventory
    </button>
  </header>

  <section className="inventory-dashboard">

    <div className="welcome-row">
      <div>
        <div className="eyebrow">INVENTORY CONTROL</div>
        <h1>Inventory Management</h1>
        <p className="welcome-subtitle">
          Monitor stock levels, manage quantities and track adjustments.
        </p>
      </div>
    </div>

    {error && (
      <div className="inventory-message error">
        <AlertTriangle size={17} />
        {error}
      </div>
    )}

    <div className="inventory-stats">

      <article className="inventory-stat glass-card">
  <Package size={21} />
  <span>Total products</span>
  <strong>{products.length}</strong>
</article>

<article className="inventory-stat glass-card">
  <AlertTriangle size={21} />
  <span>High-risk products</span>
  <strong>{highRiskCount}</strong>
</article>

<article className="inventory-stat glass-card">
  <RefreshCw size={21} />
  <span>Reorder required</span>
  <strong>{reorderCount}</strong>
</article>

<article className="inventory-stat glass-card">
  <CheckCircle2 size={21} />
  <span>Healthy products</span>
  <strong>{healthyCount}</strong>
</article>

    </div>

    <section className="panel glass-card inventory-management-panel">

      <div className="panel-heading">
        <div>
          <h2>Product inventory</h2>
          <p>Current stock position across monitored products</p>
        </div>

        <span className="live-indicator">
          <i /> API CONNECTED
        </span>
      </div>

      <div className="inventory-controls">

        <label className="search-box inventory-search">
          <Search size={17} />
          <input
            placeholder="Search product code..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </label>

        <select
          className="inventory-filter"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        >
          <option>All</option>
<option>High risk</option>
<option>Reorder required</option>
<option>Stock below target</option>
<option>Healthy</option>
        </select>

      </div>

      {loading ? (
        <div className="inventory-empty">
          <RefreshCw className="inventory-spinner" size={24} />
          <p>Loading inventory...</p>
        </div>
      ) : (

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
              {filteredProducts.map((item) => {
                const status = getStatus(item);
                const highRisk = status === "High risk";
                const reorderRequired = status === "Reorder required";
                const belowTarget = status === "Stock below target";

                return (
                  <tr key={item.StockCode}>
                    <td>
                      <strong className="product-code">
                        {item.StockCode}
                      </strong>
                    </td>

                    <td>
                      {formatNumber(item.Current_Stock)}
                      <span className="unit-label"> units</span>
                    </td>

                    <td>
                      {formatNumber(item.Average_Daily_Forecast)}
                      <span className="unit-label"> units/day</span>
                    </td>

                    <td>
                      {formatNumber(item.Days_of_Cover)}
                      <span className="unit-label"> days</span>
                    </td>

                    <td>
                      <span
                        className={`status-pill ${
  highRisk
    ? "danger"
    : reorderRequired || belowTarget
    ? "warning"
    : "healthy"
}`}
                      >
                        <i />
                        {status}
                      </span>
                    </td>

                    <td>
                      <button
                        className="row-action inventory-edit-button"
                        onClick={() => openStockEditor(item)}
                      >
                        Manage <ArrowUpRight size={14} />
                      </button>
                    </td>
                  </tr>
                );
              })}

              {filteredProducts.length === 0 && (
                <tr>
                  <td colSpan="6" className="empty-row">
                    No matching products found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      <div className="inventory-table-footer">
        Showing {filteredProducts.length} of {products.length} products
      </div>

    </section>

  </section>

  {selectedProduct && (
    <div
      className="inventory-modal-overlay"
      onClick={() => setSelectedProduct(null)}
    >
      <section
        className="inventory-modal glass-card"
        onClick={(event) => event.stopPropagation()}
      >

        <div className="inventory-modal-heading">
          <div>
            <div className="eyebrow">PRODUCT MANAGEMENT</div>
            <h2>Product {selectedProduct.StockCode}</h2>
            <p>Update stock and review its adjustment history.</p>
          </div>

          <button
            className="inventory-close"
            onClick={() => setSelectedProduct(null)}
            aria-label="Close"
          >
            <X size={19} />
          </button>
        </div>

        <div className="inventory-current-stock">
          <span>Current available stock</span>
          <strong>
            {formatNumber(selectedProduct.Current_Stock)} units
          </strong>
        </div>

        <form onSubmit={handleStockUpdate}>

          <label className="inventory-form-label">
            New total stock quantity
            <input
              type="number"
              min="0"
              step="any"
              value={quantity}
              onChange={(event) => setQuantity(event.target.value)}
              required
            />
          </label>

          <label className="inventory-form-label">
            Reason for adjustment
            <input
              type="text"
              maxLength="200"
              placeholder="e.g. New stock received"
              value={reason}
              onChange={(event) => setReason(event.target.value)}
              required
            />
          </label>

          <button
            className="primary-button inventory-save-button"
            type="submit"
            disabled={saving}
          >
            <Save size={16} />
            {saving ? "Saving..." : "Save stock adjustment"}
          </button>

        </form>

        {message && (
          <div className="inventory-message">
            {message}
          </div>
        )}

        <div className="inventory-history-heading">
          <History size={18} />
          <h3>Stock adjustment history</h3>

          <button
            className="subtle-button"
            type="button"
            onClick={() => loadHistory(selectedProduct.StockCode)}
          >
            <RefreshCw size={14} />
            Refresh
          </button>
        </div>

        {historyLoading ? (
          <p className="inventory-history-empty">Loading history...</p>
        ) : history.length > 0 ? (
          <div className="inventory-history-list">
            {history.map((record, index) => (
              <div className="inventory-history-item" key={index}>
                <div>
                  <strong>
                    {formatNumber(record.Previous_Stock)} →{" "}
                    {formatNumber(record.New_Stock)}
                  </strong>
                  <p>{record.Reason}</p>
                  <small>
                    <Clock size={12} />
                    {record.Timestamp
                      ? new Date(record.Timestamp).toLocaleString("en-IN")
                      : "Timestamp unavailable"}
                  </small>
                </div>

                <span
                  className={
                    Number(record.Change) >= 0
                      ? "history-increase"
                      : "history-decrease"
                  }
                >
                  {Number(record.Change) > 0 ? "+" : ""}
                  {formatNumber(record.Change)}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="inventory-history-empty">
            No adjustment history loaded. Use Refresh to check records.
          </p>
        )}

      </section>
    </div>
  )}

</main>

);
}