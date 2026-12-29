const API_BASE_URL = "http://127.0.0.1:8000";

async function fetchAPI(endpoint, options = {}) {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        ...options,
        headers: {
            "Content-Type": "application/json",
            ...options.headers,
        },
    });

    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(
            error.detail || `API request failed: ${response.status}`
        );
    }

    return response.json();
}

// Dashboard
export const getDashboard = () =>
    fetchAPI("/api/dashboard");

// Forecast
export const getForecast = () =>
    fetchAPI("/api/forecast");

// Inventory
export const getInventory = () =>
    fetchAPI("/api/inventory");

// Historical demand
export const getDemand = () =>
    fetchAPI("/api/demand");

// Historical demand summary
export const getDemandSummary = () =>
    fetchAPI("/api/demand/summary");

// Update product stock
export const updateStock = (stockCode, quantity, reason) =>
    fetchAPI(
        `/api/inventory/${encodeURIComponent(stockCode)}/stock`,
        {
            method: "PATCH",
            body: JSON.stringify({
                quantity,
                reason,
            }),
        }
    );

// Retrieve stock adjustment history
export const getStockHistory = (stockCode) =>
    fetchAPI(
        `/api/inventory/${encodeURIComponent(stockCode)}/history`
    );