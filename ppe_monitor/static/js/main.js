/**
 * main.js
 * --------
 * Shared utilities for the PPE Monitor application.
 * Includes loading overlay injection and Bootstrap initialisation.
 */

"use strict";

/* ── Pass current year to any year-placeholder elements ──────────── */
document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".year-placeholder").forEach((el) => {
        el.textContent = new Date().getFullYear();
    });
});

/* ── Loading overlay ─────────────────────────────────────────────── */

/**
 * Show a full-screen loading overlay with a spinner.
 * @param {string} [message="Analysing image…"] - Text displayed below the spinner.
 */
function showLoading(message = "Analysing image…") {
    const overlay = document.createElement("div");
    overlay.className  = "loading-overlay";
    overlay.id         = "loading-overlay";
    overlay.innerHTML  = `
        <div class="loading-spinner" aria-hidden="true"></div>
        <p class="loading-text">${message}</p>
    `;
    document.body.appendChild(overlay);
}

/**
 * Remove the loading overlay if it exists.
 */
function hideLoading() {
    const overlay = document.getElementById("loading-overlay");
    if (overlay) overlay.remove();
}

/* ── Smooth scroll helper (called from layout.html) ─────────────── */
function smoothScroll(e) {
    const href = e.currentTarget.getAttribute("href");
    if (href && href.startsWith("#")) {
        e.preventDefault();
        const target = document.querySelector(href);
        if (target) target.scrollIntoView({ behavior: "smooth" });
    }
}

/* ── Toast notification helper ───────────────────────────────────── */

/**
 * Display a temporary Bootstrap-style toast notification.
 * @param {string} message   - Message text.
 * @param {"success"|"danger"|"warning"|"info"} type - Alert type.
 * @param {number} [duration=4000] - Auto-dismiss after ms.
 */
function showToast(message, type = "info", duration = 4000) {
    const container = _getOrCreateToastContainer();
    const toast     = document.createElement("div");
    const icons     = { success: "bi-check-circle-fill", danger: "bi-x-circle-fill",
                        warning: "bi-exclamation-triangle-fill", info: "bi-info-circle-fill" };
    const icon      = icons[type] || icons.info;

    toast.className = `alert alert-${type} alert-dismissible d-flex align-items-center gap-2
                       shadow fade show`;
    toast.style.cssText = "min-width:280px;max-width:400px;animation:fadeSlideDown 0.3s ease";
    toast.innerHTML = `
        <i class="bi ${icon} flex-shrink-0"></i>
        <span>${message}</span>
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    container.appendChild(toast);

    if (duration > 0) {
        setTimeout(() => {
            toast.classList.remove("show");
            setTimeout(() => toast.remove(), 200);
        }, duration);
    }
}

function _getOrCreateToastContainer() {
    let container = document.getElementById("toast-container");
    if (!container) {
        container = document.createElement("div");
        container.id = "toast-container";
        container.style.cssText =
            "position:fixed;top:80px;right:16px;z-index:9000;display:flex;flex-direction:column;gap:8px";
        document.body.appendChild(container);
    }
    return container;
}
