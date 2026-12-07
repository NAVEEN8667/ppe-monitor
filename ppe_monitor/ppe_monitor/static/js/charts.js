/**
 * charts.js
 * ----------
 * Renders Chart.js visualisations on the dashboard page.
 *
 * Depends on:
 *   - Chart.js 4.x (loaded via CDN in layout.html)
 *   - `chartData` global injected by dashboard.html from the Flask template
 *
 * Charts rendered:
 *   1. barChart     — Horizontal bar chart of PPE compliance rates per category
 *   2. doughnutChart — Compliant vs Non-Compliant worker split
 */

"use strict";

(function () {
    /* ── Shared Chart Defaults ───────────────────────────────────── */
    Chart.defaults.color          = "#94a3b8";
    Chart.defaults.font.family    = "'Inter', system-ui, sans-serif";
    Chart.defaults.font.size      = 13;
    Chart.defaults.plugins.legend.labels.boxWidth = 14;
    Chart.defaults.plugins.legend.labels.padding  = 16;

    /* ── Utility: safe canvas context getter ─────────────────────── */
    /**
     * Get the 2D rendering context for a canvas element.
     * @param {string} canvasId - The element ID.
     * @returns {CanvasRenderingContext2D|null}
     */
    function getCtx(canvasId) {
        const canvas = document.getElementById(canvasId);
        return canvas ? canvas.getContext("2d") : null;
    }

    /* ── 1. Bar Chart — PPE Compliance Rates ─────────────────────── */
    (function renderBarChart() {
        const ctx = getCtx("barChart");
        if (!ctx || !window.chartData?.bar) return;

        const { labels, values, bg_colours } = window.chartData.bar;

        new Chart(ctx, {
            type: "bar",
            data: {
                labels,
                datasets: [
                    {
                        label:           "Compliance %",
                        data:            values,
                        backgroundColor: bg_colours,
                        borderRadius:    6,
                        borderSkipped:   false,
                        barPercentage:   0.6,
                        categoryPercentage: 0.7,
                    },
                    {
                        label:           "Target (100%)",
                        data:            Array(labels.length).fill(100),
                        type:            "line",
                        borderColor:     "rgba(148,163,184,0.3)",
                        borderDash:      [6, 4],
                        borderWidth:     1.5,
                        pointRadius:     0,
                        fill:            false,
                        tension:         0,
                    },
                ],
            },
            options: {
                responsive:          true,
                maintainAspectRatio: true,
                animation: {
                    duration: 900,
                    easing:   "easeOutQuart",
                },
                scales: {
                    x: {
                        grid: {
                            color:     "rgba(255,255,255,0.04)",
                            drawBorder: false,
                        },
                        ticks: { color: "#94a3b8", font: { weight: "600" } },
                    },
                    y: {
                        min: 0,
                        max: 100,
                        grid: {
                            color:     "rgba(255,255,255,0.05)",
                            drawBorder: false,
                        },
                        ticks: {
                            color:    "#94a3b8",
                            stepSize: 20,
                            callback: (val) => `${val}%`,
                        },
                    },
                },
                plugins: {
                    legend: {
                        display:  true,
                        position: "top",
                        align:    "end",
                        labels: { color: "#cbd5e1" },
                    },
                    tooltip: {
                        backgroundColor: "rgba(11,17,32,0.95)",
                        titleColor:      "#f1f5f9",
                        bodyColor:       "#94a3b8",
                        borderColor:     "rgba(29,78,216,0.3)",
                        borderWidth:     1,
                        padding:         10,
                        callbacks: {
                            label: (ctx) => {
                                if (ctx.dataset.type === "line") return null;
                                return ` ${ctx.parsed.y}% compliance`;
                            },
                        },
                    },
                },
            },
        });
    })();

    /* ── 2. Doughnut Chart — Worker Compliance Split ─────────────── */
    (function renderDoughnutChart() {
        const ctx = getCtx("doughnutChart");
        if (!ctx || !window.chartData?.doughnut) return;

        const { compliant, non_compliant } = window.chartData.doughnut;
        const total = compliant + non_compliant;

        new Chart(ctx, {
            type: "doughnut",
            data: {
                labels: ["Compliant", "Non-Compliant"],
                datasets: [
                    {
                        data:            [compliant, non_compliant],
                        backgroundColor: [
                            "rgba(34,197,94,0.85)",
                            "rgba(239,68,68,0.85)",
                        ],
                        hoverBackgroundColor: [
                            "rgba(34,197,94,1)",
                            "rgba(239,68,68,1)",
                        ],
                        borderColor:     "rgba(15,23,42,0.9)",
                        borderWidth:     3,
                        hoverOffset:     8,
                    },
                ],
            },
            options: {
                responsive:          true,
                maintainAspectRatio: true,
                cutout:              "68%",
                animation: {
                    animateRotate: true,
                    duration:      1000,
                    easing:        "easeOutBack",
                },
                plugins: {
                    legend: {
                        display:  true,
                        position: "bottom",
                        labels: {
                            color:     "#cbd5e1",
                            padding:   20,
                            usePointStyle: true,
                            pointStyle: "circle",
                        },
                    },
                    tooltip: {
                        backgroundColor: "rgba(11,17,32,0.95)",
                        titleColor:      "#f1f5f9",
                        bodyColor:       "#94a3b8",
                        borderColor:     "rgba(29,78,216,0.3)",
                        borderWidth:     1,
                        padding:         10,
                        callbacks: {
                            label: (ctx) => {
                                const val = ctx.parsed;
                                const pct = total > 0
                                    ? ((val / total) * 100).toFixed(1)
                                    : "0.0";
                                return ` ${val} worker(s) — ${pct}%`;
                            },
                        },
                    },
                    /* Centre label plugin */
                    afterDraw: null,
                },
            },
            plugins: [
                {
                    id: "centreText",
                    afterDraw(chart) {
                        const { ctx: c, chartArea: { left, right, top, bottom } } = chart;
                        const cx = (left + right) / 2;
                        const cy = (top  + bottom) / 2;

                        c.save();

                        /* Large number */
                        c.font         = "bold 2rem Inter, sans-serif";
                        c.fillStyle    = "#ffffff";
                        c.textAlign    = "center";
                        c.textBaseline = "middle";
                        c.fillText(String(total), cx, cy - 10);

                        /* Sub-label */
                        c.font      = "0.72rem Inter, sans-serif";
                        c.fillStyle = "#94a3b8";
                        c.fillText("Workers", cx, cy + 14);

                        c.restore();
                    },
                },
            ],
        });
    })();

    /* ── Download PDF via browser print dialog ───────────────────── */
    const pdfBtn = document.getElementById("download-report-btn");
    if (pdfBtn) {
        /* The download link already points to the HTML report endpoint;
           no additional JS required — keep as standard anchor behaviour. */
    }

})();
