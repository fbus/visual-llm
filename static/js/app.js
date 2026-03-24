/* ═══════════════════════════════════════════════════════════
   Visual LLM — App principale (navigation, état partagé)
   ═══════════════════════════════════════════════════════════ */

const App = (() => {
    // État partagé entre les onglets
    const state = {
        tokens: [],           // [{id, text, embedding}]
        matrix: null,         // float[][] N×N (dynamic)
        matrixSize: 0,        // N (current matrix dimension)
        cursor: 0,            // progression attention
        currentLayer: 0,      // compteur de layers
        totalLayers: 6,       // nombre max de layers
        genStep: 0,           // compteur de tokens générés
        generatedText: "",
        needsRecalculate: false, // whether KV cache recalculate is needed
    };

    function init() {
        // Navigation par onglets
        document.querySelectorAll(".tab").forEach(tab => {
            tab.addEventListener("click", () => switchTab(tab.dataset.tab));
        });

        // Boutons "Étape suivante"
        document.querySelectorAll(".btn-next").forEach(btn => {
            btn.addEventListener("click", () => switchTab(btn.dataset.next));
        });
    }

    function switchTab(name) {
        document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
        document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));

        document.querySelector(`.tab[data-tab="${name}"]`).classList.add("active");
        document.getElementById(`page-${name}`).classList.add("active");

        if (name === "attention" && state.tokens.length > 0) {
            AttentionView.refresh();
        }
        if (name === "layers" && state.matrix) {
            LayersView.refresh();
        }
        if (name === "generation" && state.matrix) {
            OutputView.refresh();
        }
    }

    // Utilitaire : hash pour coloration HSL
    function toHslAngle(text) {
        let hash = 0;
        for (let i = 0; i < text.length; i++) {
            hash = text.charCodeAt(i) + ((hash << 5) - hash);
            hash = hash & hash;
        }
        return Math.abs(hash) % 360;
    }

    function tokenColor(text) {
        const hue = toHslAngle(text);
        return `hsl(${hue}, 80%, 85%)`;
    }

    function renderTokenText(text) {
        return text
            .replace(/ /g, "·")
            .replace(/\n/g, "↵\n")
            .replace(/\t/g, "→   ");
    }

    // Heatmap color: blanc → orange → rouge
    function heatmapColor(value) {
        const v = Math.max(0, Math.min(1, value));
        if (v < 0.5) {
            const t = v / 0.5;
            const r = 255;
            const g = Math.round(255 - (255 - 165) * t);
            const b = Math.round(255 * (1 - t));
            return `rgb(${r},${g},${b})`;
        } else {
            const t = (v - 0.5) / 0.5;
            const r = 255;
            const g = Math.round(165 * (1 - t));
            const b = 0;
            return `rgb(${r},${g},${b})`;
        }
    }

    // Embedding heatmap: bleu → blanc → rouge
    function embeddingColor(value) {
        const v = (value + 1) / 2;
        const clamped = Math.max(0, Math.min(1, v));
        if (clamped < 0.5) {
            const t = clamped / 0.5;
            return `rgb(${Math.round(t * 255)}, ${Math.round(t * 255)}, 255)`;
        } else {
            const t = (clamped - 0.5) / 0.5;
            return `rgb(255, ${Math.round(255 * (1 - t))}, ${Math.round(255 * (1 - t))})`;
        }
    }

    /**
     * Draw a dynamic N×N attention matrix on a canvas.
     * Matrix convention: value >= 0 = calculated, -1 = masked (causal), null = not yet calculated.
     * @param {HTMLCanvasElement} cvs
     * @param {Array<Array<number|null>>} matrix
     * @param {number} maxPx - max canvas size in pixels
     * @param {Array} tokens - token list for labels
     */
    function drawAttentionMatrix(cvs, matrix, maxPx, tokens) {
        const ctx = cvs.getContext("2d");
        const n = matrix.length;
        if (n === 0) return;

        const cellSize = Math.min(10, Math.floor(maxPx / n));
        const canvasSize = cellSize * n;
        cvs.width = canvasSize;
        cvs.height = canvasSize;

        ctx.clearRect(0, 0, canvasSize, canvasSize);

        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                const val = matrix[i][j];
                if (val === null || val === undefined) {
                    // Not yet calculated
                    ctx.fillStyle = "#ffffff";
                } else if (val < 0) {
                    // Masked (causal mask, above diagonal)
                    ctx.fillStyle = "#d0d0d0";
                } else {
                    // Calculated value [0, 1]
                    ctx.fillStyle = heatmapColor(val);
                }
                ctx.fillRect(j * cellSize, i * cellSize, cellSize, cellSize);
            }
        }

        // Grid lines
        if (cellSize >= 4) {
            ctx.strokeStyle = "rgba(0,0,0,0.08)";
            ctx.lineWidth = 0.5;
            for (let i = 0; i <= n; i++) {
                ctx.beginPath();
                ctx.moveTo(i * cellSize, 0);
                ctx.lineTo(i * cellSize, canvasSize);
                ctx.stroke();
                ctx.beginPath();
                ctx.moveTo(0, i * cellSize);
                ctx.lineTo(canvasSize, i * cellSize);
                ctx.stroke();
            }
        }

        return cellSize;
    }

    async function api(endpoint, body) {
        const res = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body)
        });
        if (!res.ok) throw new Error(`API error: ${res.status}`);
        return res.json();
    }

    document.addEventListener("DOMContentLoaded", init);

    return {
        state, switchTab, tokenColor, renderTokenText,
        heatmapColor, embeddingColor, drawAttentionMatrix, api
    };
})();
