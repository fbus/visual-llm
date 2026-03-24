/* ═══════════════════════════════════════════════════════════
   Visual LLM — Étape 3 : Layers (couches du transformer)
   Recalcul d'attention + MLP par layer, matrice triangulaire.
   ═══════════════════════════════════════════════════════════ */

const LayersView = (() => {
    const MAX_CANVAS_PX = 500;

    const btnAttention = () => document.getElementById("btn-layers-attention");
    const btnMlp = () => document.getElementById("btn-layers-mlp");
    const layersCounter = () => document.getElementById("layers-counter");
    const lastAction = () => document.getElementById("layers-last-action");
    const layersCanvas = () => document.getElementById("layers-attention-canvas");
    const layersTooltip = () => document.getElementById("layers-attention-tooltip");

    let cellSize = 10;

    function init() {
        btnAttention().addEventListener("click", handleAttention);
        btnMlp().addEventListener("click", handleMlp);
        layersCanvas().addEventListener("mousemove", handleCanvasHover);
        layersCanvas().addEventListener("mouseleave", () => layersTooltip().classList.add("hidden"));
    }

    function refresh() {
        if (App.state.matrix) {
            cellSize = App.drawAttentionMatrix(
                layersCanvas(), App.state.matrix, MAX_CANVAS_PX, App.state.tokens
            );
        }
        updateCounter();
        updateButtons();
    }

    function updateCounter() {
        const layer = App.state.currentLayer;
        const total = App.state.totalLayers;
        layersCounter().textContent = `Layer actuel : ${layer + 1} / ${total}`;
    }

    function updateButtons() {
        const done = App.state.currentLayer >= App.state.totalLayers;
        btnAttention().disabled = done;
        btnMlp().disabled = done;
        if (done) {
            lastAction().textContent = "Tous les layers ont été appliqués. Passez à l'étape suivante.";
        }
    }

    async function handleAttention() {
        btnAttention().disabled = true;
        try {
            const data = await App.api("/api/layers/attention", {});
            App.state.matrix = data.matrix;
            App.state.currentLayer = data.layer;
            cellSize = App.drawAttentionMatrix(
                layersCanvas(), data.matrix, MAX_CANVAS_PX, App.state.tokens
            );
            lastAction().textContent = `Attention Layer ${data.layer + 1} recalculée`;
            updateCounter();
        } catch (e) {
            console.error("Layers attention error:", e);
        } finally {
            btnAttention().disabled = false;
            updateButtons();
        }
    }

    async function handleMlp() {
        btnMlp().disabled = true;
        try {
            const data = await App.api("/api/layers/mlp", {});
            App.state.matrix = data.matrix;
            App.state.currentLayer = data.layer;
            App.state.totalLayers = data.total_layers;
            cellSize = App.drawAttentionMatrix(
                layersCanvas(), data.matrix, MAX_CANVAS_PX, App.state.tokens
            );
            lastAction().textContent = `MLP Layer ${data.layer} appliqué`;
            updateCounter();
        } catch (e) {
            console.error("Layers MLP error:", e);
        } finally {
            btnMlp().disabled = false;
            updateButtons();
        }
    }

    function handleCanvasHover(e) {
        const cvs = layersCanvas();
        const rect = cvs.getBoundingClientRect();
        const scaleX = cvs.width / rect.width;
        const scaleY = cvs.height / rect.height;
        const x = (e.clientX - rect.left) * scaleX;
        const y = (e.clientY - rect.top) * scaleY;
        const col = Math.floor(x / cellSize);
        const row = Math.floor(y / cellSize);

        const matrix = App.state.matrix;
        if (!matrix) return;
        const n = matrix.length;

        if (row < 0 || row >= n || col < 0 || col >= n) {
            layersTooltip().classList.add("hidden");
            return;
        }

        const val = matrix[row][col];
        if (val === null || val === undefined || val < 0) {
            layersTooltip().classList.add("hidden");
            return;
        }

        const tokens = App.state.tokens;
        const rowLabel = tokens[row] ? tokens[row].text.slice(0, 6) : row;
        const colLabel = tokens[col] ? tokens[col].text.slice(0, 6) : col;

        layersTooltip().textContent = `[${rowLabel}] → [${colLabel}] : ${val.toFixed(4)}`;
        layersTooltip().style.left = `${e.clientX - rect.left + 15}px`;
        layersTooltip().style.top = `${e.clientY - rect.top + 15}px`;
        layersTooltip().classList.remove("hidden");
    }

    document.addEventListener("DOMContentLoaded", init);

    return { refresh };
})();
