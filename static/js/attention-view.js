/* ═══════════════════════════════════════════════════════════
   Visual LLM — Étape 2 : Attention (Layer 1)
   Matrice dynamique N×N avec masque causal triangulaire.
   ═══════════════════════════════════════════════════════════ */

const AttentionView = (() => {
    const MAX_CANVAS_PX = 640;

    const btnStep = () => document.getElementById("btn-attention-step");
    const btnAll = () => document.getElementById("btn-attention-all");
    const counter = () => document.getElementById("attention-counter");
    const tokensDisplay = () => document.getElementById("attention-tokens-display");
    const canvas = () => document.getElementById("attention-canvas");
    const tooltip = () => document.getElementById("attention-tooltip");

    let currentStep = -1;
    let cellSize = 10;

    function init() {
        btnStep().addEventListener("click", handleStep);
        btnAll().addEventListener("click", handleAll);
        canvas().addEventListener("mousemove", handleCanvasHover);
        canvas().addEventListener("mouseleave", () => tooltip().classList.add("hidden"));
    }

    const focusEl = () => document.getElementById("attention-focus");

    function refresh() {
        const tokens = App.state.tokens;
        if (!tokens.length) return;

        renderTokensReadonly(tokens);
        counter().textContent = `Token ${Math.max(0, currentStep + 1)} / ${tokens.length}`;

        if (App.state.matrix) {
            cellSize = App.drawAttentionMatrix(canvas(), App.state.matrix, MAX_CANVAS_PX, tokens);
            updateFocus(App.state.matrix, currentStep);
        }
    }

    function updateFocus(matrix, step) {
        if (step < 0 || !matrix || !matrix[step]) {
            focusEl().textContent = "";
            return;
        }
        const row = matrix[step];
        let maxVal = 0;
        for (const v of row) {
            if (v !== null && v !== undefined && v >= 0 && v > maxVal) maxVal = v;
        }
        const pct = Math.round(maxVal * 100);
        focusEl().textContent = `Focus : ${pct}%`;
        // Color: green when focused, orange/red when diluted
        if (pct >= 60) focusEl().style.color = "#2e7d32";
        else if (pct >= 30) focusEl().style.color = "#e65100";
        else focusEl().style.color = "#c62828";
    }

    function renderTokensReadonly(tokens) {
        const container = tokensDisplay();
        container.innerHTML = "";

        for (let i = 0; i < tokens.length; i++) {
            const span = document.createElement("span");
            span.className = "token-span";
            span.style.backgroundColor = App.tokenColor(tokens[i].text);
            span.textContent = App.renderTokenText(tokens[i].text);

            if (i > currentStep) {
                span.classList.add("grayed");
            }
            if (i === currentStep) {
                span.classList.add("cursor-active");
            }

            container.appendChild(span);
        }
    }

    async function handleStep() {
        const tokens = App.state.tokens;
        if (!tokens.length) return;
        if (currentStep >= tokens.length - 1) return;

        currentStep++;
        btnStep().disabled = true;

        try {
            const data = await App.api("/api/attention/step", {
                tokens: tokens,
                step: currentStep
            });

            App.state.matrix = data.matrix;
            App.state.matrixSize = data.matrix_size;
            App.state.cursor = data.cursor;
            cellSize = App.drawAttentionMatrix(canvas(), data.matrix, MAX_CANVAS_PX, tokens);
            refresh();
        } catch (e) {
            console.error("Attention step error:", e);
        } finally {
            btnStep().disabled = false;
        }
    }

    async function handleAll() {
        const tokens = App.state.tokens;
        if (!tokens.length) return;

        btnAll().disabled = true;
        btnStep().disabled = true;

        try {
            const startFrom = currentStep + 1;
            for (let i = startFrom; i < tokens.length; i++) {
                currentStep = i;
                const data = await App.api("/api/attention/step", {
                    tokens: tokens,
                    step: i
                });
                App.state.matrix = data.matrix;
                App.state.matrixSize = data.matrix_size;
                App.state.cursor = data.cursor;
                cellSize = App.drawAttentionMatrix(canvas(), data.matrix, MAX_CANVAS_PX, tokens);
                updateFocus(data.matrix, i);
                renderTokensReadonly(tokens);
                counter().textContent = `Token ${i + 1} / ${tokens.length}`;

                if (tokens.length - startFrom > 5) {
                    await new Promise(r => setTimeout(r, 60));
                }
            }
        } catch (e) {
            console.error("Attention all error:", e);
        } finally {
            btnAll().disabled = false;
            btnStep().disabled = false;
        }
    }

    function handleCanvasHover(e) {
        const cvs = canvas();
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
            tooltip().classList.add("hidden");
            return;
        }

        const val = matrix[row][col];
        if (val === null || val === undefined || val < 0) {
            tooltip().classList.add("hidden");
            return;
        }

        const tokens = App.state.tokens;
        const rowLabel = tokens[row] ? tokens[row].text.slice(0, 6) : row;
        const colLabel = tokens[col] ? tokens[col].text.slice(0, 6) : col;

        tooltip().textContent = `[${rowLabel}] → [${colLabel}] : ${val.toFixed(4)}`;
        tooltip().style.left = `${e.clientX - rect.left + 15}px`;
        tooltip().style.top = `${e.clientY - rect.top + 15}px`;
        tooltip().classList.remove("hidden");
    }

    document.addEventListener("DOMContentLoaded", init);

    return { refresh, reset() { currentStep = -1; } };
})();
