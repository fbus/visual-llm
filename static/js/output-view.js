/* ═══════════════════════════════════════════════════════════
   Visual LLM — Étape 4 : Génération de la sortie
   La matrice d'attention grandit à chaque token généré.
   ═══════════════════════════════════════════════════════════ */

const OutputView = (() => {
    const MAX_CANVAS_PX = 500;

    const btnGenerate = () => document.getElementById("btn-generate-token");
    const btnRecalculate = () => document.getElementById("btn-recalculate");
    const btnGenerateAll = () => document.getElementById("btn-generate-all");
    const candidatesPanel = () => document.getElementById("candidates-panel");
    const candidatesList = () => document.getElementById("candidates-list");
    const chosenToken = () => document.getElementById("chosen-token");
    const generatedText = () => document.getElementById("generated-text");
    const genCanvas = () => document.getElementById("gen-attention-canvas");
    const genTooltip = () => document.getElementById("gen-attention-tooltip");

    let cellSize = 10;
    let isGenerating = false;

    function init() {
        btnGenerate().addEventListener("click", handleGenerate);
        btnRecalculate().addEventListener("click", handleRecalculate);
        btnGenerateAll().addEventListener("click", handleGenerateAll);
        genCanvas().addEventListener("mousemove", handleCanvasHover);
        genCanvas().addEventListener("mouseleave", () => genTooltip().classList.add("hidden"));
    }

    function refresh() {
        if (App.state.matrix) {
            cellSize = App.drawAttentionMatrix(
                genCanvas(), App.state.matrix, MAX_CANVAS_PX, App.state.tokens
            );
        }
    }

    async function handleGenerate() {
        if (!App.state.matrix) return;

        btnGenerate().disabled = true;
        try {
            const data = await App.api("/api/generate/token", {});

            // Afficher les candidats
            renderCandidates(data.candidates, data.chosen);

            // Ajouter au texte généré
            App.state.generatedText += data.chosen.text;
            generatedText().textContent = App.state.generatedText;

            App.state.genStep++;

            // Enable the recalculate button
            App.state.needsRecalculate = true;
            btnRecalculate().disabled = false;
        } catch (e) {
            console.error("Generate error:", e);
        } finally {
            btnGenerate().disabled = false;
        }
    }

    async function handleRecalculate() {
        btnRecalculate().disabled = true;
        try {
            const data = await App.api("/api/generate/recalculate", {});

            // Update matrix (it grew by 1 row and 1 column)
            App.state.matrix = data.matrix;
            App.state.matrixSize = data.size;

            // Animated redraw
            drawMatrixAnimated(data.matrix);

            App.state.needsRecalculate = false;
        } catch (e) {
            console.error("Recalculate error:", e);
        }
    }

    async function handleGenerateAll() {
        if (isGenerating) return;
        isGenerating = true;
        btnGenerateAll().disabled = true;
        btnGenerate().disabled = true;

        const maxTokens = 20; // Limite pour éviter une boucle infinie
        let count = 0;

        try {
            while (count < maxTokens) {
                // Générer un token
                const data = await App.api("/api/generate/token", {});
                renderCandidates(data.candidates, data.chosen);
                App.state.generatedText += data.chosen.text;
                generatedText().textContent = App.state.generatedText;
                App.state.genStep++;

                count++;

                // Attendre un peu pour que l'animation soit visible
                await new Promise(resolve => setTimeout(resolve, 300));

                // Recalculer la matrice
                const recalcData = await App.api("/api/generate/recalculate", {});
                App.state.matrix = recalcData.matrix;
                App.state.matrixSize = recalcData.size;
                drawMatrixAnimated(recalcData.matrix);

                // Attendre avant le prochain token
                await new Promise(resolve => setTimeout(resolve, 200));
            }
        } catch (e) {
            console.error("Generate all error:", e);
        } finally {
            isGenerating = false;
            btnGenerateAll().disabled = false;
            btnGenerate().disabled = false;
        }
    }

    function renderCandidates(candidates, chosen) {
        const panel = candidatesPanel();
        const list = candidatesList();
        panel.classList.remove("hidden");
        list.innerHTML = "";

        candidates.forEach(c => {
            const row = document.createElement("div");
            row.className = "candidate-row";
            if (c.id === chosen.id) row.classList.add("chosen");

            const pct = (c.probability * 100).toFixed(1);

            row.innerHTML = `
                <span class="candidate-text">"${escapeHtml(c.text)}"</span>
                <span class="candidate-prob">${pct}%</span>
                <div class="candidate-bar">
                    <div class="candidate-bar-fill" style="width: ${pct}%"></div>
                </div>
            `;
            list.appendChild(row);
        });

        chosenToken().textContent = `Token choisi : "${chosen.text}"`;
    }

    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function drawMatrixAnimated(matrix) {
        const cvs = genCanvas();
        const ctx = cvs.getContext("2d");

        // Flash animation: draw semi-transparent then full
        ctx.globalAlpha = 0.3;
        cellSize = App.drawAttentionMatrix(cvs, matrix, MAX_CANVAS_PX, App.state.tokens);

        setTimeout(() => {
            ctx.globalAlpha = 0.6;
            App.drawAttentionMatrix(cvs, matrix, MAX_CANVAS_PX, App.state.tokens);
        }, 100);

        setTimeout(() => {
            ctx.globalAlpha = 1.0;
            cellSize = App.drawAttentionMatrix(cvs, matrix, MAX_CANVAS_PX, App.state.tokens);
        }, 250);
    }

    function handleCanvasHover(e) {
        const cvs = genCanvas();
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
            genTooltip().classList.add("hidden");
            return;
        }

        const val = matrix[row][col];
        if (val === null || val === undefined || val < 0) {
            genTooltip().classList.add("hidden");
            return;
        }

        genTooltip().textContent = `[${row},${col}] : ${val.toFixed(4)}`;
        genTooltip().style.left = `${e.clientX - rect.left + 15}px`;
        genTooltip().style.top = `${e.clientY - rect.top + 15}px`;
        genTooltip().classList.remove("hidden");
    }

    document.addEventListener("DOMContentLoaded", init);

    return { refresh };
})();
