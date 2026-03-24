/* ═══════════════════════════════════════════════════════════
   Visual LLM — Étape 1 : Tokenization & Embedding
   ═══════════════════════════════════════════════════════════ */

const TokenizerView = (() => {
    const btn = () => document.getElementById("btn-tokenize");
    const textarea = () => document.getElementById("input-text");
    const tokensDisplay = () => document.getElementById("tokens-display");
    const tokenCount = () => document.getElementById("token-count");
    const infoPanel = () => document.getElementById("token-info-panel");
    const infoText = () => document.getElementById("info-token-text");
    const infoId = () => document.getElementById("info-token-id");
    const infoDim = () => document.getElementById("info-embed-dim");
    const embeddingCanvas = () => document.getElementById("embedding-heatmap");

    function init() {
        btn().addEventListener("click", handleTokenize);
    }

    async function handleTokenize() {
        const text = textarea().value.trim();
        if (!text) return;

        btn().disabled = true;
        btn().classList.add("loading");

        try {
            const data = await App.api("/api/tokenize", { text });
            App.state.tokens = data.tokens;
            renderTokens(data.tokens);
            tokenCount().textContent = `${data.tokens.length} tokens`;
        } catch (e) {
            console.error("Tokenization error:", e);
            tokenCount().textContent = "Erreur !";
        } finally {
            btn().disabled = false;
            btn().classList.remove("loading");
        }
    }

    function renderTokens(tokens) {
        const container = tokensDisplay();
        container.innerHTML = "";

        tokens.forEach((token, idx) => {
            const span = document.createElement("span");
            span.className = "token-span";
            span.style.backgroundColor = App.tokenColor(token.text);
            span.textContent = App.renderTokenText(token.text);
            span.dataset.index = idx;

            span.addEventListener("mouseenter", () => showInfo(token));
            span.addEventListener("mouseleave", () => hideInfo());

            container.appendChild(span);
        });
    }

    function showInfo(token) {
        const panel = infoPanel();
        panel.classList.remove("hidden");
        infoText().textContent = `"${token.text}"`;
        infoId().textContent = token.id;
        infoDim().textContent = token.embedding.length;

        // Dessiner la heatmap d'embedding
        const canvas = embeddingCanvas();
        const ctx = canvas.getContext("2d");
        const dim = token.embedding.length;
        const cellW = canvas.width / dim;
        const h = canvas.height;

        ctx.clearRect(0, 0, canvas.width, h);
        for (let i = 0; i < dim; i++) {
            ctx.fillStyle = App.embeddingColor(token.embedding[i]);
            ctx.fillRect(i * cellW, 0, cellW + 0.5, h);
        }

        // Afficher les valeurs texte du vecteur
        const textEl = document.getElementById("embedding-text-values");
        const vals = token.embedding.map(v => v.toFixed(3)).join(", ");
        textEl.textContent = `[ ${vals} ]`;
    }

    function hideInfo() {
        infoPanel().classList.add("hidden");
    }

    document.addEventListener("DOMContentLoaded", init);

    return { renderTokens };
})();
