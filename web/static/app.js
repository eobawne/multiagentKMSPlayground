"use strict";

document.addEventListener("DOMContentLoaded", () => {
    const GOOGLE_API_MODELS = ["gemma-4-31b-it", "gemini-3.5-flash-lite"];
    const ZERO_ITER_NOTICE_TEXT =
        "Режим 0 итераций: Критик запускается однократно в финале только для выставления оценки без возврата на доработку";

    // =========================================================================
    // 0. Навигация по вкладкам
    // =========================================================================
    const tabBtnSingle = document.getElementById("tabBtnSingle");
    const tabBtnBenchmark = document.getElementById("tabBtnBenchmark");
    const tabPanelSingle = document.getElementById("tabPanelSingle");
    const tabPanelBenchmark = document.getElementById("tabPanelBenchmark");

    function switchTab(tabName) {
        const isSingle = tabName === "single";
        tabBtnSingle.classList.toggle("active", isSingle);
        tabBtnSingle.setAttribute("aria-selected", String(isSingle));
        tabBtnBenchmark.classList.toggle("active", !isSingle);
        tabBtnBenchmark.setAttribute("aria-selected", String(!isSingle));

        tabPanelSingle.classList.toggle("hidden", !isSingle);
        tabPanelBenchmark.classList.toggle("hidden", isSingle);
    }

    tabBtnSingle.addEventListener("click", () => switchTab("single"));
    tabBtnBenchmark.addEventListener("click", () => switchTab("benchmark"));

    // =========================================================================
    // 1. Элементы инфраструктуры и одиночного запуска (Этапы 1–2)
    // =========================================================================
    const backendSelect = document.getElementById("backendSelect");
    const localControlsPanel = document.getElementById("localControlsPanel");
    const apiControlsPanel = document.getElementById("apiControlsPanel");
    const baseModelSelect = document.getElementById("baseModelSelect");
    const draftModelSelect = document.getElementById("draftModelSelect");
    const mmprojModelSelect = document.getElementById("mmprojModelSelect");
    const ctxSizeInput = document.getElementById("ctxSizeInput");
    const btnRefreshModels = document.getElementById("btnRefreshModels");
    const btnStartServer = document.getElementById("btnStartServer");
    const btnStopServer = document.getElementById("btnStopServer");
    const statusDot = document.getElementById("statusDot");
    const statusText = document.getElementById("statusText");
    const statusMeta = document.getElementById("statusMeta");
    const serverLogPreview = document.getElementById("serverLogPreview");

    const useFallbackCheckbox = document.getElementById("useFallbackCheckbox");
    const fallbackConfigPanel = document.getElementById("fallbackConfigPanel");
    const fallbackApiKey = document.getElementById("fallbackApiKey");
    const fallbackModelSelect = document.getElementById("fallbackModelSelect");
    const directApiKey = document.getElementById("directApiKey");
    const directApiModelSelect = document.getElementById("directApiModelSelect");

    const kbStatusPill = document.getElementById("kbStatusPill");
    const btnReloadKb = document.getElementById("btnReloadKb");
    const modeRadios = document.querySelectorAll('input[name="pipelineMode"]');
    const modeMultiLabel = document.getElementById("modeMultiLabel");
    const modeSingleLabel = document.getElementById("modeSingleLabel");
    const maxIterGroup = document.getElementById("maxIterGroup");
    const memoryModeGroup = document.getElementById("memoryModeGroup");
    const memoryModeSelect = document.getElementById("memoryModeSelect");
    const maxIterationsInput = document.getElementById("maxIterationsInput");
    const maxIterVal = document.getElementById("maxIterVal");
    const singleZeroIterNotice = document.getElementById("singleZeroIterNotice");
    const temperatureInput = document.getElementById("temperatureInput");
    const maxTokensInput = document.getElementById("maxTokensInput");
    const taskInput = document.getElementById("taskInput");
    const btnRunPipeline = document.getElementById("btnRunPipeline");
    const activeRunBadge = document.getElementById("activeRunBadge");
    const systemNoticeBanner = document.getElementById("systemNoticeBanner");

    const agentRoles = ["researcher", "curator", "editor", "critic"];
    const verdictBox = document.getElementById("verdictBox");
    const finalAnswerBox = document.getElementById("finalAnswerBox");
    const btnCopyAnswer = document.getElementById("btnCopyAnswer");

    const mLatency = document.getElementById("mLatency");
    const mLlmCalls = document.getElementById("mLlmCalls");
    const mTokens = document.getElementById("mTokens");
    const mRevisions = document.getElementById("mRevisions");
    const benchmarkHistoryBody = document.getElementById("benchmarkHistoryBody");

    let isRunningPipeline = false;
    let singleRunHistory = [];
    let discoveredLocalModels = [];

    // =========================================================================
    // 2. Элементы вкладки «Бенчмарк» (Этап 3)
    // =========================================================================
    const benchSelectedTasksCount = document.getElementById("benchSelectedTasksCount");
    const btnBenchSelectAll = document.getElementById("btnBenchSelectAll");
    const btnBenchClearAll = document.getElementById("btnBenchClearAll");
    const btnBenchReloadKbTasks = document.getElementById("btnBenchReloadKbTasks");
    const benchTasksList = document.getElementById("benchTasksList");

    const benchEvalMode = document.getElementById("benchEvalMode");
    const benchJudgeConfigRow = document.getElementById("benchJudgeConfigRow");
    const benchJudgeBackend = document.getElementById("benchJudgeBackend");
    const benchJudgeModel = document.getElementById("benchJudgeModel");
    const benchApiKey = document.getElementById("benchApiKey");
    const benchDelaySec = document.getElementById("benchDelaySec");
    const benchMaxRetries = document.getElementById("benchMaxRetries");
    const benchBackoffSec = document.getElementById("benchBackoffSec");
    const benchSaveFullTraces = document.getElementById("benchSaveFullTraces");

    const btnAddBenchProfile = document.getElementById("btnAddBenchProfile");
    const benchProfilesContainer = document.getElementById("benchProfilesContainer");

    const benchStatusBadge = document.getElementById("benchStatusBadge");
    const btnStartBenchmark = document.getElementById("btnStartBenchmark");
    const btnStopBenchmark = document.getElementById("btnStopBenchmark");
    const benchProgressLabel = document.getElementById("benchProgressLabel");
    const benchProgressPercent = document.getElementById("benchProgressPercent");
    const benchProgressBar = document.getElementById("benchProgressBar");
    const benchActiveDetail = document.getElementById("benchActiveDetail");
    const benchSavedFilesBanner = document.getElementById("benchSavedFilesBanner");
    const benchEventLog = document.getElementById("benchEventLog");
    const benchSummaryTableBody = document.getElementById("benchSummaryTableBody");

    let benchmarkTasks = [];
    let selectedTaskIds = new Set();
    let benchProfiles = [];
    let profileSeq = 1;
    let activeBenchmarkEventSource = null;
    let isBenchmarkRunning = false;
    let liveBenchmarkResults = [];

    // =========================================================================
    // Вспомогательные утилиты
    // =========================================================================
    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function getAvailableLocalModelOptions() {
        if (discoveredLocalModels.length > 0) {
            return discoveredLocalModels.map((m) => ({
                value: m.relative_path,
                label: `${m.name} (${m.size_gb} GB)`,
            }));
        }
        return [{ value: "local-gguf", label: "local-gguf (активный llama-server)" }];
    }

    function getModelOptionsForBackend(backend) {
        if (backend === "google") {
            return GOOGLE_API_MODELS.map((id) => ({ value: id, label: id }));
        }
        return getAvailableLocalModelOptions();
    }

    function populateSelectWithOptions(selectEl, options, preferredValue) {
        selectEl.innerHTML = "";
        options.forEach((opt) => {
            const el = document.createElement("option");
            el.value = opt.value;
            el.textContent = opt.label;
            selectEl.appendChild(el);
        });
        if (preferredValue && options.some((o) => o.value === preferredValue)) {
            selectEl.value = preferredValue;
        } else if (options.length > 0) {
            selectEl.value = options[0].value;
        }
    }

    // =========================================================================
    // Логика вкладки «Одиночный запуск»
    // =========================================================================
    backendSelect.addEventListener("change", () => {
        const isLocal = backendSelect.value === "local";
        localControlsPanel.classList.toggle("hidden", !isLocal);
        apiControlsPanel.classList.toggle("hidden", isLocal);
    });

    useFallbackCheckbox.addEventListener("change", () => {
        fallbackConfigPanel.classList.toggle("hidden", !useFallbackCheckbox.checked);
    });

    function getSelectedMode() {
        const checked = document.querySelector('input[name="pipelineMode"]:checked');
        return checked ? checked.value : "multi_agent";
    }

    function updateSingleZeroIterHint() {
        const mode = getSelectedMode();
        const iterVal = parseInt(maxIterationsInput.value, 10);
        maxIterVal.textContent = String(iterVal);
        const shouldShow = mode === "multi_agent" && iterVal === 0;
        singleZeroIterNotice.classList.toggle("hidden", !shouldShow);
    }

    modeRadios.forEach((radio) => {
        radio.addEventListener("change", () => {
            const mode = getSelectedMode();
            const isMulti = mode === "multi_agent";
            modeMultiLabel.classList.toggle("active", isMulti);
            modeSingleLabel.classList.toggle("active", !isMulti);
            maxIterGroup.style.opacity = isMulti ? "1" : "0.45";
            maxIterationsInput.disabled = !isMulti;
            memoryModeGroup.style.opacity = isMulti ? "1" : "0.45";
            memoryModeSelect.disabled = !isMulti;
            updateSingleZeroIterHint();
        });
    });

    maxIterationsInput.addEventListener("input", updateSingleZeroIterHint);

    async function loadKbStatus(reload = false) {
        try {
            const url = reload ? "/api/knowledge/reload" : "/api/knowledge/status";
            const method = reload ? "POST" : "GET";
            const resp = await fetch(url, { method });
            if (!resp.ok) return null;
            const data = await resp.json();
            kbStatusPill.textContent = `БЗ (BM25): ${data.files_count} файл(ов), ${data.chunks_count} чанков`;
            return data;
        } catch (_) {
            kbStatusPill.textContent = "БЗ: ошибка индекса";
            return null;
        }
    }

    btnReloadKb.addEventListener("click", () => loadKbStatus(true));

    async function loadModels(forceRefresh = false) {
        btnRefreshModels.disabled = true;
        try {
            const endpoint = forceRefresh ? "/api/models/refresh" : "/api/models";
            const method = forceRefresh ? "POST" : "GET";
            const response = await fetch(endpoint, { method });
            if (!response.ok) return;
            const data = await response.json();

            discoveredLocalModels = data.base_models || [];

            const prevBase = baseModelSelect.value;
            baseModelSelect.innerHTML = "";
            if (discoveredLocalModels.length === 0) {
                baseModelSelect.innerHTML = '<option value="">-- Нет файлов .gguf в models/ --</option>';
            } else {
                discoveredLocalModels.forEach((m) => {
                    const opt = document.createElement("option");
                    opt.value = m.relative_path;
                    opt.textContent = `${m.name} (${m.size_gb} GB)`;
                    baseModelSelect.appendChild(opt);
                });
                if (prevBase && Array.from(baseModelSelect.options).some((o) => o.value === prevBase)) {
                    baseModelSelect.value = prevBase;
                }
            }

            draftModelSelect.innerHTML = '<option value="">Отключено</option>';
            (data.draft_models || []).forEach((m) => {
                const opt = document.createElement("option");
                opt.value = m.relative_path;
                opt.textContent = `${m.name} (${m.size_mb} MB)`;
                draftModelSelect.appendChild(opt);
            });

            mmprojModelSelect.innerHTML = '<option value="">Отключено</option>';
            (data.mmproj_models || []).forEach((m) => {
                const opt = document.createElement("option");
                opt.value = m.relative_path;
                opt.textContent = `${m.name} (${m.size_mb} MB)`;
                mmprojModelSelect.appendChild(opt);
            });

            // Синхронизируем списки локальных моделей на вкладке «Бенчмарк»
            refreshJudgeModelSelect();
            renderBenchmarkProfiles();
        } finally {
            btnRefreshModels.disabled = false;
        }
    }

    btnRefreshModels.addEventListener("click", () => loadModels(true));

    async function pollServerStatus() {
        try {
            const response = await fetch("/api/server/status");
            if (!response.ok) return;
            const status = await response.json();
            renderServerStatus(status);
        } catch (_) {}
    }

    function renderServerStatus(status) {
        const state = status.state || "Stopped";
        statusText.textContent = state;
        statusDot.className = "status-dot";

        if (state === "Running") {
            statusDot.classList.add("running");
            const pidPart = status.pid ? `PID: ${status.pid} | ` : "";
            statusMeta.textContent = `${pidPart}${status.active_model || `Port: ${status.port}`}`;
            btnStartServer.disabled = false;
            btnStopServer.disabled = false;
        } else if (state === "Starting") {
            statusDot.classList.add("starting");
            statusMeta.textContent = "Загрузка в VRAM...";
            btnStartServer.disabled = true;
            btnStopServer.disabled = false;
        } else if (state === "Error") {
            statusDot.classList.add("error");
            statusMeta.textContent = "Ошибка";
            btnStartServer.disabled = false;
            btnStopServer.disabled = true;
        } else {
            statusDot.classList.add("stopped");
            statusMeta.textContent = `Port: ${status.port}`;
            btnStartServer.disabled = false;
            btnStopServer.disabled = true;
        }

        const logLines = [];
        if (status.last_error) logLines.push(`[ERROR] ${status.last_error}`);
        if (status.recent_logs && status.recent_logs.length > 0) {
            logLines.push(...status.recent_logs);
        }
        if (logLines.length > 0) {
            serverLogPreview.textContent = logLines.join("\n");
            serverLogPreview.scrollTop = serverLogPreview.scrollHeight;
        }
    }

    btnStartServer.addEventListener("click", async () => {
        const selectedModel = baseModelSelect.value;
        if (!selectedModel) {
            alert("Выберите базовую GGUF-модель из списка.");
            return;
        }
        btnStartServer.disabled = true;
        statusText.textContent = "Starting";
        statusDot.className = "status-dot starting";

        try {
            const response = await fetch("/api/server/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    model_path: selectedModel,
                    draft_path: draftModelSelect.value || null,
                    mmproj_path: mmprojModelSelect.value || null,
                    ctx_size: parseInt(ctxSizeInput.value, 10) || 16384,
                }),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || "Ошибка старта");
            renderServerStatus(data);
        } catch (err) {
            serverLogPreview.textContent = `[ОШИБКА]: ${err.message}`;
            await pollServerStatus();
        }
    });

    btnStopServer.addEventListener("click", async () => {
        btnStopServer.disabled = true;
        try {
            const response = await fetch("/api/server/stop", { method: "POST" });
            const data = await response.json();
            renderServerStatus(data);
        } catch (_) {}
    });

    function resetPipelineUI(mode, maxIter, memoryMode) {
        systemNoticeBanner.classList.add("hidden");
        systemNoticeBanner.textContent = "";
        verdictBox.classList.add("hidden");
        verdictBox.innerHTML = "";
        finalAnswerBox.textContent = "Выполнение пайплайна...";

        agentRoles.forEach((role) => {
            const card = document.getElementById(`card-${role}`);
            const badge = document.getElementById(`state-${role}`);
            const stream = document.getElementById(`stream-${role}`);
            const footer = document.getElementById(`footer-${role}`);

            card.className = "agent-card";
            stream.textContent = "";
            footer.textContent = "—";

            if (mode === "single_agent" && (role === "researcher" || role === "curator")) {
                card.classList.add("skipped-step");
                badge.className = "state-badge waiting";
                badge.textContent = "Пропущен (Baseline)";
            } else if (mode === "multi_agent" && memoryMode === "raw" && role === "curator") {
                card.classList.add("skipped-step");
                badge.className = "state-badge waiting";
                badge.textContent = "Пропущен (raw)";
            } else {
                badge.className = "state-badge waiting";
                badge.textContent = "Ожидание";
            }
        });

        if (mode === "single_agent") {
            document.getElementById("iter-editor").textContent = "Baseline (1/1)";
            document.getElementById("iter-critic").textContent = "Оценка (0 правок)";
        } else if (maxIter === 0) {
            document.getElementById("iter-editor").textContent = "Итерация: 1/1";
            document.getElementById("iter-critic").textContent = "Оценка (0 правок)";
        } else {
            document.getElementById("iter-editor").textContent = `Итерация: 1/${maxIter}`;
            document.getElementById("iter-critic").textContent = `Итерация: 1/${maxIter}`;
        }
    }

    function setAgentState(role, stateStr, labelText) {
        const card = document.getElementById(`card-${role}`);
        const badge = document.getElementById(`state-${role}`);
        if (!card || !badge) return;

        card.classList.remove("active-step", "done-step");
        if (stateStr === "running") {
            card.classList.add("active-step");
            badge.className = "state-badge running";
        } else if (stateStr === "done") {
            card.classList.add("done-step");
            badge.className = "state-badge done";
        } else {
            badge.className = "state-badge waiting";
        }
        badge.textContent = labelText;
    }

    function renderCriticVerdict(verdict, iteration, maxIterations) {
        verdictBox.classList.remove("hidden", "approved", "revision");
        verdictBox.classList.add(verdict.approved ? "approved" : "revision");

        let statusTitle;
        if (maxIterations === 0) {
            statusTitle = verdict.approved
                ? "✓ APPROVED (Финальная оценка без правок)"
                : "ℹ ОЦЕНКА КРИТИКА (Режим 0 итераций)";
        } else {
            statusTitle = verdict.approved
                ? `✓ APPROVED (Утверждено на итерации ${iteration}/${maxIterations})`
                : `↻ NEEDS REVISION (На доработку — итерация ${iteration}/${maxIterations})`;
        }

        let html = `<div class="verdict-header"><span>${statusTitle}</span><span>Score: ${verdict.score}/10</span></div>`;

        if (verdict.issues && verdict.issues.length > 0) {
            const items = verdict.issues.map((i) => `<li>${escapeHtml(i)}</li>`).join("");
            html += `<div><strong>Замечания:</strong><ul class="verdict-list">${items}</ul></div>`;
        }
        if (verdict.suggestions && verdict.suggestions.length > 0 && !verdict.approved) {
            const sugs = verdict.suggestions.map((s) => `<li>${escapeHtml(s)}</li>`).join("");
            html += `<div><strong>Инструкции Редактору:</strong><ul class="verdict-list">${sugs}</ul></div>`;
        }
        verdictBox.innerHTML = html;
    }

    btnRunPipeline.addEventListener("click", async () => {
        if (isRunningPipeline) return;
        const taskText = taskInput.value.trim();
        if (!taskText) {
            alert("Введите задачу или вопрос для базы знаний.");
            return;
        }

        const mode = getSelectedMode();
        const maxIter = mode === "multi_agent" ? parseInt(maxIterationsInput.value, 10) : 0;
        const memoryMode = mode === "multi_agent" ? memoryModeSelect.value : "raw";
        const selectedBackend = backendSelect.value;
        const isLocal = selectedBackend === "local";

        resetPipelineUI(mode, maxIter, memoryMode);
        isRunningPipeline = true;
        btnRunPipeline.disabled = true;
        activeRunBadge.textContent =
            mode === "multi_agent" ? "Выполняется: Multi-Agent..." : "Выполняется: Baseline...";

        const payload = {
            task: taskText,
            mode: mode,
            max_iterations: isNaN(maxIter) ? 2 : maxIter,
            memory_mode: memoryMode,
            backend: selectedBackend,
            model: isLocal ? (baseModelSelect.value || "local-gguf") : directApiModelSelect.value,
            use_fallback: isLocal ? useFallbackCheckbox.checked : false,
            api_key: isLocal ? (fallbackApiKey.value || null) : (directApiKey.value || null),
            fallback_model: fallbackModelSelect.value,
            temperature: parseFloat(temperatureInput.value) || 0.2,
            max_tokens: parseInt(maxTokensInput.value, 10) || 2048,
        };

        try {
            const response = await fetch("/api/pipeline/run", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });

            if (!response.ok || !response.body) {
                const errText = await response.text();
                throw new Error(`HTTP ${response.status}: ${errText}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let buffer = "";

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const blocks = buffer.split("\n\n");
                buffer = blocks.pop() || "";

                for (const block of blocks) {
                    const line = block.trim();
                    if (!line.startsWith("data:")) continue;
                    const jsonStr = line.slice(5).trim();
                    if (!jsonStr) continue;
                    try {
                        const evt = JSON.parse(jsonStr);
                        handlePipelineEvent(evt);
                    } catch (_) {}
                }
            }
        } catch (err) {
            finalAnswerBox.textContent = `[Ошибка выполнения пайплайна]: ${err.message}`;
            activeRunBadge.textContent = "Ошибка";
        } finally {
            isRunningPipeline = false;
            btnRunPipeline.disabled = false;
        }
    });

    function handlePipelineEvent(evt) {
        if (evt.type === "agent_start") {
            const role = evt.agent;
            const streamEl = document.getElementById(`stream-${role}`);
            if (streamEl && evt.iteration > 1) {
                streamEl.textContent = `[--- Итерация ${evt.iteration}/${evt.max_iterations} ---]\n`;
            }
            if (role === "editor" || role === "critic") {
                const iterBadge = document.getElementById(`iter-${role}`);
                if (iterBadge) {
                    if (evt.max_iterations === 0) {
                        iterBadge.textContent = role === "critic" ? "Оценка (0 правок)" : "Итерация: 1/1";
                    } else {
                        iterBadge.textContent = `Итерация: ${evt.iteration}/${evt.max_iterations}`;
                    }
                }
            }
            setAgentState(role, "running", "В процессе");
        } else if (evt.type === "agent_token") {
            const streamEl = document.getElementById(`stream-${evt.agent}`);
            if (streamEl) {
                streamEl.textContent += evt.content;
                streamEl.scrollTop = streamEl.scrollHeight;
            }
        } else if (evt.type === "critic_verdict") {
            renderCriticVerdict(evt.verdict, evt.iteration, evt.max_iterations);
        } else if (evt.type === "agent_done") {
            setAgentState(evt.agent, "done", "Завершено");
            const footerEl = document.getElementById(`footer-${evt.agent}`);
            if (footerEl) {
                footerEl.textContent = `Время: ${evt.duration_s} с | Токены: ${evt.tokens}`;
            }
        } else if (evt.type === "system") {
            systemNoticeBanner.textContent = evt.content;
            systemNoticeBanner.classList.remove("hidden");
        } else if (evt.type === "pipeline_result") {
            const st = evt.state;
            const m = evt.metrics;

            finalAnswerBox.textContent = st.final_answer || "Пустой ответ";
            mLatency.textContent = `${m.wall_clock_time_s} s`;
            mLlmCalls.textContent = `${m.llm_calls_count}`;
            mTokens.textContent = `${m.total_tokens} (${m.total_prompt_tokens}/${m.total_completion_tokens})`;
            mRevisions.textContent = `${m.revision_count}`;
            activeRunBadge.textContent = "Завершено успешно";

            appendSingleRunHistoryRow(m);
        } else if (evt.type === "error") {
            systemNoticeBanner.textContent = `[Ошибка]: ${evt.content}`;
            systemNoticeBanner.classList.remove("hidden");
            activeRunBadge.textContent = "Сбой";
        }
    }

    function appendSingleRunHistoryRow(m) {
        singleRunHistory.unshift(m);
        benchmarkHistoryBody.innerHTML = "";

        singleRunHistory.slice(0, 8).forEach((row) => {
            const tr = document.createElement("tr");
            const modeLabel =
                row.mode === "multi_agent" ? "Multi-Agent (4 роли)" : "Single-Agent Baseline";
            const scoreVal = row.critic_score !== null && row.critic_score !== undefined
                ? row.critic_score
                : row.final_score;
            const scoreStr = scoreVal !== null && scoreVal !== undefined ? `${scoreVal}/10` : "—";
            tr.innerHTML = `
                <td><strong>${modeLabel}</strong></td>
                <td>${escapeHtml(row.backend_used)}</td>
                <td>${row.wall_clock_time_s} s</td>
                <td>${row.llm_calls_count}</td>
                <td>${row.total_tokens}</td>
                <td>${row.revision_count}</td>
                <td>${scoreStr}</td>
            `;
            benchmarkHistoryBody.appendChild(tr);
        });
    }

    btnCopyAnswer.addEventListener("click", async () => {
        const text = finalAnswerBox.textContent || "";
        if (!text) return;
        await navigator.clipboard.writeText(text);
        const orig = btnCopyAnswer.textContent;
        btnCopyAnswer.textContent = "✓ Скопировано";
        setTimeout(() => {
            btnCopyAnswer.textContent = orig;
        }, 1500);
    });

    // =========================================================================
    // 3. Логика вкладки «Бенчмарк» (Этап 3)
    // =========================================================================
    async function loadBenchmarkTasks(preserveSelection = false) {
        const prevSelected = new Set(selectedTaskIds);
        const prevKnown = new Set(benchmarkTasks.map((t) => t.id));
        try {
            const resp = await fetch("/api/benchmark/tasks", { cache: "no-store" });
            if (!resp.ok) {
                throw new Error(`HTTP ${resp.status}`);
            }
            const tasks = await resp.json();
            benchmarkTasks = Array.isArray(tasks) ? tasks : [];

            selectedTaskIds.clear();
            benchmarkTasks.forEach((task) => {
                if (!preserveSelection) {
                    selectedTaskIds.add(task.id);
                } else if (prevSelected.has(task.id) || !prevKnown.has(task.id)) {
                    selectedTaskIds.add(task.id);
                }
            });

            renderBenchmarkTasks();
        } catch (err) {
            benchTasksList.innerHTML = `<div class="empty-hint">Ошибка загрузки data/benchmark_tasks.json: ${escapeHtml(err.message)}</div>`;
            updateSelectedTasksBadge();
        }
    }

    function updateSelectedTasksBadge() {
        benchSelectedTasksCount.textContent = `${selectedTaskIds.size} / ${benchmarkTasks.length} выбрано`;
    }

    function renderBenchmarkTasks() {
        if (benchmarkTasks.length === 0) {
            benchTasksList.innerHTML = '<div class="empty-hint">Файл data/benchmark_tasks.json не содержит задач.</div>';
            updateSelectedTasksBadge();
            return;
        }

        benchTasksList.innerHTML = "";
        benchmarkTasks.forEach((task) => {
            const label = document.createElement("label");
            label.className = "bench-task-item";

            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.value = task.id;
            checkbox.checked = selectedTaskIds.has(task.id);
            checkbox.addEventListener("change", () => {
                if (checkbox.checked) {
                    selectedTaskIds.add(task.id);
                } else {
                    selectedTaskIds.delete(task.id);
                }
                updateSelectedTasksBadge();
            });

            const body = document.createElement("div");
            body.className = "bench-task-body";
            body.innerHTML = `
                <div class="bench-task-top">
                    <span class="bench-task-id">${escapeHtml(task.id)}</span>
                    <span class="cat-badge ${escapeHtml(task.category)}">${escapeHtml(task.category)}</span>
                    <span class="bench-task-title">${escapeHtml(task.title)}</span>
                </div>
                <div class="bench-task-query" title="${escapeHtml(task.query)}">${escapeHtml(task.query)}</div>
            `;

            label.appendChild(checkbox);
            label.appendChild(body);
            benchTasksList.appendChild(label);
        });

        updateSelectedTasksBadge();
    }

    btnBenchSelectAll.addEventListener("click", () => {
        benchmarkTasks.forEach((t) => selectedTaskIds.add(t.id));
        renderBenchmarkTasks();
    });

    btnBenchClearAll.addEventListener("click", () => {
        selectedTaskIds.clear();
        renderBenchmarkTasks();
    });

    btnBenchReloadKbTasks.addEventListener("click", async () => {
        btnBenchReloadKbTasks.disabled = true;
        try {
            const kbStats = await loadKbStatus(true);
            await loadBenchmarkTasks(true);
            const kbInfo = kbStats
                ? `БЗ обновлена (${kbStats.files_count} файл., ${kbStats.chunks_count} чанков)`
                : "БЗ обновлена";
            appendBenchLog(`${kbInfo}; список задач перечитан (${benchmarkTasks.length} шт.).`, "success");
        } finally {
            btnBenchReloadKbTasks.disabled = false;
        }
    });

    // Блок 3: Настройки судьи и режима оценки
    function refreshJudgeModelSelect() {
        const backend = benchJudgeBackend.value;
        const prev = benchJudgeModel.value;
        const options = getModelOptionsForBackend(backend);
        const preferred = backend === "google" ? (prev || "gemma-4-31b-it") : prev;
        populateSelectWithOptions(benchJudgeModel, options, preferred);
    }

    benchJudgeBackend.addEventListener("change", refreshJudgeModelSelect);

    benchEvalMode.addEventListener("change", () => {
        const needsJudge = benchEvalMode.value !== "fact_recall";
        benchJudgeConfigRow.style.opacity = needsJudge ? "1" : "0.45";
        benchJudgeBackend.disabled = !needsJudge;
        benchJudgeModel.disabled = !needsJudge;
    });

    // Блок 2: Конструктор профилей сравнения
    function createDefaultBenchProfiles() {
        const defaultLocalModel = getAvailableLocalModelOptions()[0].value;
        benchProfiles = [
            {
                uid: profileSeq++,
                name: "Single-Agent Baseline (Local)",
                mode: "single",
                max_iterations: 0,
                memory_mode: "raw",
                backend: "local",
                model: defaultLocalModel,
            },
            {
                uid: profileSeq++,
                name: "Multi-Agent Curated (Local, 2 iter)",
                mode: "multi",
                max_iterations: 2,
                memory_mode: "curated",
                backend: "local",
                model: defaultLocalModel,
            },
        ];
    }

    function addNewBenchProfile() {
        const idx = benchProfiles.length + 1;
        benchProfiles.push({
            uid: profileSeq++,
            name: `Конфигурация #${idx} (Google API)`,
            mode: "multi",
            max_iterations: 0,
            memory_mode: "curated",
            backend: "google",
            model: "gemma-4-31b-it",
        });
        renderBenchmarkProfiles();
    }

    btnAddBenchProfile.addEventListener("click", addNewBenchProfile);

    function renderBenchmarkProfiles() {
        benchProfilesContainer.innerHTML = "";

        benchProfiles.forEach((profile, index) => {
            const card = document.createElement("div");
            card.className = "profile-row-card";

            const grid = document.createElement("div");
            grid.className = "profile-fields-grid";

            // 1. Название
            const nameGroup = document.createElement("div");
            nameGroup.className = "form-group";
            const nameLabel = document.createElement("label");
            nameLabel.textContent = "Название профиля";
            const nameInput = document.createElement("input");
            nameInput.type = "text";
            nameInput.value = profile.name;
            nameInput.addEventListener("input", () => {
                profile.name = nameInput.value;
            });
            nameGroup.append(nameLabel, nameInput);

            // 2. Режим (Single-Agent / Multi-Agent)
            const modeGroup = document.createElement("div");
            modeGroup.className = "form-group";
            const modeLabel = document.createElement("label");
            modeLabel.textContent = "Режим";
            const modeSelect = document.createElement("select");
            modeSelect.innerHTML = `
                <option value="single">Single-Agent</option>
                <option value="multi">Multi-Agent</option>
            `;
            modeSelect.value = profile.mode;
            modeGroup.append(modeLabel, modeSelect);

            // 3. max_iterations (0..5)
            const iterGroup = document.createElement("div");
            iterGroup.className = "form-group";
            const iterLabel = document.createElement("label");
            iterLabel.textContent = "max_iterations (0..5)";
            const iterSelect = document.createElement("select");
            for (let i = 0; i <= 5; i += 1) {
                const opt = document.createElement("option");
                opt.value = String(i);
                opt.textContent = String(i);
                iterSelect.appendChild(opt);
            }
            iterSelect.value = String(profile.max_iterations);
            iterSelect.disabled = profile.mode === "single";
            iterGroup.append(iterLabel, iterSelect);

            // 4. Режим памяти (curated / raw)
            const memGroup = document.createElement("div");
            memGroup.className = "form-group";
            const memLabel = document.createElement("label");
            memLabel.textContent = "Режим памяти";
            const memSelect = document.createElement("select");
            memSelect.innerHTML = `
                <option value="curated">Сжатая общая (curated)</option>
                <option value="raw">Сырой контекст (raw)</option>
            `;
            memSelect.value = profile.memory_mode;
            memSelect.disabled = profile.mode === "single";
            memSelect.addEventListener("change", () => {
                profile.memory_mode = memSelect.value;
            });
            memGroup.append(memLabel, memSelect);

            // 5. Бэкенд
            const backendGroup = document.createElement("div");
            backendGroup.className = "form-group";
            const backendLabel = document.createElement("label");
            backendLabel.textContent = "Бэкенд";
            const bSelect = document.createElement("select");
            bSelect.innerHTML = `
                <option value="local">Локальный (ускоритель NVIDIA)</option>
                <option value="google">Google AI Studio API</option>
            `;
            bSelect.value = profile.backend;
            backendGroup.append(backendLabel, bSelect);

            // 6. Модель
            const modelGroup = document.createElement("div");
            modelGroup.className = "form-group";
            const modelLabel = document.createElement("label");
            modelLabel.textContent = "Модель";
            const mSelect = document.createElement("select");
            const modelOpts = getModelOptionsForBackend(profile.backend);
            populateSelectWithOptions(
                mSelect,
                modelOpts,
                profile.backend === "google" ? (profile.model || "gemma-4-31b-it") : profile.model
            );
            profile.model = mSelect.value;
            mSelect.addEventListener("change", () => {
                profile.model = mSelect.value;
            });
            modelGroup.append(modelLabel, mSelect);

            // 7. Кнопка удаления
            const delWrap = document.createElement("div");
            delWrap.className = "profile-delete-wrap";
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn btn-danger-outline btn-sm";
            delBtn.textContent = "Удалить";
            delBtn.disabled = benchProfiles.length <= 1;
            delBtn.addEventListener("click", () => {
                if (benchProfiles.length <= 1) return;
                benchProfiles.splice(index, 1);
                renderBenchmarkProfiles();
            });
            delWrap.appendChild(delBtn);

            // Инфо-плашка для max_iterations == 0
            const zeroIterHint = document.createElement("div");
            zeroIterHint.className = "info-callout";
            zeroIterHint.textContent = ZERO_ITER_NOTICE_TEXT;
            zeroIterHint.classList.toggle("hidden", profile.max_iterations !== 0);

            // Обработчики динамических переключений внутри профиля
            modeSelect.addEventListener("change", () => {
                profile.mode = modeSelect.value;
                if (profile.mode === "single") {
                    profile.max_iterations = 0;
                    profile.memory_mode = "raw";
                    iterSelect.value = "0";
                    iterSelect.disabled = true;
                    memSelect.value = "raw";
                    memSelect.disabled = true;
                } else {
                    iterSelect.disabled = false;
                    memSelect.disabled = false;
                }
                zeroIterHint.classList.toggle("hidden", profile.max_iterations !== 0);
            });

            iterSelect.addEventListener("change", () => {
                profile.max_iterations = parseInt(iterSelect.value, 10);
                zeroIterHint.classList.toggle("hidden", profile.max_iterations !== 0);
            });

            bSelect.addEventListener("change", () => {
                profile.backend = bSelect.value;
                const opts = getModelOptionsForBackend(profile.backend);
                const preferred = profile.backend === "google" ? "gemma-4-31b-it" : opts[0].value;
                populateSelectWithOptions(mSelect, opts, preferred);
                profile.model = mSelect.value;
            });

            grid.append(
                nameGroup,
                modeGroup,
                iterGroup,
                memGroup,
                backendGroup,
                modelGroup,
                delWrap
            );
            card.append(grid, zeroIterHint);
            benchProfilesContainer.appendChild(card);
        });
    }

    // Блок 4: Журнал событий, прогрессбар, запуск/остановка и сводная таблица
    function appendBenchLog(message, level = "info") {
        const ts = new Date().toLocaleTimeString("ru-RU", { hour12: false });
        const line = document.createElement("div");
        line.className = `log-entry ${level}`;
        line.textContent = `[${ts}] ${message}`;
        benchEventLog.appendChild(line);
        benchEventLog.scrollTop = benchEventLog.scrollHeight;
    }

    function updateBenchProgress(completed, total, percent, detailText, barState = "") {
        benchProgressLabel.textContent = `Выполнено ${completed} из ${total} прогонов`;
        benchProgressPercent.textContent = `${percent}%`;
        benchProgressBar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
        benchProgressBar.className = "progress-fill";
        if (barState) {
            benchProgressBar.classList.add(barState);
        }
        if (detailText) {
            benchActiveDetail.textContent = detailText;
        }
    }

    function formatNullableNum(val, suffix = "", digits = 2) {
        if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
        return `${Number(val).toFixed(digits)}${suffix}`;
    }

    function renderBenchSummaryTable(resultsList, summaryList = null) {
        const profileNames = [];
        const seen = new Set();

        if (Array.isArray(summaryList) && summaryList.length > 0) {
            summaryList.forEach((row) => {
                if (!seen.has(row.profile_name)) {
                    seen.add(row.profile_name);
                    profileNames.push(row.profile_name);
                }
            });
        } else {
            benchProfiles.forEach((p) => {
                if (!seen.has(p.name)) {
                    seen.add(p.name);
                    profileNames.push(p.name);
                }
            });
        }

        if (profileNames.length === 0 || (resultsList.length === 0 && (!summaryList || summaryList.length === 0))) {
            benchSummaryTableBody.innerHTML =
                '<tr><td colspan="9" class="empty-row">Нет данных для отображения</td></tr>';
            return;
        }

        benchSummaryTableBody.innerHTML = "";

        profileNames.forEach((pName) => {
            const rows = resultsList.filter((r) => r.profile_name === pName);
            const okRows = rows.filter((r) => r.status === "completed");
            const summaryRow = Array.isArray(summaryList)
                ? summaryList.find((s) => s.profile_name === pName)
                : null;

            const totalRuns = summaryRow ? summaryRow.runs_total : rows.length;
            const okCount = summaryRow ? summaryRow.runs_completed : okRows.length;

            // Точные суммы LLM Calls и Tokens по собранным результатам
            let totalLlmCalls = 0;
            let totalTokens = 0;
            const latencies = [];
            const revisions = [];
            const recalls = [];
            const criticScores = [];
            const judgeScores = [];

            okRows.forEach((r) => {
                if (r.metrics) {
                    totalLlmCalls += Number(r.metrics.llm_calls_count || 0);
                    totalTokens += Number(r.metrics.total_tokens || 0);
                    if (r.metrics.wall_clock_time_s !== null && r.metrics.wall_clock_time_s !== undefined) {
                        latencies.push(Number(r.metrics.wall_clock_time_s));
                    }
                    if (r.metrics.revision_count !== null && r.metrics.revision_count !== undefined) {
                        revisions.push(Number(r.metrics.revision_count));
                    }
                    if (r.metrics.critic_score !== null && r.metrics.critic_score !== undefined) {
                        criticScores.push(Number(r.metrics.critic_score));
                    }
                }
                if (r.evaluation) {
                    if (r.evaluation.fact_recall !== null && r.evaluation.fact_recall !== undefined) {
                        recalls.push(Number(r.evaluation.fact_recall));
                    }
                    if (r.evaluation.judge_score !== null && r.evaluation.judge_score !== undefined) {
                        judgeScores.push(Number(r.evaluation.judge_score));
                    }
                }
            });

            if (okRows.length === 0 && summaryRow) {
                totalLlmCalls = summaryRow.avg_llm_calls ? Math.round(summaryRow.avg_llm_calls * okCount) : 0;
                totalTokens = summaryRow.avg_tokens ? Math.round(summaryRow.avg_tokens * okCount) : 0;
            }

            const avgArr = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null);
            const avgLat = summaryRow && summaryRow.avg_latency_s !== null ? summaryRow.avg_latency_s : avgArr(latencies);
            const avgRev = summaryRow && summaryRow.avg_revisions !== null ? summaryRow.avg_revisions : avgArr(revisions);
            const avgRecall = summaryRow && summaryRow.avg_fact_recall !== null ? summaryRow.avg_fact_recall : avgArr(recalls);
            const avgCritic = summaryRow && summaryRow.avg_critic_score !== null ? summaryRow.avg_critic_score : avgArr(criticScores);
            const avgJudge = summaryRow && summaryRow.avg_judge_score !== null ? summaryRow.avg_judge_score : avgArr(judgeScores);

            const recallStr = avgRecall !== null && avgRecall !== undefined
                ? `${(Number(avgRecall) * 100).toFixed(1)}%`
                : "—";

            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${escapeHtml(pName)}</strong></td>
                <td>${okCount} / ${totalRuns}</td>
                <td>${formatNullableNum(avgLat, " с", 2)}</td>
                <td>${okCount > 0 ? totalLlmCalls : "—"}</td>
                <td>${okCount > 0 ? totalTokens : "—"}</td>
                <td>${formatNullableNum(avgRev, "", 2)}</td>
                <td>${recallStr}</td>
                <td>${formatNullableNum(avgCritic, "/10", 2)}</td>
                <td>${formatNullableNum(avgJudge, "/10", 2)}</td>
            `;
            benchSummaryTableBody.appendChild(tr);
        });
    }

    function resolveSharedGoogleApiKey() {
        const k1 = (benchApiKey.value || "").trim();
        if (k1) return k1;
        const k2 = (directApiKey.value || "").trim();
        if (k2) return k2;
        const k3 = (fallbackApiKey.value || "").trim();
        if (k3) return k3;
        return null;
    }

    function setBenchmarkRunningUI(running) {
        isBenchmarkRunning = running;
        btnStartBenchmark.disabled = running;
        btnStopBenchmark.disabled = !running;
    }

    btnStartBenchmark.addEventListener("click", async () => {
        if (isBenchmarkRunning) return;

        const chosenTaskIds = benchmarkTasks
            .filter((t) => selectedTaskIds.has(t.id))
            .map((t) => t.id);

        if (chosenTaskIds.length === 0) {
            alert("Выберите хотя бы одну тестовую задачу для бенчмарка.");
            return;
        }
        if (benchProfiles.length === 0) {
            alert("Добавьте хотя бы одну конфигурацию профиля.");
            return;
        }

        const profileNamesSet = new Set();
        const sanitizedProfiles = [];
        for (let i = 0; i < benchProfiles.length; i += 1) {
            const p = benchProfiles[i];
            const cleanName = (p.name || "").trim() || `Профиль #${i + 1}`;
            if (profileNamesSet.has(cleanName)) {
                alert(`Названия профилей должны быть уникальными. Дубликат: "${cleanName}"`);
                return;
            }
            profileNamesSet.add(cleanName);
            sanitizedProfiles.push({
                name: cleanName,
                mode: p.mode,
                max_iterations: p.mode === "single" ? 0 : parseInt(p.max_iterations, 10),
                memory_mode: p.mode === "single" ? "raw" : p.memory_mode,
                backend: p.backend,
                model: p.model,
                use_fallback: false,
                temperature: parseFloat(temperatureInput.value) || 0.2,
                max_tokens: parseInt(maxTokensInput.value, 10) || 2048,
            });
        }

        const sharedKey = resolveSharedGoogleApiKey();
        const requestPayload = {
            task_ids: chosenTaskIds,
            profiles: sanitizedProfiles,
            eval_mode: benchEvalMode.value,
            judge_backend: benchJudgeBackend.value,
            judge_model: benchJudgeModel.value,
            api_key: sharedKey,
            judge_api_key: sharedKey,
            delay_sec: Math.max(0, parseFloat(benchDelaySec.value) || 0),
            max_retries: Math.max(0, parseInt(benchMaxRetries.value, 10) || 0),
            backoff_sec: Math.max(0.5, parseFloat(benchBackoffSec.value) || 2.0),
            save_full_traces: benchSaveFullTraces.checked,
        };

        // Сброс вывода перед новым запуском
        liveBenchmarkResults = [];
        benchEventLog.innerHTML = "";
        benchSavedFilesBanner.classList.add("hidden");
        benchSavedFilesBanner.className = "saved-files-banner hidden";
        benchSavedFilesBanner.innerHTML = "";
        benchSummaryTableBody.innerHTML =
            '<tr><td colspan="9" class="empty-row">Выполнение прогонов бенчмарка...</td></tr>';

        setBenchmarkRunningUI(true);
        benchStatusBadge.textContent = "Запуск...";
        updateBenchProgress(0, chosenTaskIds.length * sanitizedProfiles.length, 0, "Отправка конфигурации на сервер...");

        try {
            const resp = await fetch("/api/benchmark/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(requestPayload),
            });
            const data = await resp.json();
            if (!resp.ok) {
                throw new Error(data.detail || `HTTP ${resp.status}`);
            }

            benchStatusBadge.textContent = `Выполняется (${data.run_id})`;
            appendBenchLog(
                `Запущен бенчмарк ${data.run_id}: задач ${data.tasks_count} × профилей ${data.profiles_count} = ${data.total_runs} прогонов.`,
                "info"
            );
            connectBenchmarkStream(data.run_id);
        } catch (err) {
            appendBenchLog(`Ошибка старта бенчмарка: ${err.message}`, "error");
            benchStatusBadge.textContent = "Ошибка старта";
            setBenchmarkRunningUI(false);
        }
    });

    btnStopBenchmark.addEventListener("click", async () => {
        if (!isBenchmarkRunning) return;
        btnStopBenchmark.disabled = true;
        benchStatusBadge.textContent = "Остановка после текущей задачи...";
        appendBenchLog("Отправлен запрос мягкой остановки (Graceful Cancellation)...", "warning");
        try {
            const resp = await fetch("/api/benchmark/stop", { method: "POST" });
            const data = await resp.json();
            if (data.message) {
                appendBenchLog(data.message, "warning");
            }
        } catch (err) {
            appendBenchLog(`Ошибка отправки сигнала остановки: ${err.message}`, "error");
        }
    });

    function connectBenchmarkStream(runId) {
        if (activeBenchmarkEventSource) {
            activeBenchmarkEventSource.close();
            activeBenchmarkEventSource = null;
        }

        const url = `/api/benchmark/stream?run_id=${encodeURIComponent(runId)}`;
        const es = new EventSource(url);
        activeBenchmarkEventSource = es;

        es.onmessage = (event) => {
            if (!event.data) return;
            let pkt;
            try {
                pkt = JSON.parse(event.data);
            } catch (_) {
                return;
            }
            handleBenchmarkSsePacket(pkt);
        };

        es.onerror = () => {
            if (isBenchmarkRunning) {
                appendBenchLog("Потеряно SSE-соединение с потоком бенчмарка.", "error");
            }
            es.close();
            activeBenchmarkEventSource = null;
            setBenchmarkRunningUI(false);
        };
    }

    function handleBenchmarkSsePacket(pkt) {
        if (pkt.type === "benchmark_start") {
            updateBenchProgress(
                0,
                pkt.total_runs,
                0,
                `Инициализация: ${pkt.tasks_count} задач × ${pkt.profiles_count} профилей (eval_mode=${pkt.eval_mode})`
            );
        } else if (pkt.type === "benchmark_progress") {
            const phaseLabel =
                pkt.phase === "delay"
                    ? `Пауза между запусками после [${pkt.task_id} | ${pkt.profile_name}]`
                    : `Выполняется: [${pkt.task_id} / ${pkt.task_category}] «${pkt.task_title}» → профиль «${pkt.profile_name}»`;
            updateBenchProgress(pkt.completed_runs, pkt.total_runs, pkt.percent, phaseLabel);
        } else if (pkt.type === "benchmark_log") {
            const prefix = pkt.task_id && pkt.profile_name
                ? `[${pkt.task_id} | ${pkt.profile_name}] `
                : "";
            appendBenchLog(`${prefix}${pkt.message}`, pkt.level || "info");
        } else if (pkt.type === "benchmark_task_result") {
            const res = pkt.result;
            liveBenchmarkResults.push(res);
            updateBenchProgress(
                pkt.completed_runs,
                pkt.total_runs,
                pkt.percent,
                `Завершено: [${res.task_id}] → «${res.profile_name}» (${res.status})`
            );

            if (res.status === "completed") {
                const lat = res.metrics ? `${res.metrics.wall_clock_time_s}с` : "—";
                const recall = res.evaluation && res.evaluation.fact_recall !== null
                    ? `${(res.evaluation.fact_recall * 100).toFixed(0)}%`
                    : "—";
                const critic = res.metrics && res.metrics.critic_score !== null
                    ? `${res.metrics.critic_score}/10`
                    : "—";
                const judge = res.evaluation && res.evaluation.judge_score !== null
                    ? `${res.evaluation.judge_score}/10`
                    : "—";
                appendBenchLog(
                    `✓ [${res.task_id} | ${res.profile_name}] ${lat} | Recall: ${recall} | Critic: ${critic} | Judge: ${judge}`,
                    "success"
                );
            } else {
                appendBenchLog(
                    `✗ [${res.task_id} | ${res.profile_name}] Ошибка: ${res.error || "сбой"}`,
                    "error"
                );
            }

            renderBenchSummaryTable(liveBenchmarkResults, null);
        } else if (pkt.type === "benchmark_complete") {
            const isCancelled = pkt.status === "cancelled";
            const barState = isCancelled ? "cancelled" : "done";
            const statusTextLabel = isCancelled
                ? `Остановлен (частичные результаты сохранены)`
                : pkt.status === "error"
                    ? "Завершен с ошибкой"
                    : "Завершен успешно";

            benchStatusBadge.textContent = statusTextLabel;
            updateBenchProgress(
                pkt.completed_runs,
                pkt.total_runs,
                pkt.percent,
                `${statusTextLabel}. Run ID: ${pkt.run_id}`,
                barState
            );

            const finalResults = Array.isArray(pkt.results) ? pkt.results : liveBenchmarkResults;
            renderBenchSummaryTable(finalResults, pkt.summary || null);

            benchSavedFilesBanner.classList.remove("hidden", "cancelled");
            if (isCancelled) {
                benchSavedFilesBanner.classList.add("cancelled");
            }
            benchSavedFilesBanner.innerHTML = `
                <div><strong>${isCancelled ? "Частичные результаты бенчмарка сохранены на диск:" : "Результаты бенчмарка сохранены на диск:"}</strong></div>
                <div>JSON: ${escapeHtml(pkt.json_path || "—")}</div>
                <div>CSV:  ${escapeHtml(pkt.csv_path || "—")}</div>
            `;

            appendBenchLog(
                `${statusTextLabel}. Сохранено: ${pkt.json_path} и ${pkt.csv_path}`,
                isCancelled ? "warning" : "success"
            );

            if (activeBenchmarkEventSource) {
                activeBenchmarkEventSource.close();
                activeBenchmarkEventSource = null;
            }
            setBenchmarkRunningUI(false);
        } else if (pkt.type === "benchmark_idle") {
            if (activeBenchmarkEventSource) {
                activeBenchmarkEventSource.close();
                activeBenchmarkEventSource = null;
            }
            setBenchmarkRunningUI(false);
        }
    }

    // =========================================================================
    // Первичная инициализация приложения
    // =========================================================================
    updateSingleZeroIterHint();
    createDefaultBenchProfiles();
    refreshJudgeModelSelect();
    renderBenchmarkProfiles();
    loadKbStatus(false);
    loadModels(false);
    loadBenchmarkTasks(false);
    pollServerStatus();
    setInterval(pollServerStatus, 3000);
});