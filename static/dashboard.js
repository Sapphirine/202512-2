// dashboard.js
// 单个 UP 仪表盘

// ========= 多语言配置 =========
let currentLang = localStorage.getItem("lang") || "zh";

const MESSAGES = {
    zh: {
        back: "返回",
        backToHome: "返回首页",
        cancel: "终止分析",
        loading: "正在分析，请稍候…",
        analysisCanceled: "分析已终止。",
        analysisFailed: "分析失败，请稍后重试。",
        noVideoTip: "该 UP 当前没有可用视频数据，无法计算商业价值。",
        noSuggestion: "暂无具体建议",
        prescriptionFailedPrefix: "获取处方失败：",
        noUidTip: "当前页面缺少 UID，无法加载仪表盘。",

        currentUp: "当前UP",
        goodMedian: "优质UP 中位数",
        goodMin: "优质UP 最小值",

        basicInfoTitle: "UP 基本信息",
        modelSectionTitle: "模型判断",
        scoreSectionTitle: "商业价值评分（综合）",
        aiExplainTitle: "商业价值解释（AI 诊断）",
        suggestionsTitle: "提升建议",
        suggestionsSummaryTitle: "总结结论",

        // 左侧 labels
        uidLabel: "UID：",
        upNameLabel: "UP主：",
        followersLabel: "粉丝数：",
        bizClassLabel: "商业分类：",
        confidenceLabel: "置信度：",
        scoreRangeLabel: "评分区间：",
        modelConfidenceLabel: "模型置信度：",
        shapContributionLabel: "行为贡献（SHAP）：",

        langToggleLabel: "中 / EN",
    },
    en: {
        back: "Back",
        backToHome: "Back to Home",
        cancel: "Cancel",
        loading: "Analyzing, please wait…",
        analysisCanceled: "Analysis was canceled.",
        analysisFailed: "Analysis failed. Please try again later.",
        noVideoTip: "This creator currently has no valid videos, so we cannot compute the business value.",
        noSuggestion: "No specific suggestions for now.",
        prescriptionFailedPrefix: "Failed to get prescription: ",
        noUidTip: "UID is missing, dashboard cannot be loaded.",

        currentUp: "Current UP",
        goodMedian: "Good creators median",
        goodMin: "Good creators minimum",

        basicInfoTitle: "Basic Info",
        modelSectionTitle: "Model Decision",
        scoreSectionTitle: "Business Value Score",
        aiExplainTitle: "AI Explanation",
        suggestionsTitle: "Suggestions",
        suggestionsSummaryTitle: "Summary",

        uidLabel: "UID:",
        upNameLabel: "Creator:",
        followersLabel: "Followers:",
        bizClassLabel: "Business class:",
        confidenceLabel: "Confidence:",
        scoreRangeLabel: "Score range:",
        modelConfidenceLabel: "Model confidence:",
        shapContributionLabel: "Behavior contribution (SHAP):",

        langToggleLabel: "中 / EN",
    },
};

function t(key) {
    const table = MESSAGES[currentLang] || MESSAGES.zh;
    return table[key] || key;
}

function applyI18n() {
    document.querySelectorAll("[data-i18n]").forEach((el) => {
        const key = el.getAttribute("data-i18n");
        if (!key) return;
        el.textContent = t(key);
    });
}

// 更新已有图表的 legend 文案（中英文切换时调用）
function updateChartLegends() {
    if (!window.Chart || !Chart.instances) return;

    const instances = Chart.instances;

    // Chart.js v3/v4: Map，有 forEach
    if (typeof instances.forEach === "function") {
        instances.forEach((chart) => {
            if (!chart || !chart.data || !chart.data.datasets) return;
            const ds = chart.data.datasets;
            if (ds[0]) ds[0].label = t("currentUp");
            if (ds[1]) ds[1].label = t("goodMedian");
            if (ds[2]) ds[2].label = t("goodMin");
            chart.update();
        });
    } else {
        // Chart.js v2: 普通对象
        Object.values(instances).forEach((chart) => {
            if (!chart || !chart.data || !chart.data.datasets) return;
            const ds = chart.data.datasets;
            if (ds[0]) ds[0].label = t("currentUp");
            if (ds[1]) ds[1].label = t("goodMedian");
            if (ds[2]) ds[2].label = t("goodMin");
            chart.update();
        });
    }
}

// ========= Loading & 终止 =========
let currentController = null;

function setLoading(show) {
    const overlay = document.getElementById("loading-overlay");
    if (!overlay) return;
    overlay.style.display = show ? "flex" : "none";

    if (show) {
        setProgress(5);
        const text = document.getElementById("loading-text");
        if (text) text.textContent = t("loading");
    }
}

function setProgress(pct) {
    const bar = document.getElementById("loading-progress");
    if (!bar) return;
    bar.style.width = pct + "%";
}

function showGlobalMessage(msg) {
    const box = document.getElementById("global-message");
    if (!box) {
        alert(msg);
        return;
    }
    box.textContent = msg;
    box.style.display = "block";
}

function hideGlobalMessage() {
    const box = document.getElementById("global-message");
    if (!box) return;
    box.style.display = "none";
    box.textContent = "";
}

// ========= 特征分组 =========
const FEATURE_GROUPS = {
    interaction_primary: ["avg_comment_scraped", "avg_danmaku"],
    play_stats: ["avg_play", "med_play"],
    interaction_behavior: ["danmaku_missing_rate", "comment_repetition", "upload_freq"],
    video_length: ["avg_length", "std_length"],
};

// ========= Dashboard 主流程 =========
async function loadDashboard() {
    // UID 从模板注入或 URL 获取
    const urlParams = new URLSearchParams(window.location.search);
    const uidFromQuery = urlParams.get("uid");
    const uid = (typeof UID_FROM_SERVER !== "undefined" && UID_FROM_SERVER) || uidFromQuery;

    if (!uid) {
        console.error("No UID provided");
        showGlobalMessage(t("noUidTip"));
        return;
    }

    // 开始一次新分析前，清掉上一次全局提示
    hideGlobalMessage();

    // 取消前一次请求
    if (currentController) {
        currentController.abort();
    }
    const controller = new AbortController();
    currentController = controller;

    setLoading(true);
    setProgress(10);

    try {
        // 1. 并发拉预测 & 统计
        const [predResp, statsResp] = await Promise.all([
            fetch(`/api/predict/${uid}?lang=${currentLang}`, { signal: controller.signal }),
            fetch("/api/stats/good", { signal: controller.signal }),
        ]);

        setProgress(50);

        // 处理预测接口 HTTP 层错误
        if (!predResp.ok) {
            console.error("Predict API error:", predResp.status);

            let msg = "";
            try {
                const errData = await predResp.json();
                msg = errData && errData.message ? String(errData.message) : "";
            } catch (e) {
                // body 不是 json 就忽略
            }

            if (msg.includes("未获取到任何视频") || msg.toLowerCase().includes("no video")) {
                showGlobalMessage(t("noVideoTip"));   // 业务提示：没作品
            } else {
                showGlobalMessage(t("analysisFailed")); // 真错误
            }
            return;
        }

        if (!statsResp.ok) {
            console.error("Stats API error:", statsResp.status);
            showGlobalMessage(t("analysisFailed"));
            return;
        }

        const pred = await predResp.json();
        const stats = await statsResp.json();

        // 后端返回 success=false 的情况
        if (!pred.success) {
            handlePredictError(pred);
            return;
        }

        // 2. 渲染基本信息 + 图表
        fillInfoPanel(pred);
        drawAllCharts(pred, stats);

        setProgress(75);

        // 3. 调用处方 API（带语言参数）
        try {
            const presResp = await fetch(`/api/prescription/${uid}?lang=${currentLang}`, {
                signal: controller.signal,
            });
            if (presResp.ok) {
                const pres = await presResp.json();
                if (pres.success) {
                    fillExplanation(pres);
                } else {
                    console.warn("Prescription API returned error:", pres.message);
                    showPrescriptionError(pres.message);
                }
            } else {
                console.warn("Prescription API error:", presResp.status);
                showPrescriptionError(`HTTP ${presResp.status}`);
            }
        } catch (error) {
            if (error.name === "AbortError") {
                console.warn("Prescription fetch aborted");
            } else {
                console.error("获取处方时出错:", error);
                showPrescriptionError(error.message);
            }
        }

        setProgress(100);
    } catch (error) {
        if (error.name === "AbortError") {
            console.warn("Dashboard loading aborted");
            showGlobalMessage(t("analysisCanceled"));
        } else {
            console.error("loadDashboard error:", error);
            showGlobalMessage(t("analysisFailed"));
        }
    } finally {
        setLoading(false);
        currentController = null;
    }
}

// ========= 错误处理（无作品等） =========
function handlePredictError(pred) {
    const msg = pred && pred.message ? String(pred.message) : "";
    if (msg.includes("未获取到任何视频") || msg.toLowerCase().includes("no video")) {
        showGlobalMessage(t("noVideoTip"));
    } else {
        showGlobalMessage(msg || t("analysisFailed"));
    }
}

// ========= UI 填充 =========
function fillInfoPanel(pred) {
    const p = pred.prediction;

    document.getElementById("up_name").innerText = pred.up_name || "-";
    document.getElementById("followers").innerText = pred.followers ?? "-";

    // 商业分类：根据语言映射
    let labelText = p.label_name || "-";
    if (currentLang === "en") {
        if (labelText.includes("高商业价值")) {
            labelText = "High business value";
        } else if (labelText.includes("低商业价值")) {
            labelText = "Low business value";
        }
    }
    document.getElementById("label_name").innerText = labelText;

    document.getElementById("confidence").innerText = p.confidence.toFixed(3);
    document.getElementById("value_score").innerText = p.value_score.toFixed(1);
    document.getElementById("score_bucket").innerText = p.score_bucket;

    const percentileSpan = document.getElementById("score_percentile_text");
    if (percentileSpan) {
        const percentText = `${p.score_percentile.toFixed(1)}%`;
        if (currentLang === "en") {
            percentileSpan.innerText = ` (${percentText})`;
        } else {
            percentileSpan.innerText = `（${percentText}）`;
        }
    }

    const confSpan = document.getElementById("score_confidence_text");
    if (confSpan) {
        confSpan.innerText = `${(p.confidence * 100).toFixed(1)}%`;
    }

    const shapSpan = document.getElementById("score_shap_text");
    if (shapSpan && typeof p.shap_norm === "number") {
        shapSpan.innerText = `${(p.shap_norm * 100).toFixed(1)}%`;
    }
}

// ========= 建议翻译（把后端中文模板翻成英文） =========
function translateSuggestionToEn(s) {
    if (currentLang !== "en" || !s) return s;

    // 提取特征名和贡献值
    const featMatch = s.match(/【(.+?)】/);
    const feat = featMatch ? featMatch[1] : "";
    const numMatch = s.match(/([-+]?\d+\.\d+)/);
    const contrib = numMatch ? numMatch[1] : "";

    if (s.includes("对商业价值造成负向影响")) {
        return `[${feat}] has a negative impact on business value (contribution ${contrib}). Please prioritize improving this metric.`;
    }
    if (s.includes("当前表现较好")) {
        return `[${feat}] is currently performing well (contribution ${contrib}). Keep up this strength.`;
    }
    if (s.includes("影响较弱")) {
        return `[${feat}] has only a weak impact on business value (contribution ${contrib}). You can adjust it flexibly according to your strategy.`;
    }

    // 兜底：不认识的文案直接原样返回
    return s;
}

function fillExplanation(pres) {
    console.log("[DEBUG] 处方API返回的数据:", pres);

    if (!pres || !pres.success) {
        console.warn("No prescription data:", pres);
        return;
    }

    const contributionList = document.getElementById("contribution-list");
    const suggestionList = document.getElementById("suggestion-list");
    const summaryEl = document.getElementById("suggestion-summary");

    if (contributionList) contributionList.innerHTML = "";
    if (suggestionList) suggestionList.innerHTML = "";
    if (summaryEl) summaryEl.innerHTML = "";

    // 贡献值列表
    if (contributionList && pres.contributions) {
        Object.entries(pres.contributions).forEach(([feat, value]) => {
            const li = document.createElement("li");
            li.innerHTML = `<b>${feat}</b>: ${value.toFixed(3)}`;
            li.style.color = value >= 0 ? "green" : "red";
            contributionList.appendChild(li);
        });
    }

    // 建议列表
    if (suggestionList) {
        if (pres.suggestions && pres.suggestions.length > 0) {
            pres.suggestions.forEach((s) => {
                const li = document.createElement("li");
                // EN 模式下翻译成英文句子
                li.textContent = translateSuggestionToEn(s);
                suggestionList.appendChild(li);
            });
        } else {
            const li = document.createElement("li");
            li.textContent = t("noSuggestion");
            suggestionList.appendChild(li);
        }
    }

    // DeepSeek 整理的总结（后端返回 llm_summary）
    if (summaryEl) {
        if (pres.llm_summary) {
            summaryEl.textContent = pres.llm_summary;
            summaryEl.style.display = "block";
        } else {
            summaryEl.style.display = "none";
        }
    }
}

function showPrescriptionError(message) {
    const suggestionList = document.getElementById("suggestion-list");
    if (suggestionList) {
        suggestionList.innerHTML = "";
        const li = document.createElement("li");
        li.textContent = t("prescriptionFailedPrefix") + message;
        li.style.color = "orange";
        suggestionList.appendChild(li);
    }
}

// ========= 图表 =========
function drawAllCharts(pred, stats) {
    const feats = pred.features;
    const med = stats.median || {};
    const min = stats.min || {};

    drawGroupChart(
        "chart_interaction_primary",
        FEATURE_GROUPS.interaction_primary,
        feats,
        med,
        min
    );

    drawGroupChart(
        "chart_play_stats",
        FEATURE_GROUPS.play_stats,
        feats,
        med,
        min
    );

    drawGroupChart(
        "chart_interaction_behavior",
        FEATURE_GROUPS.interaction_behavior,
        feats,
        med,
        min
    );

    drawGroupChart(
        "chart_video_length",
        FEATURE_GROUPS.video_length,
        feats,
        med,
        min
    );
}

function drawGroupChart(canvasId, cols, featValues, medianValues, minValues) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) {
        console.warn("Canvas not found:", canvasId);
        return;
    }
    const ctx = canvas.getContext("2d");

    const labels = cols;
    const upVals = cols.map((c) => featValues[c]);
    const medVals = cols.map((c) => medianValues[c]);
    const minVals = cols.map((c) => minValues[c]);

    new Chart(ctx, {
    type: "bar",
    data: {
        labels,
        datasets: [
            {
                label: t("currentUp"),
                data: upVals,
                backgroundColor: "rgba(54,162,235,0.7)",
            },
            {
                label: t("goodMedian"),
                data: medVals,
                backgroundColor: "rgba(255,159,64,0.7)",
            },
            {
                label: t("goodMin"),
                data: minVals,
                backgroundColor: "rgba(75,192,192,0.7)",
            },
        ],
    },
    options: {
        responsive: false,          //
        maintainAspectRatio: false, //
        scales: {
            x: {
                ticks: {
                    maxRotation: 0,
                    minRotation: 0,
                },
            },
            y: {
                beginAtZero: true,
            },
        },
    },
});
}

// ========= 初始化（返回按钮 / 语言切换 / 终止按钮） =========
function initDashboard() {
    // 语言应用
    applyI18n();

    // 返回按钮
    const backBtn = document.getElementById("btn-back");
    if (backBtn) {
        backBtn.addEventListener("click", () => {
            if (window.history.length > 1) {
                window.history.back();
            } else {
                window.location.href = "/";
            }
        });
    }

    // 语言切换按钮（不重新跑分析，只改文案 + 图表 legend）
    const langBtn = document.getElementById("btn-lang-toggle");
    if (langBtn) {
        langBtn.textContent = t("langToggleLabel");
        langBtn.addEventListener("click", () => {
            currentLang = currentLang === "zh" ? "en" : "zh";
            localStorage.setItem("lang", currentLang);

            // 更新带 data-i18n 的文本
            applyI18n();
            // 更新图表 legend 文案
            updateChartLegends();
            // 更新“评分区间”括号样式等
            const scoreData = window.__lastPredData;
            if (scoreData) {
                fillInfoPanel(scoreData);
            }
        });
    }

    // 终止按钮
    const cancelBtn = document.getElementById("btn-cancel");
    if (cancelBtn) {
        cancelBtn.addEventListener("click", () => {
            if (currentController) {
                currentController.abort();
            }
        });
    }

    // 实际加载
    loadDashboard();
}

document.addEventListener("DOMContentLoaded", initDashboard);