# app.py
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import numpy as np
from treeinterpreter import treeinterpreter as ti
from sklearn.pipeline import Pipeline
from analysis import FEATURE_COLS

import requests
import time
import re
import hashlib
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
import jieba
from typing import Dict, Any, List, Optional, Tuple

import os


BILI_COOKIE = {
    "SESSDATA": "",
    "bili_jct": "",
    "buvid3": "",
}

BILI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15.7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
    "Accept": "application/json, text/plain, */*",
}

VIDEOS_PER_UP = 20
MAX_COMMENTS_PER_VIDEO = 100

# ---- WBI ----
_WBI_KEYS: Dict[str, Optional[str]] = {"img_key": None, "sub_key": None}
_WBI_KEYS_TS: float = 0.0
_MIXIN_KEY_ENC_TAB = [
    46,47,18,2,53,8,23,32,15,50,10,31,58,3,45,35,27,43,5,49,33,9,42,19,29,28,
    14,39,12,38,41,13,37,48,7,16,24,55,40,61,26,17,0,1,60,51,30,4,22,25,54,21,
    56,59,6,36,34,11,52,20,57,44
]


def _mixin_key(img_key: str, sub_key: str) -> str:
    s = img_key + sub_key
    return ''.join([s[i] for i in _MIXIN_KEY_ENC_TAB])[:32]


def _refresh_wbi_keys_sync(force: bool = False) -> None:
    global _WBI_KEYS, _WBI_KEYS_TS
    now = time.time()
    if (not force) and _WBI_KEYS["img_key"] and (now - _WBI_KEYS_TS) < 600:
        return

    resp = requests.get(
        "https://api.bilibili.com/x/web-interface/nav",
        params={"fnval": 976},
        headers=BILI_HEADERS,
        cookies=BILI_COOKIE,
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    d = (data or {}).get("data") or {}

    img_url = ((d.get("wbi_img") or {}).get("img_url")) or ""
    sub_url = ((d.get("wbi_img") or {}).get("sub_url")) or ""

    def _key_from(url: str) -> str:
        m = re.search(r'/([^/]+)\.(?:png|jpg)$', url)
        return m.group(1) if m else ""

    _WBI_KEYS["img_key"] = _key_from(img_url)
    _WBI_KEYS["sub_key"] = _key_from(sub_url)
    _WBI_KEYS_TS = now

    print(f"[WBI] img_key={_WBI_KEYS['img_key']}, sub_key={_WBI_KEYS['sub_key']}")

    if not (_WBI_KEYS["img_key"] and _WBI_KEYS["sub_key"]):
        raise RuntimeError("Failed to obtain WBI keys from nav API")


def _wbi_sign(params: Dict[str, Any]) -> Dict[str, Any]:
    filt: Dict[str, Any] = {}
    for k, v in params.items():
        v = re.sub(r"[!'\(\)*]", "", str(v))
        filt[k] = v

    filt["wts"] = str(int(time.time()))
    items = sorted(filt.items())
    query = '&'.join([f"{k}={v}" for k, v in items])

    mixin = _mixin_key(_WBI_KEYS["img_key"], _WBI_KEYS["sub_key"])
    filt["w_rid"] = hashlib.md5((query + mixin).encode("utf-8")).hexdigest()
    return filt


def _bili_get_json(url: str, params: Dict[str, Any], log_ctx: str = "") -> Dict[str, Any]:
    resp = requests.get(
        url,
        params=params,
        headers=BILI_HEADERS,
        cookies=BILI_COOKIE,
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    code = data.get("code", 0)
    if code != 0:
        print(f"[warn] bili api code={code}, msg={data.get('message')}, ctx={log_ctx}")
    return data


app = Flask(__name__)


CSV_PATH = "database/upfile_data_labeled_10.csv"
MODEL_PATH = "classifier/up_classifier_10dim.pkl"


df: pd.DataFrame | None = None
clf = None
SHAP_MIN: float = 0.0
SHAP_MAX: float = 1.0

def bucket_from_percentile(p: float) -> str:
    if p >= 80:
        return "Top 20%"
    elif p <= 20:
        return "Bottom 20%"
    return "Middle 60%"


def get_model_and_X_for_ti(clf, X_raw: np.ndarray):
    if isinstance(clf, Pipeline):
        if len(clf.steps) > 1:
            preproc = clf[:-1]
            model = clf.steps[-1][1]
            X_for_ti = preproc.transform(X_raw)
        else:
            model = clf.steps[-1][1]
            X_for_ti = X_raw
    else:
        model = clf
        X_for_ti = X_raw
    return model, X_for_ti


def recompute_scores():
    global df, SHAP_MIN, SHAP_MAX, clf
    if df is None or clf is None:
        raise RuntimeError("df 或 clf 尚未初始化")

    X_all = df[FEATURE_COLS].values
    proba_all = clf.predict_proba(X_all)
    pred_labels_all = clf.predict(X_all)

    df["model_prob_high"] = proba_all[:, 1]
    df["model_pred_label"] = pred_labels_all

    df["confidence"] = np.where(
        df["model_pred_label"] == 1,
        df["model_prob_high"],
        1.0 - df["model_prob_high"]
    )

    model_for_ti, X_for_ti = get_model_and_X_for_ti(clf, X_all)
    prediction_all, bias_all, contrib_all = ti.predict(model_for_ti, X_for_ti)

    if contrib_all.ndim == 3:
        class_idx = 1 if contrib_all.shape[2] > 1 else 0
        contrib_class = contrib_all[:, :, class_idx]
    elif contrib_all.ndim == 2:
        contrib_class = contrib_all
    else:
        raise ValueError(f"Unexpected contrib_all ndim: {contrib_all.ndim}")

    shap_sums = contrib_class.sum(axis=1)
    SHAP_MIN = float(shap_sums.min())
    SHAP_MAX = float(shap_sums.max())
    df["shap_sum"] = shap_sums

    if SHAP_MAX > SHAP_MIN:
        df["shap_norm"] = (df["shap_sum"] - SHAP_MIN) / (SHAP_MAX - SHAP_MIN)
    else:
        df["shap_norm"] = 0.5

    df["shap_norm"] = df["shap_norm"].clip(0.0, 1.0)

    df["value_score"] = 100.0 * (0.5 * df["confidence"] + 0.5 * df["shap_norm"])
    df["score_percentile"] = df["value_score"].rank(pct=True) * 100.0
    df["score_bucket"] = df["score_percentile"].apply(bucket_from_percentile)


def _fetch_up_profile(uid: int) -> Dict[str, Any]:
    _refresh_wbi_keys_sync()
    signed = _wbi_sign({"mid": uid})
    data = _bili_get_json(
        "https://api.bilibili.com/x/space/wbi/acc/info",
        params=signed,
        log_ctx=f"[up info uid={uid}]"
    )
    if data.get("code") != 0:
        return {}
    return (data or {}).get("data") or {}


def _fetch_relation_stat(uid: int) -> Dict[str, Any]:
    data = _bili_get_json(
        "https://api.bilibili.com/x/relation/stat",
        params={"vmid": uid},
        log_ctx=f"[relation stat uid={uid}]"
    )
    if data.get("code") != 0:
        return {}
    return (data or {}).get("data") or {}


def _fetch_user_videos(uid: int, limit: int = 20) -> List[Dict[str, Any]]:
    print(f"[CRAWL] fetching videos for uid={uid}, limit={limit} ...")
    _refresh_wbi_keys_sync()
    results: List[Dict[str, Any]] = []
    pn = 1
    ps = min(20, limit)

    while len(results) < limit:
        signed = _wbi_sign({"mid": uid, "pn": pn, "ps": ps, "order": "pubdate"})
        data = _bili_get_json(
            "https://api.bilibili.com/x/space/wbi/arc/search",
            params=signed,
            log_ctx=f"[wbi arc uid={uid} pn={pn}]"
        )
        if data.get("code") != 0:
            break

        vlist = (((data or {}).get("data") or {}).get("list") or {}).get("vlist") or []
        if not vlist:
            break

        for v in vlist:
            results.append({
                "uid": uid,
                "aid": v.get("aid"),
                "bvid": v.get("bvid"),
                "title": v.get("title"),
                "description": v.get("description", ""),
                "length": v.get("length"),
                "created": v.get("created"),
                "play": v.get("play"),
                "comment": v.get("comment"),
                "favorites": v.get("favorites"),
                "author": v.get("author"),
                "mid": v.get("mid"),
                "review": v.get("review"),
                "subtitle": v.get("subtitle"),
                "video_review": v.get("video_review"),
                "publication_date": v.get("created"),
                "raw": v,
            })
            if len(results) >= limit:
                break

        pn += 1
        time.sleep(0.8)

    print(f"[CRAWL] videos done uid={uid}, got={len(results)}")
    return results


def _parse_length_to_seconds(length_str: Optional[str]) -> Optional[float]:
    if not length_str:
        return None
    try:
        parts = [int(x) for x in length_str.split(":")]
    except Exception:
        return None
    if len(parts) == 2:
        m, s = parts
        return m * 60 + s
    elif len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    return None


def _fetch_comments_for_video(aid: int, max_comments: int = MAX_COMMENTS_PER_VIDEO) -> List[str]:
    texts: List[str] = []
    if not aid:
        print(f"[CRAWL] skip comments: no aid")
        return texts

    print(f"[CRAWL] fetching comments for aid={aid} ...")
    ps = 20
    pn = 1
    loaded = 0

    while loaded < max_comments:
        data = _bili_get_json(
            "https://api.bilibili.com/x/v2/reply",
            params={"type": 1, "oid": aid, "sort": 2, "pn": pn, "ps": ps},
            log_ctx=f"[reply top oid={aid} pn={pn}]"
        )
        if data.get("code") != 0:
            print(f"[CRAWL] comments api non-zero code={data.get('code')} aid={aid}")
            break

        top = (((data or {}).get("data") or {}).get("replies")) or []
        if not top:
            print(f"[CRAWL] comments no more replies, aid={aid}, pn={pn}")
            break

        for r in top:
            content = (r.get("content") or {}).get("message") or ""
            if isinstance(content, str):
                content = content.strip()
            else:
                content = ""
            if not content:
                continue
            texts.append(content)
            loaded += 1
            if loaded >= max_comments:
                break
        pn += 1
        time.sleep(0.5)

    print(f"[CRAWL] comments done aid={aid}, got={len(texts)}")
    return texts


def _fetch_danmaku_first_page(bvid: str) -> List[str]:
    """
    拉首 P 的【全部】弹幕（不设上限），如果 412 / 4xx / 5xx 或 XML 错误会直接抛异常。
    """
    if not bvid:
        print("[CRAWL] skip danmaku: empty bvid")
        return []

    print(f"[CRAWL] fetching danmaku for bvid={bvid} ...")

    data = _bili_get_json(
        "https://api.bilibili.com/x/web-interface/view",
        params={"bvid": bvid},
        log_ctx=f"[view bvid={bvid}]"
    )
    if data.get("code") != 0:
        raise RuntimeError(
            f"view api non-zero code={data.get('code')} msg={data.get('message')} bvid={bvid}"
        )

    info = (data or {}).get("data") or {}
    pages = info.get("pages") or []
    if not pages:
        raise RuntimeError(f"no pages for bvid={bvid}")

    cid = pages[0].get("cid")
    if not cid:
        raise RuntimeError(f"no cid for bvid={bvid}")
    
    headers = dict(BILI_HEADERS)
    headers["Referer"] = f"https://www.bilibili.com/video/{bvid}"

    resp = requests.get(
        "https://api.bilibili.com/x/v1/dm/list.so",
        params={"oid": cid},
        headers=BILI_HEADERS,
        cookies=BILI_COOKIE,
        timeout=60,
    )
    resp.raise_for_status()
    xml_text = resp.text

    root = ET.fromstring(xml_text)
    texts: List[str] = []
    for d in root.findall(".//d"):
        t = (d.text or "").strip()
        if t:
            texts.append(t)

    print(f"[CRAWL] danmaku done bvid={bvid}, got={len(texts)}")
    return texts


_ = jieba.lcut("初始化一下分词器")


def compute_repetition_ratio(texts: List[str], top_k: int = 30, max_tokens: int = 50000) -> float:
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        return 0.0

    tokens: List[str] = []
    for t in texts:
        toks = jieba.lcut(t)
        tokens.extend(toks)
        if len(tokens) >= max_tokens:
            break

    if not tokens:
        return 0.0

    total = len(tokens)
    counter = Counter(tokens)
    most_common = counter.most_common(top_k)
    top_sum = sum(c for _, c in most_common)
    return float(top_sum) / float(total) if total > 0 else 0.0


FEATURE_KEYS_FOR_CRAWL = [
    "uid",
    "up_name",
    "followers",
    "label_binary",
    "avg_comment_scraped",
    "avg_danmaku",
    "avg_length",
    "avg_play",
    "comment_repetition",
    "danmaku_missing_rate",
    "med_danmaku",
    "med_play",
    "std_length",
    "upload_freq",
]


def fetch_features_for_uid(uid: int) -> dict:
    print(f"[CRAWL] === start fetch_features_for_uid uid={uid} ===")

    up_info = _fetch_up_profile(uid)
    rel = _fetch_relation_stat(uid)
    print(f"[CRAWL] up_info name={up_info.get('name')} followers={rel.get('follower') if rel else None}")

    up_name = up_info.get("name") or ""
    followers = None
    if rel and isinstance(rel, dict):
        followers = rel.get("follower")
    if followers is None:
        followers = up_info.get("follower")
    if followers is None:
        followers = 0

    videos = _fetch_user_videos(uid, limit=VIDEOS_PER_UP)
    print(f"[CRAWL] fetched {len(videos)} videos for uid={uid}")
    if not videos:
        raise RuntimeError(f"该 UID ({uid}) 未获取到任何视频，无法计算特征")

    length_secs: List[float] = []
    play_counts: List[float] = []
    comment_counts: List[float] = []
    danmaku_counts: List[float] = []
    created_ts: List[int] = []
    all_comment_texts: List[str] = []

    for v in videos:
        aid = v.get("aid")
        bvid = v.get("bvid")

        ls = _parse_length_to_seconds(v.get("length"))
        if ls is not None:
            length_secs.append(ls)

        play = v.get("play")
        try:
            play = float(play) if play is not None else 0.0
        except Exception:
            play = 0.0
        play_counts.append(play)

        ts = v.get("created")
        if isinstance(ts, (int, float)):
            created_ts.append(int(ts))

        c_texts = _fetch_comments_for_video(aid, max_comments=MAX_COMMENTS_PER_VIDEO)
        all_comment_texts.extend(c_texts)
        comment_counts.append(float(len(c_texts)))

        dm_texts = _fetch_danmaku_first_page(bvid)
        time.sleep(1)
        danmaku_counts.append(float(len(dm_texts)))

    def _safe_mean(lst: List[float]) -> float:
        return float(statistics.mean(lst)) if lst else 0.0

    def _safe_median(lst: List[float]) -> float:
        return float(statistics.median(lst)) if lst else 0.0

    def _safe_stdev(lst: List[float]) -> float:
        return float(statistics.pstdev(lst)) if len(lst) > 1 else 0.0

    avg_length = _safe_mean(length_secs)
    std_length = _safe_stdev(length_secs)

    avg_play = _safe_mean(play_counts)
    med_play = _safe_median(play_counts)

    avg_comment_scraped = _safe_mean(comment_counts)

    avg_danmaku = _safe_mean(danmaku_counts)
    med_danmaku = _safe_median(danmaku_counts)

    if danmaku_counts:
        miss_dm = sum(1 for x in danmaku_counts if x == 0.0)
        danmaku_missing_rate = miss_dm / float(len(danmaku_counts))
    else:
        danmaku_missing_rate = 0.0

    if created_ts:
        t_min = min(created_ts)
        t_max = max(created_ts)
        days = max(1.0, (t_max - t_min) / 86400.0)
        upload_freq = len(created_ts) / days
    else:
        upload_freq = 0.0

    comment_repetition = compute_repetition_ratio(all_comment_texts, top_k=30, max_tokens=50000)

    label_binary = -1

    print(f"[CRAWL] lengths={len(length_secs)}, plays={len(play_counts)}, cmt={len(comment_counts)}, dm={len(danmaku_counts)}")
    print(f"[CRAWL] comment_repetition={comment_repetition}, upload_freq={upload_freq:.4f}")
    print(f"[CRAWL] === end fetch_features_for_uid uid={uid} ===")

    return {
        "uid": int(uid),
        "up_name": up_name,
        "followers": int(followers),
        "label_binary": int(label_binary),
        "avg_comment_scraped": float(avg_comment_scraped),
        "avg_danmaku": float(avg_danmaku),
        "avg_length": float(avg_length),
        "avg_play": float(avg_play),
        "comment_repetition": float(comment_repetition) if comment_repetition is not None else 0.0,
        "danmaku_missing_rate": float(danmaku_missing_rate),
        "med_danmaku": float(med_danmaku),
        "med_play": float(med_play),
        "std_length": float(std_length),
        "upload_freq": float(upload_freq),
    }


def upsert_row_and_recompute(new_row: dict) -> Tuple[str, pd.Series]:
    """
    - 写入/更新全局 df
    - 重算预测 / 分数 / SHAP
    - 新插入的 uid：label_binary = model_pred_label
    - 已存在的 uid：不改 label_binary
    - 写回 CSV
    """
    global df

    uid_int = int(new_row["uid"])
    new_row_df = pd.DataFrame([new_row])
    new_row_df["uid"] = uid_int

    mask_existing = (df["uid"] == uid_int)

    if mask_existing.any():
        # 已存在：更新除 label_binary 以外的爬虫特征
        for col in FEATURE_KEYS_FOR_CRAWL:
            if col == "label_binary":
                continue
            if col in new_row_df.columns:
                if col not in df.columns:
                    df[col] = None
                df.loc[mask_existing, col] = new_row_df[col].iloc[0]
        action = "updated"
    else:
        # 不存在：直接追加
        if "label_binary" not in new_row_df.columns:
            new_row_df["label_binary"] = -1
        df = pd.concat([df, new_row_df], ignore_index=True)
        action = "inserted"

    # 重算全表分数（包含这行）
    recompute_scores()

    # 只对新插入的行同步 label_binary
    if "label_binary" not in df.columns:
        df["label_binary"] = -1

    mask_uid = (df["uid"] == uid_int)
    if action == "inserted":
        df.loc[mask_uid, "label_binary"] = df.loc[mask_uid, "model_pred_label"].astype(int)

    # 写回 CSV
    df.to_csv(CSV_PATH, index=False)

    # 返回最新这一行
    row_df = df[df["uid"] == uid_int]
    row = row_df.iloc[0]
    print(f"[UPSERT] uid={uid_int}, action={action}, label_binary={row.get('label_binary')}")
    return action, row

def call_deepseek_summary(contrib_dict: dict, suggestions: list[str], lang: str = "zh") -> str:
    """
    调用 DeepSeek 生成总结。key 从环境变量读取：DEEPSEEK_API_KEY
    返回纯文本；失败返回空串。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("[LLM] DEEPSEEK_API_KEY not set, skip llm_summary.")
        return ""

    # 控制输入长度：取绝对值最大的前 6 个特征
    top = sorted(contrib_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]

    if lang == "en":
        system = "You are a product data analyst. Summarize key drivers and give concise actionable advice. Output plain text."
        user = f"""Top feature contributions (by abs value):
{top}

Raw suggestions:
{suggestions}

Please output:
1) One-sentence verdict
2) Top 3 positive drivers
3) Top 3 negative drivers
4) 3 actionable recommendations
"""
    else:
        system = "你是产品数据分析师。请基于特征贡献与建议生成精炼总结。输出纯文本。"
        user = f"""特征贡献（按绝对值取前6）：
{top}

原始建议：
{suggestions}

请输出：
1）一句话结论
2）3个主要正向因素
3）3个主要负向因素
4）3条可执行的优化建议
"""

    # ⚠️ base_url / model 以你实际 DeepSeek 文档为准
    url = "https://api.deepseek.com/v1/chat/completions"
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }

    try:
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=12,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("choices", [{}])[0].get("message", {}) or {}).get("content", "").strip()
    except Exception as e:
        print("[LLM] deepseek summary error:", e)
        return ""

# ================== 初始化 ==================
print("[INIT] Loading CSV and model...")
df = pd.read_csv(CSV_PATH)
clf = joblib.load(MODEL_PATH)

df["uid"] = df["uid"].astype(int)

print("[INIT] Computing scores & SHAP...")
recompute_scores()
print("[INIT] Ready.")



# ================== 页面路由 ==================
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/dashboard")
def dashboard():
    uid = request.args.get("uid", "").strip()
    return render_template("dashboard.html", uid=uid)


# ================== API: 单个 UP 信息（预测 + 综合评分） ==================
@app.route("/api/predict/<uid>")
def api_predict(uid):
    uid = uid.strip()
    if not uid.isdigit():
        return jsonify({"success": False, "message": "Invalid UID"}), 400

    uid_int = int(uid)
    print(f"[API] /api/predict called uid={uid_int}")

    # 只在这里爬 & upsert（整个系统只爬一次）
    try:
        new_row = fetch_features_for_uid(uid_int)
        missing_keys = [k for k in FEATURE_KEYS_FOR_CRAWL if k not in new_row]
        if missing_keys:
            msg = f"Missing keys in fetched data: {missing_keys}"
            print("[API] crawl failed:", msg)
            raise RuntimeError(msg)

        _, row = upsert_row_and_recompute(new_row)
        print(f"[API] crawl + upsert success uid={uid_int}")

    except Exception as e:
        print(f"[API] crawl error uid={uid_int}: {e}")
        row_df = df[df["uid"] == uid_int]
        if row_df.empty:
            return jsonify({
                "success": False,
                "message": f"Failed to crawl uid={uid_int}, and no existing record in CSV: {e}",
            }), 500
        row = row_df.iloc[0]
        print(f"[API] fallback to existing row for uid={uid_int}")

    pred_label = int(row["model_pred_label"])
    prob_high = float(row["model_prob_high"])
    confidence = float(row["confidence"])
    value_score = float(row["value_score"])
    score_percentile = float(row["score_percentile"])
    score_bucket = row["score_bucket"]
    shap_sum = float(row["shap_sum"])
    shap_norm = float(row["shap_norm"])

    label_name = "高商业价值" if pred_label == 1 else "低商业价值"

    return jsonify({
        "success": True,
        "uid": uid_int,
        "up_name": row.get("up_name", ""),
        "followers": int(row.get("followers", -1)),
        "prediction": {
            "label_binary": pred_label,
            "label_name": label_name,
            "prob_high": prob_high,
            "confidence": confidence,
            "value_score": value_score,
            "score_percentile": score_percentile,
            "score_bucket": score_bucket,
            "shap_sum": shap_sum,
            "shap_norm": shap_norm,
        },
        "features": {c: float(row[c]) for c in FEATURE_COLS}
    })


# ================== API: 优质 UP 统计 ==================
@app.route("/api/stats/good")
def good_stats():
    good_df = df[df.get("label_binary", 0) == 1]

    if good_df.empty:
        return jsonify({
            "success": False,
            "message": "No good UPs found (label_binary == 1)."
        }), 404

    median_vals = good_df[FEATURE_COLS].median().to_dict()
    min_vals = good_df[FEATURE_COLS].min().to_dict()

    return jsonify({
        "success": True,
        "median": median_vals,
        "min": min_vals
    })


# ================== API: 商业价值处方解释 ==================
@app.route("/api/prescription/<uid>")
def api_prescription(uid):
    uid = uid.strip()
    if not uid.isdigit():
        return jsonify({"success": False, "message": "Invalid UID"}), 400

    uid_int = int(uid)

    # 这里不再爬数据，只用“当前内存里的最新 df”
    row_df = df[df["uid"] == uid_int]
    if row_df.empty:
        return jsonify({
            "success": False,
            "message": "UID not found in server cache. 请先调用 /api/predict/<uid> 触发爬取。"
        }), 404

    row = row_df.iloc[0]

    x_raw = np.array([[row[c] for c in FEATURE_COLS]])
    model_for_ti, x_for_ti = get_model_and_X_for_ti(clf, x_raw)

    try:
        prediction, bias, contributions = ti.predict(model_for_ti, x_for_ti)
        contrib_arr = contributions[0]
        if contrib_arr.ndim == 2:
            class_idx = 1 if contrib_arr.shape[1] > 1 else 0
            contrib_arr = contrib_arr[:, class_idx]
    except Exception as e:
        return jsonify({
            "success": False,
            "uid": uid_int,
            "message": f"Failed to compute contributions: {e}"
        }), 500

    contrib_dict = {
        FEATURE_COLS[i]: float(contrib_arr[i])
        for i in range(len(FEATURE_COLS))
    }

    shap_sum = float(contrib_arr.sum())
    if SHAP_MAX > SHAP_MIN:
        shap_norm = (shap_sum - SHAP_MIN) / (SHAP_MAX - SHAP_MIN)
    else:
        shap_norm = 0.5
    shap_norm = float(np.clip(shap_norm, 0.0, 1.0))

    suggestions = []
    for feat, contrib in contrib_dict.items():
        if contrib < -0.02:
            suggestions.append(
                f"【{feat}】 对商业价值造成负向影响（{contrib:.3f}）。建议重点优化。"
            )
        elif contrib > 0.02:
            suggestions.append(
                f"【{feat}】 当前表现较好（贡献 {contrib:.3f}）。建议保持。"
            )
        else:
            suggestions.append(
                f"【{feat}】 影响较弱（{contrib:.3f}），可根据业务策略灵活调整。"
            )

    lang = request.args.get("lang", "zh").strip().lower()
    llm_summary = call_deepseek_summary(contrib_dict, suggestions, lang=lang)
    return jsonify({
        "success": True,
        "uid": uid_int,
        "shap_sum": shap_sum,
        "shap_norm": shap_norm,
        "contributions": contrib_dict,
        "suggestions": suggestions,
        "llm_summary": llm_summary
    })


# ================== 启动 ==================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
