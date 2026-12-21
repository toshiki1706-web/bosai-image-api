import io
import textwrap
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI()

FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

class AdviceItem(BaseModel):
    title: str
    desc: str

class ReportRequest(BaseModel):
    nickname: str
    scores: Dict[str, int]
    advices: List[AdviceItem]

def create_radar_chart(labels, scores, worst_idx):
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values = scores + scores[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(4.2, 3.8), subplot_kw=dict(polar=True), dpi=200)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels([])
    ax.yaxis.grid(True, color="#CBD5E1", linestyle="-", linewidth=0.8)
    ax.xaxis.grid(True, color="#CBD5E1", linestyle="-", linewidth=0.8)
    ax.spines["polar"].set_color("#CBD5E1")

    ax.plot(angles, values, color="#0F766E", linewidth=2.2)
    ax.fill(angles, values, color="#14B8A6", alpha=0.22)

    for i in range(N):
        c = "#EA580C" if i == worst_idx else "#0F766E"
        ax.plot(angles[i], scores[i], marker="o", markersize=7, color=c, markeredgecolor="white", markeredgewidth=1.2)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontname="Noto Sans CJK JP", color="#334155")
    ax.tick_params(axis="x", pad=12)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", transparent=True, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")

def create_donut_gauge(score):
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=200)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.pie(
        [score, max(0, 100 - score)],
        startangle=90,
        counterclock=False,
        colors=["#2DD4BF", "#1E4E4E"],
        wedgeprops=dict(width=0.14, edgecolor="none")
    )
    buf = io.BytesIO()
    plt.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")

@app.get("/")
def health_check():
    return {"status": "ok"}

@app.post("/generate")
def generate_report(req: ReportRequest):
    W, H = 1400, 900
    img = Image.new("RGBA", (W, H), "#F4F7F6")
    draw = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(FONT_BOLD, 30)
    f_h2 = ImageFont.truetype(FONT_BOLD, 24)
    f_sub = ImageFont.truetype(FONT_REGULAR, 16)
    f_score_big = ImageFont.truetype(FONT_BOLD, 88)
    f_card_title = ImageFont.truetype(FONT_BOLD, 20)
    f_body = ImageFont.truetype(FONT_REGULAR, 16)
    f_bar_label = ImageFont.truetype(FONT_BOLD, 18)

    # ヘッダー
    draw.rectangle([0, 0, W, 76], fill="#FFFFFF")
    draw.line([0, 76, W, 76], fill="#E2E8F0", width=2)
    draw.text((48, 20), "わが家の防災チェック 診断結果", fill="#0F3D3E", font=f_title)
    draw.text((W - 48, 38), f"{req.nickname} さんの診断結果", fill="#0F766E", font=f_bar_label, anchor="rm")

    labels = list(req.scores.keys())
    scores = list(req.scores.values())
    total_score = round(sum(scores) / len(scores))
    best_idx = int(np.argmax(scores))
    worst_idx = int(np.argmin(scores))

    # 左カード（深緑・総合点）
    draw.rounded_rectangle([48, 108, 460, 610], radius=24, fill="#0F3D3E")
    gauge = create_donut_gauge(total_score).resize((280, 280), Image.LANCZOS)
    img.paste(gauge, (114, 145), gauge)

    draw.text((254, 215), "総合点", fill="#A7F3D0", font=f_bar_label, anchor="mm")
    draw.text((254, 285), str(total_score), fill="#FFFFFF", font=f_score_big, anchor="mm")
    draw.text((254, 345), "100点満点", fill="#CBD5E1", font=f_sub, anchor="mm")

    summary = f"「{labels[best_idx]}」が強みです。\n次は「{labels[worst_idx]}」を見直しましょう。"
    draw.multiline_text((254, 495), summary, fill="#E2E8F0", font=f_bar_label, anchor="mm", align="center", spacing=10)

    # 右カード（白・分野別スコア）
    draw.rounded_rectangle([490, 108, 1352, 610], radius=24, fill="#FFFFFF", outline="#E2E8F0", width=2)
    draw.text((526, 136), "分野別スコア", fill="#1E293B", font=f_h2)
    draw.text((1320, 148), "中心は0点、外周は100点", fill="#64748B", font=f_sub, anchor="rm")

    radar = create_radar_chart(labels, scores, worst_idx)
    radar.thumbnail((420, 400), Image.LANCZOS)
    img.paste(radar, (515, 185), radar)

    # 横棒グラフ（6分野）
    start_y, row_h = 205, 62
    for i, (label, sc) in enumerate(zip(labels, scores)):
        y = start_y + i * row_h
        is_worst = (i == worst_idx)

        if is_worst:
            draw.rounded_rectangle([945, y - 10, 1322, y + 36], radius=10, fill="#FFF7ED")

        text_color = "#C2410C" if is_worst else "#1E293B"
        bar_color = "#EA580C" if is_worst else "#0D9488"

        draw.text((960, y + 2), label, fill=text_color, font=f_bar_label)
        bar_x, bar_w, bar_h = 1105, 145, 12
        draw.rounded_rectangle([bar_x, y + 8, bar_x + bar_w, y + 8 + bar_h], radius=6, fill="#E2E8F0")
        fill_w = max(12, int(bar_w * (sc / 100)))
        draw.rounded_rectangle([bar_x, y + 8, bar_x + fill_w, y + 8 + bar_h], radius=6, fill=bar_color)
        draw.text((1305, y + 2), str(sc), fill=text_color, font=f_bar_label, anchor="ra")

    # 下部：次に取り組みたいこと（3枚カード）
    draw.text((48, 640), "次に取り組みたいこと", fill="#1E293B", font=f_h2)
    draw.text((1352, 652), f"「{labels[worst_idx]}」の回答から3件を表示", fill="#64748B", font=f_sub, anchor="rm")

    card_w, gap = 415, 29
    for i, adv in enumerate(req.advices[:3]):
        cx = 48 + i * (card_w + gap)
        draw.rounded_rectangle([cx, 682, cx + card_w, 845], radius=18, fill="#FFFFFF", outline="#E2E8F0", width=2)
        draw.text((cx + 24, 706), f"▶ {adv.title}", fill="#0F172A", font=f_card_title)
        wrapped = "\n".join(textwrap.wrap(adv.desc, width=22))
        draw.multiline_text((cx + 24, 744), wrapped, fill="#475569", font=f_body, spacing=6)

    draw.text((48, 862), "※点数は自己申告に基づく備えの目安です。災害時の安全を保証するものではありません。", fill="#94A3B8", font=f_sub)

    out = io.BytesIO()
    img.convert("RGB").save(out, format="PNG")
    return Response(content=out.getvalue(), media_type="image/png")
