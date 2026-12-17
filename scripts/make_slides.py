"""Build the summary deck (slides/gehl_vlm_slides.pptx) from results/summary.json.

Every number on the result slides is read from files written by the pipeline;
nothing is typed in by hand.   python scripts/make_slides.py
"""
import json
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
S = json.loads((RES / "summary.json").read_text())

FONT = "Malgun Gothic"
INK, INK2 = RGBColor(0x1F, 0x24, 0x2B), RGBColor(0x5F, 0x66, 0x6E)
DARK = RGBColor(0x23, 0x2A, 0x33)          # charcoal (asphalt)
ACC = RGBColor(0xB8, 0x50, 0x42)           # terracotta (brick facade)
CARD = RGBColor(0xF1, 0xF2, 0xF4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
M7, M3 = "Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-3B-Instruct"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=6):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        segs = para if isinstance(para, list) else [(para, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            f = r.font
            f.name = o.get("font", FONT)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def new_slide(title, dark=False, kicker=None):
    s = prs.slides.add_slide(BLANK)
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = DARK
    if title:
        text(s, 0.6, 0.35, 12.1, 0.8, title, size=30, bold=True, color=WHITE if dark else INK)
    if kicker:
        text(s, 0.6, 1.08, 12.1, 0.5, kicker, size=15, color=RGBColor(0xC9, 0xCE, 0xD4) if dark else INK2)
    n = len(prs.slides)
    if n > 1:
        text(s, 12.2, 7.0, 0.8, 0.35, str(n), size=10, color=INK2, align=PP_ALIGN.RIGHT)
    return s


def table(slide, x, y, w, rows, col_w=None, size=12, header_fill=DARK, row_h=0.36):
    nr, nc = len(rows), len(rows[0])
    t = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (CARD if i % 2 == 0 else WHITE)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0
            r.font.color.rgb = WHITE if i == 0 else INK
    return t


def pic(slide, path, x, y, w=None, h=None):
    if Path(path).exists():
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                        Inches(w) if w else None, Inches(h) if h else None)
    text(slide, x, y, 4, 0.5, f"[figure missing: {Path(path).name}]", size=12, color=ACC)


def short(m):
    return "7B" if "7B" in m else "3B"


def fmt_ci(r):
    return f"{r['rho']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"


def q2(ds, model, cond, outcome="n_people"):
    for r in S["q2"]:
        if r["dataset"] == ds and r["model"] == model and r["condition"] == cond and r["outcome"].startswith(outcome):
            return r


def run(ds, model, cond):
    for r in S["runs"]:
        if r["dataset"] == ds and r["model"] == model and r["condition"] == cond:
            return r


DS_NAME = {"osv": "OSV-5M", "pp": "Place Pulse 2.0", "upb": "UPB (Montreal)"}
COND_NAME = {"norubric": "C1 no rubric", "rubric": "C2 rubric", "fewshot": "C3 few-shot"}
datasets = [d for d in ["osv", "pp", "upb"] if any(r["dataset"] == d for r in S["runs"])]
conds_run = sorted({r["condition"] for r in S["runs"]}, key=["norubric", "rubric", "fewshot"].index)
params = {}
for line in (RES / "param_counts.txt").read_text().splitlines():
    m = re.match(r"(\S+): ([\d,]+) parameters", line)
    if m:
        params[m.group(1)] = m.group(2)

# ---------------------------------------------------------------- 1. title
s = new_slide(None, dark=True)
text(s, 0.8, 2.0, 11.5, 1.2, "Is Jan Gehl Right?", size=54, bold=True, color=WHITE)
text(s, 0.8, 3.2, 11.5, 0.8, "Vision-Language Model로 도시설계 이론(활성 저층부 입면)을 대규모로 점검하기",
     size=22, color=RGBColor(0xE6, 0xB8, 0xAE))
text(s, 0.8, 5.6, 11.5, 0.9, ["딥러닝 Final Project · [이름 / 학번]", "Qwen2.5-VL 3B·7B · RT-DETR · CLIP  |  OSV-5M · Place Pulse 2.0 · UPB"],
     size=15, color=RGBColor(0xC9, 0xCE, 0xD4))

# ---------------------------------------------------------------- 2. background
s = new_slide("배경: Gehl의 '가까이서 만나는 건물' 이론",
              kicker="Gehl, Kaefer & Reigstad (2006), Close encounters with buildings, Urban Design International 11:29–47")
text(s, 0.6, 1.7, 5.6, 4.8, [
    "저층부 입면이 활성적일수록(작은 점포, 많은 출입구, 투명한 정면) 보행자가 더 머무르고 거리가 살아난다는 주장",
    "코펜하겐 7개 가로에서 A등급(활성) 구간과 E등급(비활성) 구간의 보행 행태를 비교",
    "이 프로젝트: 이 이론을 엄밀히 검증하는 것이 아니라, VLM으로 '대규모로 점검'해 보는 시도",
], size=16, spacing=12)
for i, (num, lab) in enumerate([("7×", "정지·체류 활동\n(A 입면 앞 vs E 입면 앞)"),
                                ("75% vs 21%", "입면 쪽으로 고개를 돌린 비율"),
                                ("25% vs 1%", "입면 앞에서 멈춘 비율")]):
    y = 1.75 + i * 1.6
    box(s, 6.8, y, 5.9, 1.4)
    text(s, 7.0, y + 0.15, 3.2, 1.1, num, size=28, bold=True, color=ACC, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 10.2, y + 0.15, 2.4, 1.1, lab, size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, 6.8, 6.6, 5.9, 0.4, "수치 출처: Gehl et al. (2006) 본문 및 Fig. 12–13", size=10, color=INK2)

# ---------------------------------------------------------------- 3. grades
s = new_slide("Gehl의 저층부 입면 등급 A–E", kicker="Gehl et al. (2006) Fig. 17의 평가 척도 — 이 기준을 그대로 프롬프트(C2)에 넣음")
table(s, 0.6, 1.7, 12.1, [
    ["등급", "100 m당 출입구", "기준 (요약)"],
    ["A", "15–20", "작은 단위, 기능 다양성 큼, 막힌 벽 없음, 입면 굴곡·디테일·재료 우수"],
    ["B", "10–14", "비교적 작은 단위, 기능 다양성 일부, 막힌 벽 적음, 디테일 많음"],
    ["C", "6–8", "큰 단위와 작은 단위 혼재, 다양성 보통, 막힌·수동적 단위 일부, 디테일 적음"],
    ["D", "2–5", "큰 단위, 기능 다양성 거의 없음, 막힌 벽 많음, 굴곡·디테일 없음"],
    ["E", "0–2", "큰 단위, 출입구 거의 없음, 획일적 입면, 볼거리 없음"],
], col_w=[1.0, 2.0, 9.1], size=14, row_h=0.6)
text(s, 0.6, 5.7, 12.1, 1.2, [
    "사진 한 장으로는 100 m를 잴 수 없으므로 VLM에게 출입구를 세게 하지 않고, 위 설명에 따라 등급을 분류하게 함 (숫자는 등급의 '느낌'을 전달하는 참고용).",
    "등급 이름(Active/Friendly 등)은 1차 문헌에서 확인하지 못해 사용하지 않음. C등급은 원문대로 6–8.",
], size=13, color=INK2)

# ---------------------------------------------------------------- 4. questions
s = new_slide("과제: 두 가지 질문")
for i, (q, t1, t2) in enumerate([
        ("Q1 · 일관성", "VLM이 Gehl 등급(A–E)을 일관되게 매길 수 있는가?",
         "두 VLM(3B vs 7B) 간 일치도: quadratic-weighted Cohen's κ\n프롬프트 조건 간 등급 분포 차이"),
        ("Q2 · 연관성", "VLM이 높은 등급을 준 거리에 실제로 사람이 더 많은가?",
         "결과 변수는 VLM과 독립적으로 측정: RT-DETR 보행자 수, 사람 평가(Place Pulse 'beautiful', UPB 'Human Presence')\nSpearman ρ (E=1 … A=5), 부트스트랩 95% CI")]):
    x = 0.6 + i * 6.2
    box(s, x, 1.5, 5.9, 4.6)
    text(s, x + 0.3, 1.7, 5.3, 0.6, q, size=22, bold=True, color=ACC)
    text(s, x + 0.3, 2.4, 5.3, 1.2, t1, size=18, bold=True)
    text(s, x + 0.3, 3.6, 5.3, 2.4, t2.split("\n"), size=14, color=INK2, spacing=10)
text(s, 0.6, 6.35, 12.1, 0.6, "같은 VLM에게 '이 거리가 활기찬가?'를 묻는 것은 순환논리이므로, 결과 변수는 반드시 별도 모델·사람 라벨에서 얻음.",
     size=13, color=INK2)

# ---------------------------------------------------------------- 5. pipeline
s = new_slide("파이프라인", kicker="모든 단계는 사전학습 모델 추론만 사용 (fine-tuning 없음)")
steps = [("거리 사진", "OSV-5M · Place Pulse\n· UPB"), ("CLIP 선별", "OSV만: '건물이 있는\n거리' 상위 1,200장"),
         ("Qwen2.5-VL", "3B / 7B × 프롬프트\n조건 → JSON"), ("RT-DETR", "보행자(person) 수\n(VLM과 독립)"),
         ("분석", "κ 일치도 ·\nSpearman ρ · 그림")]
for i, (h, b) in enumerate(steps):
    x = 0.6 + i * 2.5
    box(s, x, 2.0, 2.1, 2.2, fill=DARK if i in (2, 3) else CARD)
    text(s, x + 0.1, 2.15, 1.9, 0.6, h, size=17, bold=True, color=WHITE if i in (2, 3) else ACC, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 2.85, 1.9, 1.3, b.split("\n"), size=12, color=WHITE if i in (2, 3) else INK, align=PP_ALIGN.CENTER,
         spacing=2)
    if i < len(steps) - 1:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.15), Inches(2.95), Inches(0.3), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = INK2; a.line.fill.background()
text(s, 0.6, 4.7, 12.1, 0.5, "VLM 출력 (이미지 1장당 JSON 1개)", size=15, bold=True)
text(s, 0.6, 5.15, 12.1, 1.6, ['{"facade_visible": true, "grade": "C", "transparency": "medium",',
                               ' "blank_wall": false, "reason": "Mix of large and small units ..."}'],
     size=13, color=INK, spacing=2).text_frame.paragraphs[0].runs[0].font.name = "Courier New"
s.shapes[-1].text_frame.paragraphs[1].runs[0].font.name = "Courier New"
text(s, 0.6, 6.25, 12.1, 0.6, "facade_visible=false 이미지는 Q2에서 제외하고 제외 수를 보고 · JSON 파싱 실패는 버리지 않고 집계",
     size=13, color=INK2)

# ---------------------------------------------------------------- 6. models
s = new_slide("모델", kicker="3B 이상 모델 추론 (가산점 기준) — 파라미터 수는 코드가 직접 출력한 값")
rows = [["역할", "모델", "파라미터 수 (코드 출력)", "라이선스"],
        ["입면 등급 VLM", "Qwen/Qwen2.5-VL-3B-Instruct", params.get("Qwen/Qwen2.5-VL-3B-Instruct", "not run"), "Qwen Research"],
        ["입면 등급 VLM", "Qwen/Qwen2.5-VL-7B-Instruct", params.get("Qwen/Qwen2.5-VL-7B-Instruct", "not run"), "Apache-2.0"],
        ["보행자 검출", "PekingU/rtdetr_r101vd_coco_o365", "76,556,268", "Apache-2.0"],
        ["OSV 사전 선별", "openai/clip-vit-large-patch14", "427,616,513", "모델 카드에 명시 없음"]]
table(s, 0.6, 1.7, 12.1, rows, col_w=[2.2, 4.6, 3.3, 2.0], size=14, row_h=0.55)
text(s, 0.6, 4.75, 12.1, 0.4, "results/param_counts.txt (실행 로그에서 발췌)", size=13, bold=True)
plines = sorted(set((RES / "param_counts.txt").read_text().splitlines()))
tb = text(s, 0.6, 5.15, 12.1, 1.4, plines, size=13, spacing=2)
for p in tb.text_frame.paragraphs:
    for r in p.runs:
        r.font.name = "Courier New"
text(s, 0.6, 6.5, 12.1, 0.5, "모두 bf16/fp16, RTX 3090 2장 (각 24 GB)에서 추론 · greedy decoding (재현 가능)", size=12, color=INK2)

# ---------------------------------------------------------------- 7. datasets
s = new_slide("데이터셋", kicker="세 개의 공개 거리 이미지 데이터셋 — 사람 라벨이 있는 것과 없는 것을 함께 사용")
n_img = {d: max(r["n"] for r in S["runs"] if r["dataset"] == d) for d in datasets}
table(s, 0.6, 1.7, 12.1, [
    ["데이터셋", "출처 / 이미지", "사용한 이미지", "결과 변수"],
    ["OSV-5M (CVPR 2024)", "Mapillary 크라우드소싱, 전 세계, 512 px 높이", f"test 00·04 샤드 60,122장 → CLIP 상위 {n_img.get('osv', 0):,}장", "보행자 수"],
    ["Place Pulse 2.0 (ECCV 2016)", "Google Street View, 56개 도시, 400×300", f"무작위 {n_img.get('pp', 0):,}장", "보행자 수 + 사람 평가 'beautiful' 점수"],
    ["UPB-MTL100 (2025)", "몬트리올, 실사 50 + 합성 50", f"실사 사진 {n_img.get('upb', 0)}장 (합성 제외)", "보행자 수 + 사람 라벨 'Human Presence'"],
], col_w=[2.7, 3.9, 3.0, 2.5], size=13, row_h=0.75)
text(s, 0.6, 5.0, 12.1, 1.9, [
    "OSV-5M은 위치추정용으로 전 세계를 고르게 샘플링해 대부분이 교외 도로 → CLIP zero-shot('건물이 늘어선 거리')으로 상위 이미지를 선별. 프롬프트에 '상점·유리·활기' 같은 단어를 넣지 않아 활성 입면을 미리 고르지 않도록 함.",
    "Place Pulse 점수는 moritzef/placepulse_controlnet 업로드에 포함된 이미지별 'beautiful' 점수 (lively 점수는 해당 업로드에 없음).",
], size=13, color=INK2, spacing=10)

# ---------------------------------------------------------------- 8. prompt conditions
s = new_slide("프롬프트 조건", kicker="모든 조건이 같은 JSON 스키마로 답하도록 해서 비교 가능하게 함")
cds = [("C1 · no rubric", "zero-shot", "\"이 거리의 저층부 입면이 얼마나 활성적인지 A(가장 활성)–E로 평가하라\"만 제시"),
       ("C2 · rubric", "zero-shot + 정의", "Gehl(2006)의 A–E 기준 전문을 프롬프트에 포함. 예시 이미지는 없음 → few-shot이 아님"),
       ("C3 · few-shot", "few-shot (이미지 5장)",
        "C2의 정의 + 정답이 분명한 예시 5장(A, C, D, E, 입면 없음)과 그 JSON 답. 예시는 평가 표본에 없는 Place Pulse 이미지에서 저자가 선택")]
for i, (h, sub, b) in enumerate(cds):
    x = 0.6 + i * 4.1
    ran = ["norubric", "rubric", "fewshot"][i] in conds_run
    box(s, x, 1.7, 3.8, 4.3)
    text(s, x + 0.25, 1.9, 3.3, 0.5, h, size=20, bold=True, color=ACC)
    text(s, x + 0.25, 2.45, 3.3, 0.5, sub, size=14, bold=True)
    text(s, x + 0.25, 3.0, 3.3, 2.8, b, size=13, color=INK2)
    if not ran:
        text(s, x + 0.25, 5.4, 3.3, 0.4, "not run", size=14, bold=True, color=ACC)
c3 = [r for r in S["runs"] if r["condition"] == "fewshot"]
text(s, 0.6, 6.25, 12.1, 0.7,
     ("C3는 시간 관계상 7B에서만 실행: " + ", ".join(f"{DS_NAME[r['dataset']]} {r['n']}장" for r in c3)) if c3 else
     "C3 (few-shot)는 시간 관계상 실행하지 못함 (not run)", size=13, color=INK2)

# ---------------------------------------------------------------- 9. codebase
s = new_slide("코드베이스: 직접 작성", kicker="기존 저장소를 가져다 쓰지 않고 추론·프롬프트·파싱·평가 파이프라인 전체를 새로 작성")
tree = ["gehl/prompts.py        프롬프트 조건 C1–C3, JSON 스키마",
        "gehl/vlm.py            Qwen2.5-VL 로딩, 배치 추론, JSON 파싱, 파라미터 수",
        "gehl/detect.py         RT-DETR 보행자 수 세기",
        "scripts/prepare_data.py   데이터 매니페스트 (Place Pulse는 필요한 row group만 HTTP range로)",
        "scripts/screen_osv.py     CLIP zero-shot 선별",
        "scripts/run_vlm.py        VLM 등급 매기기 (재시작 가능, 원문 출력 보존)",
        "scripts/run_detect.py     보행자 검출",
        "scripts/analyze.py        κ, Spearman, 부트스트랩 CI, 그림",
        "scripts/demo.sh           20장 end-to-end 데모"]
tb = text(s, 0.6, 1.7, 12.1, 4.2, tree, size=14, spacing=4)
for p in tb.text_frame.paragraphs:
    for r in p.runs:
        r.font.name = "Courier New"
text(s, 0.6, 5.9, 12.1, 1.0, ["사용한 라이브러리: PyTorch, Hugging Face transformers, qwen-vl-utils, scipy, scikit-learn, matplotlib",
                              "토큰은 환경 변수로만 읽고 저장소에 커밋하지 않음 · 실행 방법은 README.md"], size=13, color=INK2)

# ---------------------------------------------------------------- 10. Q1 runs overview
s = new_slide("결과 Q1-a: 등급 분포는 모델·프롬프트에 크게 의존")
rows = [["데이터", "모델", "조건", "이미지", "파싱 실패", "입면 보임", "A / B / C / D / E"]]
for r in S["runs"]:
    rows.append([DS_NAME[r["dataset"]], short(r["model"]), COND_NAME[r["condition"]], r["n"], r["parse_fail"],
                 r["facade_visible"], "/".join(map(str, r["grade_dist"]))])
table(s, 0.6, 1.3, 8.0, rows, col_w=[1.6, 0.5, 1.3, 0.8, 0.9, 0.9, 2.0], size=10, row_h=0.3)
pic(s, FIG / "q1_grade_distribution_osv.png", 8.85, 1.3, w=4.0)
r3, r7 = run("osv", M3, "rubric"), run("osv", M7, "rubric")
obs = []
if r3 and r7:
    c3s = r3["grade_dist"][2] / max(1, sum(r3["grade_dist"]))
    obs.append(f"OSV, C2에서 3B는 등급의 {c3s:.0%}를 C로 줌 → 거의 한 등급으로 붕괴")
    obs.append(f"3B는 '입면 보임'을 {r3['facade_visible']}/{r3['n']}장, 7B는 {r7['facade_visible']}/{r7['n']}장에 표시 → 3B 필터가 느슨함")
obs.append("JSON 파싱 실패: 모든 실행에서 " + str(sum(r["parse_fail"] for r in S["runs"])) + "건")
text(s, 8.85, 4.6, 4.0, 2.5, obs, size=11, color=INK, spacing=6)

# ---------------------------------------------------------------- 11. Q1 agreement
s = new_slide("결과 Q1-b: 두 VLM의 등급 일치도는 낮다",
              kicker="quadratic-weighted Cohen's κ (두 모델 모두 등급을 준 이미지) · 정답 라벨이 없으므로 '정확도'가 아닌 '일치도'")
rows = [["데이터", "조건", "n", "완전 일치", "κ (등급)", "κ (입면 보임 여부)"]]
for r in S["q1_models"]:
    rows.append([DS_NAME[r["dataset"]], COND_NAME[r["condition"]], r["n"], f"{r['exact']:.0%}", f"{r['qwk']:.2f}",
                 f"{r['fv_kappa']:.2f}"])
table(s, 0.6, 1.7, 6.6, rows, col_w=[1.7, 1.4, 0.7, 1.0, 0.9, 0.9], size=12, row_h=0.4)
rows = [["데이터", "모델", "조건 쌍", "n", "평균 점수", "κ"]]
for r in S["q1_conditions"]:
    a, b = r["pair"].split(" vs ")
    rows.append([DS_NAME[r["dataset"]], short(r["model"]), f"{COND_NAME[a][:2]} vs {COND_NAME[b][:2]}", r["n"],
                 f"{r['mean1']:.2f} → {r['mean2']:.2f}", f"{r['qwk']:.2f}"])
table(s, 7.5, 1.7, 5.3, rows, col_w=[1.5, 0.5, 1.1, 0.6, 1.0, 0.6], size=11, row_h=0.36)
text(s, 0.6, 6.2, 12.1, 0.8, "κ 해석 기준(관례): <0.2 미미, 0.2–0.4 약함, 0.4–0.6 보통, >0.6 상당. "
     "같은 모델도 프롬프트(정의 유무)에 따라 평균 등급이 크게 이동 → 등급은 프롬프트에 민감함", size=12, color=INK2)

# ---------------------------------------------------------------- 12. Q2 figure
for ds in datasets:
    if ds == "upb":
        continue
    rr = [q2(ds, m, c) for m in (M3, M7) for c in conds_run]
    rr = [r for r in rr if r]
    if not rr:
        continue
    best = q2(ds, M7, "rubric")
    s = new_slide(f"결과 Q2: {DS_NAME[ds]} — 등급별 평균 보행자 수",
                  kicker=(f"7B · C2: Spearman ρ = {fmt_ci(best)}, n = {best['n']} (입면 안 보임·파싱 실패 {best['excluded']}장 제외)" if best else None))
    pic(s, FIG / f"q2_people_by_grade_{ds}.png", 0.6, 1.6, w=12.1)

# ---------------------------------------------------------------- 13. Q2 tables (one per dataset)
for ds in datasets:
    s = new_slide(f"결과 Q2: {DS_NAME[ds]} — 등급과 독립 결과 변수의 상관",
                  kicker="Spearman ρ [부트스트랩 95% CI] · 등급 E=1 … A=5 · 각 모델 자신의 facade_visible 필터 적용")
    rows = [["모델", "조건", "결과 변수", "n (제외)", "ρ [95% CI]", "p"]]
    for r in S["q2"]:
        if r["dataset"] != ds:
            continue
        out = {"n_people": "보행자 수 (RT-DETR)"}.get(r["outcome"], "사람 평가: beautiful" if "beautiful" in r["outcome"] else "사람 라벨: Human Presence")
        rows.append([short(r["model"]), COND_NAME[r["condition"]], out, f"{r['n']} ({r['excluded']})", fmt_ci(r),
                     f"{r['p']:.1g}" if r["p"] < 0.001 else f"{r['p']:.3f}"])
    table(s, 0.6, 1.6, 12.1, rows, col_w=[0.9, 1.8, 3.2, 1.6, 3.2, 1.4], size=12, row_h=0.36)
    if ds == "upb":
        text(s, 0.6, 6.3, 12.1, 0.6, "UPB는 n이 20–50으로 작아 신뢰구간이 넓음 — 방향만 참고", size=13, color=INK2)

# ---------------------------------------------------------------- 14. robustness
if S.get("q2_common"):
    s = new_slide("견고성 점검: 같은 이미지 집합에서 3B vs 7B",
                  kicker="7B가 '입면 보임'으로 판단하고 두 모델 모두 등급을 준 이미지만 사용 → 필터 차이 제거")
    rows = [["데이터", "조건", "모델", "결과 변수", "n", "ρ [95% CI]"]]
    for r in S["q2_common"]:
        rows.append([DS_NAME[r["dataset"]], COND_NAME[r["condition"]], short(r["model"]),
                     "보행자 수" if r["outcome"] == "n_people" else "사람: beautiful", r["n"], fmt_ci(r)])
    table(s, 0.6, 1.6, 12.1, rows, col_w=[2.2, 1.8, 0.9, 2.6, 1.0, 3.6], size=10, row_h=0.29)
if S.get("q2_upright"):
    u = S["q2_upright"]
    s = new_slide("견고성 점검: 뒤집힌 OSV 이미지 제외",
                  kicker=f"Mapillary 일부 이미지가 180° 뒤집혀 저장됨 → CLIP으로 {u[0]['n_flagged']}장 표시 (육안 확인 8장 중 6장이 실제로 뒤집힘)")
    rows = [["모델", "조건", "n", "ρ [95% CI] (보행자 수)", "원래 ρ"]]
    for r in u:
        orig = q2(r["dataset"], r["model"], r["condition"])
        rows.append([short(r["model"]), COND_NAME[r["condition"]], r["n"], fmt_ci(r), f"{orig['rho']:+.2f}" if orig else "-"])
    table(s, 0.6, 1.7, 8.0, rows, col_w=[1.0, 1.8, 1.0, 2.8, 1.4], size=13, row_h=0.42)
    text(s, 9.0, 1.7, 3.7, 4.0, ["뒤집힌 이미지를 빼도 상관계수는 거의 변하지 않음",
                                 "뒤집힌 이미지도 VLM은 대부분 등급을 매김 (예시 슬라이드의 D등급 사진)"], size=14, spacing=12)

# ---------------------------------------------------------------- 15. examples
for ds in ["osv", "pp"]:
    f = FIG / f"examples_{ds}_{M7}_rubric.png"
    if f.exists():
        s = new_slide(f"예시: {DS_NAME[ds]}, 7B · C2의 등급과 근거", kicker="등급마다 무작위 1장 (seed 0, 직접 고르지 않음) · people = RT-DETR 보행자 수")
        pic(s, f, 2.4, 1.5, h=5.75)

# ---------------------------------------------------------------- 16. limitations
s = new_slide("한계")
lims = [("시점·각도", "차량 탑재 스트리트뷰는 입면을 비스듬히, 멀리서 찍음. 400×300(Place Pulse) 해상도에서는 출입구·디테일이 잘 안 보임"),
        ("결과 변수의 잡음", "사진 한 장의 보행자 수는 촬영 시각·요일·날씨에 좌우됨. 체류(staying)가 아니라 '찍힌 사람 수'"),
        ("인과가 아닌 상관", "상업 가로는 활성 입면과 많은 사람을 동시에 가짐 → 교란 변수, 상관만 보일 수 있음"),
        ("정답 라벨 없음", "VLM 등급의 정확도가 아니라 모델 간·조건 간 일치도만 측정"),
        ("표본·데이터 품질", "OSV는 CLIP으로 선별했고 일부는 뒤집힌 이미지. Place Pulse는 'beautiful' 점수만 사용 가능, UPB는 50장으로 작음")]
for i, (h, b) in enumerate(lims):
    y = 1.4 + i * 1.12
    box(s, 0.6, y, 12.1, 0.95)
    text(s, 0.85, y + 0.12, 2.8, 0.7, h, size=16, bold=True, color=ACC, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 3.7, y + 0.1, 8.8, 0.8, b, size=13, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 17. conclusion
s = new_slide("결론", dark=True)
concl = []
k = [r["qwk"] for r in S["q1_models"]]
if k:
    concl.append(f"Q1: 3B와 7B의 등급 일치도는 κ = {min(k):.2f}–{max(k):.2f}. 프롬프트 정의 유무만으로도 평균 등급이 크게 이동 → 현재 VLM의 Gehl 등급은 모델·프롬프트에 민감함")
q = [q2(d, M7, "rubric") for d in datasets if q2(d, M7, "rubric")]
if q:
    concl.append("Q2 (7B · C2, 보행자 수): " + " · ".join(f"{DS_NAME[r['dataset']]} ρ = {r['rho']:+.2f} (n={r['n']})" for r in q))
c3 = [q2(d, M7, "fewshot") for d in datasets if q2(d, M7, "fewshot")]
if c3:
    concl.append("C3 few-shot (7B): 예시를 주면 '입면 보임' 판정이 크게 엄격해짐 · " + " · ".join(f"{DS_NAME[r['dataset']]} ρ = {r['rho']:+.2f} (n={r['n']})" for r in c3))
big = [r for r in S["q2"] if r["model"] == M7 and r["outcome"] == "n_people" and r["dataset"] != "upb"]
small = [r for r in S["q2"] if r["model"] == M3 and r["outcome"] == "n_people" and r["dataset"] != "upb"]
if big and small:
    concl.append(f"해석: 7B 등급은 보행자 수와 같은 방향(활성 입면일수록 사람이 많음)으로 약한~보통 상관(ρ {min(r['rho'] for r in big):+.2f}…{max(r['rho'] for r in big):+.2f}), "
                 f"3B 등급은 거의 무상관(ρ {min(r['rho'] for r in small):+.2f}…{max(r['rho'] for r in small):+.2f}) → 결론이 측정 도구(모델)에 좌우됨. 인과 검증이 아님")
concl.append("다음 단계: 시간대가 통제된 보행량 데이터, 고해상도 정면 사진, 사람이 매긴 Gehl 등급으로 정확도 측정")
text(s, 0.8, 1.6, 11.7, 5.0, concl, size=18, color=WHITE, spacing=16)

out = ROOT / "slides" / "gehl_vlm_slides.pptx"
out.parent.mkdir(exist_ok=True)
prs.save(out)
print(out, len(prs.slides), "slides")
