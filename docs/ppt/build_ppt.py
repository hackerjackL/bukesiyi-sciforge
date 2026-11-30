#!/usr/bin/env python3
"""Assemble the 1920x1080 slide images into a white 16:9 PPTX."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "bukesiyi-sciforge_C4AI_2026.pptx"
NOTES = {
    1: "标题页。所有数字来自 main 的 reports/；视频 demo/bukesiyi-sciforge-demo.mp4。",
    2: "四段链路：实时 arXiv、逐字证据、app-idea SFT 提案、critic+verifier。无预制 DOI/论文/提案。",
    3: "双模型：base :18120 做改写/锚定/译述；SFT :18130 做提案；verifier 与确定性引擎单独运行。",
    4: "迁移 Skill v1.1：加载 228.07 s（冷 Triton 编译缓存；热缓存约 34 s）、smoke 0.11 s、cosine .999797 / rel_l2 1.32% / top-1 93.5%、5/5 算子、c1/c4/c8 33.89/124.29/241.32 tok/s（全 Triton 路径）；报告含 SHA256 与 server 停止证据。",
    5: "GDN prefill 10.56x、decode 5.78x（新增 fused-recurrent 内核），RoPE 3.98x，RMSNorm 2.67x；conv1d 0.92x 更慢，只保留 correctness。",
    6: "并发扩展性标定（同模型同 prompt 只改并发上限，1/2/4/8/16 全档、4 会话交替顺序 × 5 次）：上限 8 / 上限 16 在 c1–c8 无可测差别（c8 237.72 vs 240.55 tok/s，会话间 stdev 17.89）；c16 上限 16 为 424.48、上限 8 为 241.49 tok/s（上限 8 转排队，单请求 29.71→15.10 tok/s）。这一档两档没有吞吐差别，别说某一档更快。迁移 Skill c1/c4/c8 33.89/124.29/241.32；250k prefill 14.84 s / 47.3 GB；262k NIAH 4/4；MTP 31.30→44.48 tok/s。",
    7: "597 组论文生成 1,490 条应用格式样本、10,727 mix、2,640 iter、loss .901。",
    8: "同论文 A/B（Triton 路径）：critic PASS 19/20 vs 19/20，唯一失败两侧同因；58 vs 55 提案；坏 span 1 vs 1（就是那道两侧同因失败的题）；空跑 0 vs 0；本地 verifier 8–7–4。",
    9: "公开集完整 held-out 数字见 reports/final/*_appidea.json；中文 25 组 survey .269→.491、critic .792→.833。",
    10: "真实 UI 录制：中文问题→8 篇 arXiv→证据/缺口/匹配→3 条提案→中文译述→critic/verifier→人工选择。",
    11: "中文问题、英文证据：英文提案是 grounded 文本；中文译述单独标注，数字/[P#] 必须一致。",
    12: "critic 机械审计、verifier 重排、人类选择、22 个原始产物；无静默回退。",
    13: "收尾：main、视频、迁移加载 228.07 s（冷）、最终模型 critic PASS 19/20（与 base 持平）；边界如实列出。",
}

def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    for i in range(1, 14):
        img = ROOT / "slides" / f"s{i}.png"
        if not img.exists():
            raise SystemExit(f"missing {img}")
        slide = prs.slides.add_slide(blank)
        slide.shapes.add_picture(str(img), 0, 0, width=prs.slide_width,
                                 height=prs.slide_height)
        slide.notes_slide.notes_text_frame.text = NOTES.get(i, "")
    prs.core_properties.title = "不可思议sciforge · Qwen3.5-0.8B on Ascend 910"
    prs.core_properties.subject = "C4-AI 2026 Ascend track"
    prs.core_properties.author = "不可思议sciforge"
    prs.save(OUT)
    print(OUT)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
