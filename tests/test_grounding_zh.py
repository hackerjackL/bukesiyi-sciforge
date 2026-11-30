import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sciforge", ROOT / ".agents/skills/_sciforge_common/sciforge.py")
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


def test_chinese_grounding_accepts_shared_bigrams():
    source = ("现有法律基准主要强调法条推理和合同理解，但缺少对外部权威引用的验证，"
              "模型会生成看似合理但没有文献依据的引用。")
    value = ("现有法律基准强调法条推理，却缺少对外部权威引用的验证；"
             "因此需要检测模型生成的引用是否真的有文献依据。")
    assert sf.is_grounded(value, source, min_ratio=0.3)


def test_chinese_grounding_rejects_unrelated_text():
    source = "线性注意力通过分块算法降低长上下文训练成本，并保持检索精度。"
    value = "海洋珊瑚礁白化预测需要卫星遥感和海洋温度数据。"
    assert not sf.is_grounded(value, source, min_ratio=0.3)
