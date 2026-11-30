#!/usr/bin/env python3
"""
真实数据集下载与加载脚本
使用 ModelScope / hf-mirror 国内镜像下载评测数据集

支持的数据集:
- C-Eval: 中文多学科评测 (52个学科)
- CMMLU: 中文大语言模型评测 (67个主题)
- GSM8K: 数学推理评测 (8500道小学数学题)

用法:
    python data/download_datasets.py
"""

import os
import json
import csv
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

# 设置国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['MODELSCOPE_CACHE'] = str(Path(__file__).parent / 'modelscope_cache')

DATA_DIR = Path(__file__).parent


class DatasetDownloader:
    """数据集下载器"""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.data_dir.mkdir(exist_ok=True)

    def download_file(self, url: str, output_path: Path, timeout: int = 60) -> bool:
        """下载单个文件"""
        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            with urllib.request.urlopen(req, timeout=timeout) as response:
                content = response.read()
                if len(content) < 50:
                    print(f"  ⚠️ 文件太小 ({len(content)} bytes)")
                    return False
                output_path.write_bytes(content)
                print(f"  ✅ {output_path.name} ({len(content)} bytes)")
                return True
        except Exception as e:
            print(f"  ❌ {output_path.name}: {str(e)[:80]}")
            return False

    def download_ceval(self) -> bool:
        """
        下载 C-Eval 数据集
        C-Eval 包含 52 个学科，覆盖初中/高中/大学/职业四个难度级别
        """
        print("\n=== 下载 C-Eval 数据集 ===")
        ceval_dir = self.data_dir / "ceval"
        ceval_dir.mkdir(exist_ok=True)

        # C-Eval 学科列表 (52个)
        subjects = [
            # 高中
            "high_school_chinese", "high_school_history", "high_school_geography",
            "high_school_politics", "high_school_mathematics", "high_school_physics",
            "high_school_chemistry", "high_school_biology",
            # 大学
            "college_physics", "college_chemistry", "advanced_mathematics",
            "probability_and_statistics", "linear_algebra", "discrete_mathematics",
            # 计算机
            "computer_architecture", "operating_system", "computer_network",
            # 职业
            "civil_servant", "teacher_qualification", "law", "accountant",
            "physician", "fire_engineer", "urban_planner",
            # 其他
            "middle_school_mathematics", "middle_school_biology",
            "middle_school_physics", "middle_school_chemistry",
            "middle_school_politics", "middle_school_geography",
            "middle_school_history", "middle_school_chinese",
            "vocational_education",
        ]

        # 使用 ModelScope 的 raw 内容 URL
        base_url = "https://www.modelscope.cn/datasets/evalscope/ceval/resolve/master/data/val"

        total_samples = 0
        downloaded = 0

        for subject in subjects:
            # 尝试 CSV 格式
            url = f"{base_url}/{subject}_val.csv"
            output_path = ceval_dir / f"{subject}_val.csv"

            if self.download_file(url, output_path):
                try:
                    content = output_path.read_text(encoding='utf-8')
                    lines = content.strip().split('\n')
                    samples = max(0, len(lines) - 1)  # 减去表头
                    total_samples += samples
                    downloaded += 1
                except Exception as e:
                    print(f"  ⚠️ 解析失败: {e}")
            else:
                # 尝试 JSON 格式
                url = f"{base_url}/{subject}_val.json"
                output_path = ceval_dir / f"{subject}_val.json"
                if self.download_file(url, output_path):
                    try:
                        data = json.loads(output_path.read_text(encoding='utf-8'))
                        if isinstance(data, list):
                            total_samples += len(data)
                            downloaded += 1
                    except:
                        pass

        print(f"C-Eval: {downloaded}/{len(subjects)} 学科, {total_samples} 样本")
        return downloaded > 0

    def download_cmmlu(self) -> bool:
        """
        下载 CMMLU 数据集
        CMMLU 包含 67 个主题，覆盖自然科学、社会科学、人文、常识等
        """
        print("\n=== 下载 CMMLU 数据集 ===")
        cmmlu_dir = self.data_dir / "cmmlu"
        cmmlu_dir.mkdir(exist_ok=True)

        # CMMLU 主题列表
        subjects = [
            "agronomy", "anatomy", "ancient_chinese", "arts", "astronomy",
            "business_ethics", "chinese_civil_service_exam", "chinese_driving_rule",
            "chinese_food_culture", "chinese_foreign_policy", "chinese_history",
            "chinese_literature", "chinese_teacher_qualification", "clinical_knowledge",
            "college_actuarial_science", "college_education", "college_engineering_hydrology",
            "college_law", "college_mathematics", "college_medical_statistics",
            "college_medicine", "computer_science", "computer_security",
            "conceptual_physics", "construction_project_management", "economics",
            "education", "electrical_engineering", "elementary_chinese",
            "elementary_commonsense", "elementary_information_and_technology",
            "elementary_mathematics", "ethnology", "food_science", "genetics",
            "global_facts", "high_school_biology", "high_school_chemistry",
            "high_school_geography", "high_school_mathematics", "high_school_physics",
            "high_school_politics", "human_sexuality", "international_law",
            "journalism", "jurisprudence", "legal_and_moral_basis", "logical",
            "machine_learning", "management", "marketing", "marxist_theory",
            "modern_chinese", "nutrition", "philosophy", "professional_accounting",
            "professional_law", "professional_medicine", "public_relations",
            "security_study", "sociology", "sports_science", "traditional_chinese_medicine",
            "virology", "world_history", "world_religions",
        ]

        base_url = "https://www.modelscope.cn/datasets/haonan-li/cmmlu/resolve/master/data"

        total_samples = 0
        downloaded = 0

        for subject in subjects:
            url = f"{base_url}/{subject}.csv"
            output_path = cmmlu_dir / f"{subject}.csv"

            if self.download_file(url, output_path):
                try:
                    content = output_path.read_text(encoding='utf-8')
                    lines = content.strip().split('\n')
                    samples = max(0, len(lines) - 1)
                    total_samples += samples
                    downloaded += 1
                except:
                    pass

        print(f"CMMLU: {downloaded}/{len(subjects)} 主题, {total_samples} 样本")
        return downloaded > 0

    def download_gsm8k(self) -> bool:
        """
        下载 GSM8K 数据集
        GSM8K 包含 8500 道小学数学应用题
        """
        print("\n=== 下载 GSM8K 数据集 ===")
        gsm8k_dir = self.data_dir / "gsm8k"
        gsm8k_dir.mkdir(exist_ok=True)

        # GSM8K test set (1319 samples)
        url = "https://www.modelscope.cn/datasets/openai/gsm8k/resolve/master/main/test.jsonl"
        output_path = gsm8k_dir / "test.jsonl"

        if self.download_file(url, output_path):
            try:
                content = output_path.read_text(encoding='utf-8')
                lines = [l for l in content.strip().split('\n') if l.strip()]
                print(f"GSM8K test: {len(lines)} 样本")
                return True
            except:
                pass

        # 尝试 train set (7473 samples)
        url = "https://www.modelscope.cn/datasets/openai/gsm8k/resolve/master/main/train.jsonl"
        output_path = gsm8k_dir / "train.jsonl"

        if self.download_file(url, output_path):
            try:
                content = output_path.read_text(encoding='utf-8')
                lines = [l for l in content.strip().split('\n') if l.strip()]
                print(f"GSM8K train: {len(lines)} 样本")
                return True
            except:
                pass

        return False

    def download_all(self):
        """下载所有数据集"""
        print("=" * 60)
        print("真实数据集下载")
        print("=" * 60)
        print(f"数据目录: {self.data_dir}")

        results = {
            'ceval': self.download_ceval(),
            'cmmlu': self.download_cmmlu(),
            'gsm8k': self.download_gsm8k(),
        }

        print("\n" + "=" * 60)
        for name, success in results.items():
            status = "✅" if success else "❌"
            print(f"{status} {name}")
        print("=" * 60)

        return results


class DatasetLoader:
    """数据集加载器"""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir

    def load_ceval(self, subject: Optional[str] = None, split: str = "val") -> List[Dict]:
        """加载 C-Eval 数据集"""
        ceval_dir = self.data_dir / "ceval"
        if not ceval_dir.exists():
            return []

        samples = []
        files = list(ceval_dir.glob(f"*_{split}.csv")) + list(ceval_dir.glob(f"*_{split}.json"))

        for file_path in files:
            if subject and subject not in file_path.name:
                continue

            try:
                if file_path.suffix == '.csv':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            samples.append({
                                'id': row.get('id', ''),
                                'question': row.get('question', ''),
                                'A': row.get('A', ''),
                                'B': row.get('B', ''),
                                'C': row.get('C', ''),
                                'D': row.get('D', ''),
                                'answer': row.get('answer', ''),
                                'subject': file_path.stem.replace(f'_{split}', ''),
                            })
                elif file_path.suffix == '.json':
                    data = json.loads(file_path.read_text(encoding='utf-8'))
                    if isinstance(data, list):
                        for item in data:
                            item['subject'] = file_path.stem.replace(f'_{split}', '')
                            samples.append(item)
            except Exception as e:
                print(f"加载 {file_path} 失败: {e}")

        return samples

    def load_cmmlu(self, subject: Optional[str] = None) -> List[Dict]:
        """加载 CMMLU 数据集"""
        cmmlu_dir = self.data_dir / "cmmlu"
        if not cmmlu_dir.exists():
            return []

        samples = []
        files = list(cmmlu_dir.glob("*.csv"))

        for file_path in files:
            if subject and subject not in file_path.name:
                continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        samples.append({
                            'question': row.get('Question', ''),
                            'A': row.get('A', ''),
                            'B': row.get('B', ''),
                            'C': row.get('C', ''),
                            'D': row.get('D', ''),
                            'answer': row.get('Answer', ''),
                            'subject': file_path.stem,
                        })
            except Exception as e:
                print(f"加载 {file_path} 失败: {e}")

        return samples

    def load_gsm8k(self, split: str = "test") -> List[Dict]:
        """加载 GSM8K 数据集"""
        gsm8k_dir = self.data_dir / "gsm8k"
        if not gsm8k_dir.exists():
            return []

        samples = []
        file_path = gsm8k_dir / f"{split}.jsonl"

        if not file_path.exists():
            # 尝试另一个 split
            file_path = gsm8k_dir / "train.jsonl" if split == "test" else gsm8k_dir / "test.jsonl"

        if file_path.exists():
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            samples.append({
                                'question': data.get('question', ''),
                                'answer': data.get('answer', ''),
                            })
            except Exception as e:
                print(f"加载 {file_path} 失败: {e}")

        return samples


def main():
    """主函数"""
    downloader = DatasetDownloader()
    results = downloader.download_all()

    # 如果下载失败，创建示例数据
    if not any(results.values()):
        print("\n⚠️ 网络下载失败，创建示例评测数据...")
        create_sample_data()


def create_sample_data():
    """创建示例评测数据（用于离线测试）"""
    ceval_dir = DATA_DIR / "ceval"
    ceval_dir.mkdir(exist_ok=True)

    # C-Eval 示例: 高中数学
    sample_ceval = [
        {
            "id": 1,
            "question": "若函数 f(x) = x² - 2x + 3，则 f(1) 的值为",
            "A": "1", "B": "2", "C": "3", "D": "4",
            "answer": "B"
        },
        {
            "id": 2,
            "question": "等差数列 {an} 中，a₁ = 2，a₃ = 6，则公差 d = ",
            "A": "1", "B": "2", "C": "3", "D": "4",
            "answer": "B"
        },
    ]

    with open(ceval_dir / "high_school_mathematics_val.json", 'w', encoding='utf-8') as f:
        json.dump(sample_ceval, f, ensure_ascii=False, indent=2)

    print("✅ 示例数据已创建")


if __name__ == '__main__':
    main()
