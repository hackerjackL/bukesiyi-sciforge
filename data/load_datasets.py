#!/usr/bin/env python3
"""
真实数据集加载脚本
从 ModelScope 缓存或直接下载加载 C-Eval / CMMLU / GSM8K 数据集

用法:
    from data.load_datasets import load_ceval, load_cmmlu, load_gsm8k
    
    ceval_data = load_ceval(subject='advanced_mathematics', split='val')
    cmmlu_data = load_cmmlu(subject='agronomy', split='test')
    gsm8k_data = load_gsm8k(split='test')
"""

import os
import json
import glob
from pathlib import Path
from typing import Dict, List, Optional, Union
from datasets import Dataset

DATA_DIR = Path(__file__).parent
CACHE_DIR = Path('/data/.cache/datasets')


def _find_arrow_files(dataset_pattern: str, split: str = 'val') -> List[Path]:
    """在缓存目录中查找 arrow 文件"""
    arrow_files = []
    
    # 搜索 evalscope___ceval 格式
    pattern = f"{dataset_pattern}*/**/*{split}*.arrow"
    for path in CACHE_DIR.rglob(f"*{split}*.arrow"):
        if dataset_pattern.replace('___', '/') in str(path) or dataset_pattern.replace('___', '_') in str(path):
            arrow_files.append(path)
    
    return sorted(set(arrow_files))


def load_ceval(subject: Optional[str] = None, split: str = 'val') -> List[Dict]:
    """
    加载 C-Eval 数据集
    
    Args:
        subject: 学科名称，如 'advanced_mathematics'。为 None 时加载所有学科
        split: 数据分割，'val' | 'test' | 'dev'
    
    Returns:
        List[Dict]: 样本列表，每个样本包含 id, question, A, B, C, D, answer
    """
    samples = []
    
    # 查找所有 C-Eval arrow 文件
    arrow_files = list(CACHE_DIR.rglob(f"evalscope___ceval/**/*.arrow"))
    
    for arrow_file in arrow_files:
        # 检查是否匹配 subject 和 split
        path_str = str(arrow_file)
        if split not in path_str:
            continue
        if subject and subject not in path_str:
            continue
        
        try:
            ds = Dataset.from_file(str(arrow_file))
            for item in ds:
                samples.append({
                    'id': item.get('id', 0),
                    'question': item.get('question', ''),
                    'A': item.get('A', ''),
                    'B': item.get('B', ''),
                    'C': item.get('C', ''),
                    'D': item.get('D', ''),
                    'answer': item.get('answer', ''),
                    'explanation': item.get('explanation', ''),
                    'subject': subject or path_str.split('/')[-3].replace('evalscope___ceval/', '').split('-')[0],
                })
        except Exception as e:
            print(f"加载 {arrow_file} 失败: {e}")
    
    return samples


def load_all_ceval_subjects(split: str = 'val') -> Dict[str, List[Dict]]:
    """加载所有 C-Eval 学科"""
    subjects = {}
    
    # 查找所有学科目录
    ceval_dirs = list(CACHE_DIR.glob("evalscope___ceval/*"))
    
    for ceval_dir in ceval_dirs:
        subject_name = ceval_dir.name.split('-')[0]
        arrow_file = ceval_dir / "0.0.0/master" / f"ceval-{split}.arrow"
        if arrow_file.exists():
            try:
                ds = Dataset.from_file(str(arrow_file))
                subjects[subject_name] = []
                for item in ds:
                    subjects[subject_name].append({
                        'id': item.get('id', 0),
                        'question': item.get('question', ''),
                        'A': item.get('A', ''),
                        'B': item.get('B', ''),
                        'C': item.get('C', ''),
                        'D': item.get('D', ''),
                        'answer': item.get('answer', ''),
                        'explanation': item.get('explanation', ''),
                    })
            except Exception as e:
                print(f"加载 {subject_name} 失败: {e}")
    
    return subjects


def load_cmmlu(subject: Optional[str] = None, split: str = 'test') -> List[Dict]:
    """
    加载 CMMLU 数据集
    
    Args:
        subject: 主题名称，如 'agronomy'。为 None 时加载所有主题
        split: 数据分割，'test' | 'dev'
    
    Returns:
        List[Dict]: 样本列表
    """
    samples = []
    
    # 查找 CMMLU arrow 文件
    arrow_files = list(CACHE_DIR.rglob(f"modelscope___cmmlu/**/*.arrow"))
    
    for arrow_file in arrow_files:
        path_str = str(arrow_file)
        if split not in path_str:
            continue
        if subject and subject not in path_str:
            continue
        
        try:
            ds = Dataset.from_file(str(arrow_file))
            for item in ds:
                samples.append({
                    'question': item.get('Question', item.get('question', '')),
                    'A': item.get('A', ''),
                    'B': item.get('B', ''),
                    'C': item.get('C', ''),
                    'D': item.get('D', ''),
                    'answer': item.get('Answer', item.get('answer', '')),
                    'subject': subject or path_str.split('/')[-3].split('-')[0],
                })
        except Exception as e:
            print(f"加载 {arrow_file} 失败: {e}")
    
    return samples


def load_gsm8k(split: str = 'test') -> List[Dict]:
    """
    加载 GSM8K 数据集
    
    Args:
        split: 数据分割，'test' | 'train'
    
    Returns:
        List[Dict]: 样本列表，每个样本包含 question, answer
    """
    samples = []
    
    # 查找 GSM8K arrow 文件
    arrow_files = list(CACHE_DIR.rglob(f"modelscope___gsm8k/**/*.arrow"))
    
    for arrow_file in arrow_files:
        path_str = str(arrow_file)
        if split not in path_str:
            continue
        
        try:
            ds = Dataset.from_file(str(arrow_file))
            for item in ds:
                samples.append({
                    'question': item.get('question', ''),
                    'answer': item.get('answer', ''),
                })
        except Exception as e:
            print(f"加载 {arrow_file} 失败: {e}")
    
    return samples


def get_dataset_statistics() -> Dict:
    """获取所有已下载数据集的统计信息"""
    stats = {
        'ceval': {},
        'cmmlu': {},
        'gsm8k': {},
    }
    
    # C-Eval 统计
    ceval_dirs = list(CACHE_DIR.glob("evalscope___ceval/*"))
    for ceval_dir in ceval_dirs:
        subject_name = ceval_dir.name.split('-')[0]
        for split in ['val', 'test', 'dev']:
            arrow_file = ceval_dir / "0.0.0/master" / f"ceval-{split}.arrow"
            if arrow_file.exists():
                try:
                    ds = Dataset.from_file(str(arrow_file))
                    if subject_name not in stats['ceval']:
                        stats['ceval'][subject_name] = {}
                    stats['ceval'][subject_name][split] = len(ds)
                except:
                    pass
    
    # CMMLU 统计
    cmmlu_dirs = list(CACHE_DIR.glob("modelscope___cmmlu/*"))
    for cmmlu_dir in cmmlu_dirs:
        subject_name = cmmlu_dir.name.split('-')[0]
        for split in ['test', 'dev']:
            arrow_file = cmmlu_dir / "0.0.0/master" / f"cmmlu-{split}.arrow"
            if arrow_file.exists():
                try:
                    ds = Dataset.from_file(str(arrow_file))
                    if subject_name not in stats['cmmlu']:
                        stats['cmmlu'][subject_name] = {}
                    stats['cmmlu'][subject_name][split] = len(ds)
                except:
                    pass
    
    # GSM8K 统计
    gsm8k_dirs = list(CACHE_DIR.glob("modelscope___gsm8k/*"))
    for gsm8k_dir in gsm8k_dirs:
        for split in ['test', 'train']:
            arrow_file = gsm8k_dir / "0.0.0/master" / f"gsm8k-{split}.arrow"
            if arrow_file.exists():
                try:
                    ds = Dataset.from_file(str(arrow_file))
                    stats['gsm8k'][split] = len(ds)
                except:
                    pass
    
    return stats


def main():
    """测试数据加载"""
    print("=" * 60)
    print("数据集加载测试")
    print("=" * 60)
    
    # 加载 C-Eval
    ceval_data = load_ceval(subject='advanced_mathematics', split='val')
    print(f"\nC-Eval (advanced_mathematics, val): {len(ceval_data)} samples")
    if ceval_data:
        print(f"  Keys: {list(ceval_data[0].keys())}")
        print(f"  Sample: {ceval_data[0]}")
    
    # 加载所有 C-Eval 学科
    all_ceval = load_all_ceval_subjects(split='val')
    print(f"\nC-Eval 所有学科 (val): {len(all_ceval)} subjects")
    total_samples = sum(len(v) for v in all_ceval.values())
    print(f"  总样本数: {total_samples}")
    
    # 统计信息
    stats = get_dataset_statistics()
    print(f"\n数据集统计:")
    print(f"  C-Eval 学科数: {len(stats['ceval'])}")
    print(f"  CMMLU 主题数: {len(stats['cmmlu'])}")
    print(f"  GSM8K 分割: {list(stats['gsm8k'].keys())}")


if __name__ == '__main__':
    main()
