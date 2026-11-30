#!/usr/bin/env python3
"""
数据集准备脚本
===============
支持 VisDrone 和 TCM 数据集的下载、预处理和格式化

数据来源:
- VisDrone: ModelScope / HuggingFace
- TCM: 自定义中医药图像数据集
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def prepare_visdrone_dataset(output_dir: str, num_samples: int = 1000):
    """准备 VisDrone 数据集"""
    logger.info("Preparing VisDrone dataset...")
    
    output_path = Path(output_dir) / 'visdrone'
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 尝试从 ModelScope 下载
    try:
        from modelscope.msdatasets import MsDataset
        logger.info("Downloading VisDrone from ModelScope...")
        
        # VisDrone 数据集
        ds = MsDataset.load('VisDrone/VisDrone2019-DET', split='train')
        
        samples = []
        for i, item in enumerate(ds):
            if i >= num_samples:
                break
            
            samples.append({
                'image': item.get('image', ''),
                'annotation': item.get('annotation', ''),
                'description': item.get('description', ''),
                'bbox': item.get('bbox', []),
            })
        
        # 保存
        with open(output_path / 'annotations.json', 'w') as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)
        
        logger.info(f"VisDrone dataset prepared: {len(samples)} samples")
        
    except Exception as e:
        logger.warning(f"Failed to download VisDrone: {e}")
        logger.info("Generating mock VisDrone data...")
        _generate_mock_visdrone(output_path, num_samples)


def _generate_mock_visdrone(output_dir: Path, num_samples: int):
    """生成模拟 VisDrone 数据"""
    samples = []
    
    objects = ['pedestrian', 'vehicle', 'bicycle', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
    
    for i in range(num_samples):
        n_objects = (i % 10) + 1
        bboxes = []
        description_parts = []
        
        for j in range(n_objects):
            obj = objects[j % len(objects)]
            x, y = 50 + (j * 80) % 400, 100 + (j * 60) % 300
            w, h = 30 + (j * 10) % 50, 40 + (j * 15) % 60
            bboxes.append({
                'class': obj,
                'bbox': [x, y, x+w, y+h],
                'confidence': 0.7 + (j * 0.03) % 0.3
            })
            description_parts.append(f"{obj} at ({x},{y})")
        
        samples.append({
            'image': f'visdrone_{i:05d}.jpg',
            'annotation': f"Detected {n_objects} objects: {', '.join(description_parts)}",
            'description': f"Drone view image with {n_objects} targets",
            'bbox': bboxes,
        })
    
    with open(output_dir / 'annotations.json', 'w') as f:
        json.dump(samples, f, indent=2)
    
    logger.info(f"Mock VisDrone dataset generated: {num_samples} samples")


def prepare_tcm_dataset(output_dir: str, num_samples: int = 500):
    """准备中医药材数据集"""
    logger.info("Preparing TCM dataset...")
    
    output_path = Path(output_dir) / 'tcm'
    output_path.mkdir(parents=True, exist_ok=True)
    
    # TCM 数据集需要自定义，这里生成模拟数据
    logger.info("Generating TCM mock data...")
    _generate_mock_tcm(output_path, num_samples)


def _generate_mock_tcm(output_dir: Path, num_samples: int):
    """生成模拟 TCM 数据"""
    
    herbs = [
        {
            'name': '黄芪',
            'latin': 'Astragalus membranaceus',
            'features': {
                'macroscopic': '表面淡棕黄色，有不整齐纵皱纹',
                'microscopic': '导管碎片多，具缘纹孔明显; 淀粉粒单粒或复粒，直径3-25μm',
                'chemical': '含黄芪甲苷、黄芪多糖',
            },
            'prompts': [
                '识别该药材并描述其显微特征',
                '该药材的主要化学成分是什么',
                '描述该药材的粉末特征',
            ]
        },
        {
            'name': '当归',
            'latin': 'Angelica sinensis',
            'features': {
                'macroscopic': '表面黄棕色，有纵皱纹及横长皮孔',
                'microscopic': '韧皮薄壁细胞纺锤形; 油室碎片可见，含淡黄色油滴',
                'chemical': '含阿魏酸、挥发油',
            },
            'prompts': [
                '分析该药材切片的显微特征',
                '该药材的鉴别要点是什么',
                '描述该药材的理化鉴别反应',
            ]
        },
        {
            'name': '人参',
            'latin': 'Panax ginseng',
            'features': {
                'macroscopic': '主根呈纺锤形，表面灰黄色',
                'microscopic': '树脂道碎片易见，含黄色块状分泌物; 草酸钙簇晶直径20-68μm',
                'chemical': '含人参皂苷Rb1、Rg1',
            },
            'prompts': [
                '鉴别该药材粉末的显微特征',
                '该药材的主要活性成分是什么',
                '描述该药材的横切面特征',
            ]
        },
        {
            'name': '甘草',
            'latin': 'Glycyrrhiza uralensis',
            'features': {
                'macroscopic': '表面红棕色，有纵皱纹、沟纹及皮孔',
                'microscopic': '晶鞘纤维较多; 草酸钙方晶直径约30μm; 具缘纹孔导管较大',
                'chemical': '含甘草酸、甘草苷',
            },
            'prompts': [
                '识别该药材并描述其粉末特征',
                '该药材的甜味成分是什么',
                '描述该药材的显微鉴别要点',
            ]
        },
        {
            'name': '丹参',
            'latin': 'Salvia miltiorrhiza',
            'features': {
                'macroscopic': '表面棕红色，有纵皱纹',
                'microscopic': '石细胞类圆形或类长方形，壁厚; 导管为网纹和梯纹',
                'chemical': '含丹参酮IIA、丹酚酸B',
            },
            'prompts': [
                '分析该药材的显微鉴别特征',
                '该药材的红色成分是什么',
                '描述该药材的粉末显微特征',
            ]
        },
        {
            'name': '川芎',
            'latin': 'Ligusticum chuanxiong',
            'features': {
                'macroscopic': '表面黄褐色，有平行隆起的轮节',
                'microscopic': '木栓细胞深黄色; 油室多破碎，含黄色油滴',
                'chemical': '含川芎嗪、阿魏酸',
            },
            'prompts': [
                '鉴别该药材的横切面特征',
                '该药材的挥发性成分是什么',
                '描述该药材的粉末特征',
            ]
        },
        {
            'name': '枸杞',
            'latin': 'Lycium barbarum',
            'features': {
                'macroscopic': '呈类纺锤形，表面鲜红色或暗红色',
                'microscopic': '果皮表皮细胞多角形; 中果皮薄壁细胞含橙红色色素',
                'chemical': '含枸杞多糖、甜菜碱',
            },
            'prompts': [
                '识别该药材并描述其外观特征',
                '该药材的免疫活性成分是什么',
                '描述该药材的显微特征',
            ]
        },
    ]
    
    samples = []
    
    for i in range(num_samples):
        herb = herbs[i % len(herbs)]
        prompt = herb['prompts'][i % len(herb['prompts'])]
        
        answer = f"该药材为{herb['name']}({herb['latin']})。"
        answer += f"显微特征: {herb['features']['microscopic']}。"
        answer += f"化学成分: {herb['features']['chemical']}。"
        
        samples.append({
            'image': f'tcm_{i:05d}.jpg',
            'prompt': prompt,
            'answer': answer,
            'herb_name': herb['name'],
            'features': herb['features'],
        })
    
    with open(output_dir / 'annotations.json', 'w') as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Mock TCM dataset generated: {num_samples} samples, {len(herbs)} herb types")


def prepare_coco_captions(output_dir: str, num_samples: int = 5000):
    """准备 COCO 字幕数据集"""
    logger.info("Preparing COCO captions dataset...")
    
    output_path = Path(output_dir) / 'coco'
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 尝试下载
    try:
        from modelscope.msdatasets import MsDataset
        logger.info("Downloading COCO from ModelScope...")
        
        ds = MsDataset.load('coco_2014_caption', split='train')
        
        samples = []
        for i, item in enumerate(ds):
            if i >= num_samples:
                break
            samples.append({
                'image': item.get('image', ''),
                'caption': item.get('caption', ''),
                'image_id': item.get('image_id', ''),
            })
        
        with open(output_path / 'annotations.json', 'w') as f:
            json.dump(samples, f, indent=2)
        
        logger.info(f"COCO dataset prepared: {len(samples)} samples")
        
    except Exception as e:
        logger.warning(f"Failed to download COCO: {e}")
        logger.info("Generating mock COCO data...")
        _generate_mock_coco(output_path, num_samples)


def _generate_mock_coco(output_dir: Path, num_samples: int):
    """生成模拟 COCO 数据"""
    captions = [
        "A person riding a horse in a field.",
        "A group of people playing soccer on a field.",
        "A cat sitting on a windowsill looking outside.",
        "A dog running through a park with a ball.",
        "A beautiful sunset over the ocean with birds flying.",
        "A busy street scene with cars and pedestrians.",
        "A plate of delicious food on a wooden table.",
        "A mountain landscape with snow-capped peaks.",
        "A child playing with toys in a colorful room.",
        "An aerial view of a city with tall buildings.",
    ]
    
    samples = []
    for i in range(num_samples):
        samples.append({
            'image': f'coco_{i:05d}.jpg',
            'caption': captions[i % len(captions)],
            'image_id': i,
        })
    
    with open(output_dir / 'annotations.json', 'w') as f:
        json.dump(samples, f, indent=2)
    
    logger.info(f"Mock COCO dataset generated: {num_samples} samples")


def main():
    parser = argparse.ArgumentParser(description='Prepare datasets for training')
    parser.add_argument('--output_dir', type=str, default='data')
    parser.add_argument('--visdrone_samples', type=int, default=1000)
    parser.add_argument('--tcm_samples', type=int, default=500)
    parser.add_argument('--coco_samples', type=int, default=5000)
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("Dataset Preparation")
    logger.info("="*70)
    
    prepare_visdrone_dataset(args.output_dir, args.visdrone_samples)
    prepare_tcm_dataset(args.output_dir, args.tcm_samples)
    prepare_coco_captions(args.output_dir, args.coco_samples)
    
    logger.info("\nAll datasets prepared successfully!")
    logger.info(f"Output directory: {args.output_dir}")


if __name__ == '__main__':
    main()
