#!/usr/bin/env python3
"""
NPU 内存监控工具
用于训练/推理过程中的内存统计和预警

用法:
    from scripts.memory_monitor import MemoryMonitor, print_memory_stats
    
    monitor = MemoryMonitor()
    monitor.start()
    # ... 运行模型 ...
    monitor.stop()
    monitor.print_summary()
"""

import os
import sys
import time
import threading
from typing import Optional, Dict
from dataclasses import dataclass

import torch


try:
    import torch_npu
    HAS_TORCH_NPU = True
except ImportError:
    HAS_TORCH_NPU = False


@dataclass
class MemorySnapshot:
    """内存快照"""
    timestamp: float
    allocated_mb: float
    reserved_mb: float
    peak_allocated_mb: float
    peak_reserved_mb: float


class MemoryMonitor:
    """NPU 内存监控器"""
    
    def __init__(self, device: str = 'npu:0', interval_sec: float = 1.0, warning_threshold_gb: float = 7.5):
        self.device = device
        self.interval_sec = interval_sec
        self.warning_threshold_gb = warning_threshold_gb
        self.snapshots: list[MemorySnapshot] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time: Optional[float] = None
        
    def _get_memory_stats(self) -> Dict[str, float]:
        """获取当前内存统计"""
        if not HAS_TORCH_NPU:
            return {
                'allocated_mb': 0.0,
                'reserved_mb': 0.0,
                'peak_allocated_mb': 0.0,
                'peak_reserved_mb': 0.0,
            }
        
        return {
            'allocated_mb': torch.npu.memory_allocated(self.device) / 1024 / 1024,
            'reserved_mb': torch.npu.memory_reserved(self.device) / 1024 / 1024,
            'peak_allocated_mb': torch.npu.max_memory_allocated(self.device) / 1024 / 1024,
            'peak_reserved_mb': torch.npu.max_memory_reserved(self.device) / 1024 / 1024,
        }
    
    def _monitor_loop(self):
        """监控循环"""
        while not self._stop_event.is_set():
            stats = self._get_memory_stats()
            snapshot = MemorySnapshot(
                timestamp=time.time() - self._start_time,
                **stats
            )
            self.snapshots.append(snapshot)
            
            # 预警检查
            if stats['peak_allocated_mb'] > self.warning_threshold_gb * 1024:
                print(f"\n⚠️  内存预警: 峰值使用 {stats['peak_allocated_mb']/1024:.2f}GB "
                      f"> 阈值 {self.warning_threshold_gb}GB")
            
            time.sleep(self.interval_sec)
    
    def start(self):
        """开始监控"""
        if not HAS_TORCH_NPU:
            print("Warning: torch_npu 不可用，内存监控跳过")
            return
        
        self._start_time = time.time()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        print(f"内存监控已启动 (设备: {self.device}, 间隔: {self.interval_sec}s)")
    
    def stop(self):
        """停止监控"""
        if self._thread is None:
            return
        
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        print("内存监控已停止")
    
    def print_summary(self):
        """打印内存使用摘要"""
        if not self.snapshots:
            print("无内存监控数据")
            return
        
        peak_allocated = max(s.peak_allocated_mb for s in self.snapshots)
        peak_reserved = max(s.peak_reserved_mb for s in self.snapshots)
        avg_allocated = sum(s.allocated_mb for s in self.snapshots) / len(self.snapshots)
        
        print("\n" + "="*60)
        print("NPU 内存使用摘要")
        print("="*60)
        print(f"  监控时长: {self.snapshots[-1].timestamp:.1f}s")
        print(f"  采样次数: {len(self.snapshots)}")
        print(f"  峰值分配: {peak_allocated/1024:.2f} GB")
        print(f"  峰值预留: {peak_reserved/1024:.2f} GB")
        print(f"  平均分配: {avg_allocated/1024:.2f} GB")
        print(f"  内存效率: {peak_allocated/peak_reserved*100:.1f}%" if peak_reserved > 0 else "  内存效率: N/A")
        print("="*60)
    
    def get_peak_memory_gb(self) -> float:
        """获取峰值内存（GB）"""
        if not self.snapshots:
            return 0.0
        return max(s.peak_allocated_mb for s in self.snapshots) / 1024


def print_memory_stats(prefix: str = ""):
    """
    打印当前 NPU 内存统计
    
    用法:
        print_memory_stats("训练前")
        # ... 训练 ...
        print_memory_stats("训练后")
    """
    if not HAS_TORCH_NPU:
        print(f"{prefix} | torch_npu 不可用")
        return
    
    allocated = torch.npu.memory_allocated() / 1024 / 1024
    reserved = torch.npu.memory_reserved() / 1024 / 1024
    peak = torch.npu.max_memory_allocated() / 1024 / 1024
    
    print(f"{prefix} | Allocated: {allocated:8.2f}MB | Reserved: {reserved:8.2f}MB | Peak: {peak:8.2f}MB")


def reset_peak_memory_stats():
    """重置峰值内存统计"""
    if HAS_TORCH_NPU:
        torch.npu.reset_peak_memory_stats()


# 上下文管理器版本
class MemoryMonitorContext:
    """内存监控上下文管理器"""
    
    def __init__(self, device: str = 'npu:0', interval_sec: float = 1.0):
        self.monitor = MemoryMonitor(device=device, interval_sec=interval_sec)
    
    def __enter__(self):
        self.monitor.start()
        return self.monitor
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.monitor.stop()
        self.monitor.print_summary()
        return False


if __name__ == '__main__':
    # 简单测试
    print("内存监控工具测试")
    print_memory_stats("初始状态")
    
    # 模拟内存分配
    if HAS_TORCH_NPU:
        x = torch.randn(1000, 1000, device='npu:0')
        print_memory_stats("分配后")
        del x
        torch.npu.empty_cache()
        print_memory_stats("释放后")
