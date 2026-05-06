#!/usr/bin/env python3
"""
M值缩放测试脚本
测试在不同M值(M=3,5,8)下的性能表现
"""

import subprocess
import os

def find_checkpoint():
    """查找可用的checkpoint"""
    for base_dir in ["checkpoints/93revised1_nodemo<U8_M5>", "checkpoints/93revised1_nodemo<U5_M5>", "checkpoints"]:
        if os.path.exists(base_dir):
            for file in os.listdir(base_dir):
                if file.endswith('.pt') and 'mappo' in file:
                    return os.path.join(base_dir, file), 8 if 'U8' in file else 5
    return None, None

def run_m_scaling_test(ckpt_path, U_train, U_test=None):
    """运行M值缩放测试"""
    print(f"\n{'='*60}")
    print(f"开始 M值缩放 测试")
    print(f"模型训练: U={U_train}, M=5")
    print(f"测试配置: U={U_test or U_train}, M=[3,5,8]")
    print(f"{'='*60}")
    
    cmd = [
        "python", "src/train_mappo.py",
        "--eval_m_scaling",
        "--ckpt", ckpt_path,
        "--U_train", str(U_train),
        "--episodes", "3",  # 快速测试
        "--num_repeats", "3"
    ]
    
    if U_test is not None:
        cmd.extend(["--U_test", str(U_test)])
    
    subprocess.run(cmd, cwd="/home/zj-xz/data_trx")

def main():
    ckpt_path, U_train = find_checkpoint()
    if not ckpt_path:
        print("未找到checkpoint文件！")
        return
    
    print(f"使用checkpoint: {ckpt_path}")
    print(f"训练用户数: {U_train}")
    
    # 测试配置：固定用户数，测试不同M值
    test_configs = [
        {"U_test": U_train, "name": f"原始用户数(U={U_train})"},
        {"U_test": max(1, U_train-2), "name": f"较少用户数(U={max(1, U_train-2)})"},
    ]
    
    for i, config in enumerate(test_configs):
        print(f"\n[{i+1}/{len(test_configs)}] 测试: {config['name']}")
        run_m_scaling_test(ckpt_path, U_train, config["U_test"])
        
        if i < len(test_configs) - 1:
            print(f"\n{'-'*60}")

if __name__ == "__main__":
    main()
