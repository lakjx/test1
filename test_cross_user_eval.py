#!/usr/bin/env python3
"""
跨用户数评估测试脚本
演示如何使用训练好的U=5模型在U=3、U=4环境下进行评估
"""

import subprocess
import sys
import os

def run_evaluation(ckpt_path, U_train, U_test, episodes=3, horizon=24):
    """
    运行跨用户数评估
    
    Args:
        ckpt_path: checkpoint路径
        U_train: 模型训练时的用户数
        U_test: 评估时的用户数
        episodes: 评估episode数
        horizon: 每个episode的步数
    """
    print(f"\n{'='*60}")
    print(f"评估配置: 训练时U={U_train}, 测试时U={U_test}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Episodes: {episodes}, Horizon: {horizon}")
    print(f"{'='*60}")
    
    cmd = [
        "python", "src/train_mappo.py",
        "--eval_only", "True",
        "--ckpt", ckpt_path,
        "--U_train", str(U_train),
        "--U_test", str(U_test),
        "--episodes", str(episodes),
        "--horizon", str(horizon)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, cwd="/home/zj-xz/data_trx")
        print("STDOUT:")
        print(result.stdout)
        if result.stderr:
            print("STDERR:")
            print(result.stderr)
        print(f"Return code: {result.returncode}")
    except Exception as e:
        print(f"执行失败: {e}")

def main():
    # 检查是否有可用的checkpoint
    ckpt_dirs = [
        "checkpoints/93revised1_nodemo<U5_M5>"
    ]
    
    ckpt_path = None
    for ckpt_dir in ckpt_dirs:
        if os.path.exists(ckpt_dir):
            # 找最新的checkpoint
            files = os.listdir(ckpt_dir)
            pt_files = [f for f in files if f.endswith('.pt')]
            if pt_files:
                # 优先选择mappo的checkpoint，其次选择bc的
                mappo_files = [f for f in pt_files if 'mappo' in f]
                if mappo_files:
                    latest_file = sorted(mappo_files)[-1]
                    ckpt_path = os.path.join(ckpt_dir, latest_file)
                    break
                else:
                    latest_file = sorted(pt_files)[-1]
                    ckpt_path = os.path.join(ckpt_dir, latest_file)
                    break
    
    if not ckpt_path:
        print("未找到可用的checkpoint文件！")
        print("请先训练一个模型或确保checkpoint目录存在。")
        return
    
    print(f"找到checkpoint: {ckpt_path}")
    
    # 测试不同的用户数配置
    U_train = 5  # 假设模型是用U=5训练的
    test_configs = [
        {"U_test": 3, "episodes": 3},  # 测试U=3
        {"U_test": 4, "episodes": 3},  # 测试U=4  
        {"U_test": 5, "episodes": 3},  # 测试U=5（原始配置）
        # {"U_test": 6, "episodes": 3},  # 测试U=6（超出训练配置）
    ]
    
    for config in test_configs:
        run_evaluation(
            ckpt_path=ckpt_path,
            U_train=U_train,
            U_test=config["U_test"],
            episodes=config["episodes"],
            horizon=24
        )
        print("\n" + "-"*60 + "\n")

if __name__ == "__main__":
    main()
