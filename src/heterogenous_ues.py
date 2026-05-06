import os
import torch
import numpy as np
import json
from env_core import UplinkEnvironment
from agent import Agent
from config import Config
from accelerate import Accelerator
import matplotlib.pyplot as plt
from tqdm import tqdm

def test_heterogeneous_scenario(args, bs_model_path, num_eval_episodes=1):
    """
    测试异质性UE场景
    
    Args:
        args: 配置参数
        bs_model_path: 训练好的BS模型路径
        num_eval_episodes: 每个case运行的episode数
    
    Returns:
        results: 包含各case性能指标的字典
    """
    
    # 测试配置
    test_cases = [
        {"name": "Case 1: 5 LLM-UE (Full Game)", "llm_ue_count": 5, "legacy_ue_count": 0},
        {"name": "Case 2: 4 LLM-UE + 1 Legacy UE", "llm_ue_count": 4, "legacy_ue_count": 1},
        {"name": "Case 3: 3 LLM-UE + 2 Legacy UE", "llm_ue_count": 3, "legacy_ue_count": 2},
        {"name": "Case 4: 2 LLM-UE + 3 Legacy UE", "llm_ue_count": 2, "legacy_ue_count": 3},
        {"name": "Case 5: 5 Legacy UE (Baseline)", "llm_ue_count": 0, "legacy_ue_count": 5},
    ]
    
    # 初始化Accelerator用于模型加载
    accelerator = Accelerator()
    
    # 加载训练好的BS agent
    print(f"Loading BS model from {bs_model_path}...")
    bs_agent = Agent(args, name="BS", accelerator=accelerator)
    bs_agent.load_model(bs_model_path)
    bs_agent.actor_model.eval()
    bs_agent.value_model.eval()
    
    # 存储结果
    results = {case["name"]: {
        "throughput": [],
        "fairness": [],
        "collision_rate": [],
        "goodput_per_ue": []
    } for case in test_cases}
    
    # 对每个case进行测试
    for case in test_cases:
        print(f"\n{'='*60}")
        print(f"Testing: {case['name']}")
        print(f"{'='*60}")
        
        llm_ue_count = case["llm_ue_count"]
        legacy_ue_count = case["legacy_ue_count"]
        total_ue = llm_ue_count + legacy_ue_count
        
        for episode in tqdm(range(num_eval_episodes), desc=f"Evaluating {case['name']}"):
            env = UplinkEnvironment(
                min_ues=total_ue,
                max_ues=total_ue,
                M=5,
                T_steps=args.t_steps,
                TTI=args.tti,
                buffer_size=10e9,
                L_sdu=args.l_sdu,
                p_a=[0.7] * total_ue,
                tbl_error_rate=args.tbl_error_rate,
                cbl_error_rate=args.cbl_error_rate,
                scheduling="ai",
                language=True
            )
            
            cur_state_text, _ = env.reset()
            done = False
            
            episode_collisions = 0
            
            with torch.no_grad():
                while not done:
                    # BS决策(针对所有5个UE位置)
                    bs_action_info = bs_agent.select_action(
                        [cur_state_text['bs_obs']],
                        constraint_type="bs_ids",
                        M=env.M,
                        max_ue_id=total_ue,
                        is_eval=True
                    )
                    bs_action_text = bs_action_info['action_text']
                    # 确保正确解析BS动作
                    bs_action_str = bs_action_text[0] if isinstance(bs_action_text, list) else bs_action_text
                    bs_act_proc = [int(x.strip()) for x in bs_action_str.strip().strip(',').split(',') if x.strip()]
                    
                    # 准备UE动作
                    ue_actions_proc = []
                    
                    # LLM-UE: 遵循BS指令
                    for ue_id in range(llm_ue_count):
                        ue_bitmap = [1 if bs_act_proc[rb_idx] == ue_id else 0 for rb_idx in range(env.M)]
                        ue_actions_proc.append(ue_bitmap)
                    
                    # Legacy UE: 使用S-ALOHA策略
                    p_tx = 0.5  # S-ALOHA传输概率
                    for ue_id in range(llm_ue_count, total_ue):
                        ue = env.ues[ue_id]
                        ue_bitmap = [0] * env.M
                        
                        if ue.buffer > 0 and np.random.rand() < p_tx:
                            # 决定发送
                            needed_rbs = int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14)))
                            needed_rbs = min(needed_rbs, env.M)
                            
                            if needed_rbs > 0:
                                # 随机选择RB
                                selected_rbs = np.random.choice(env.M, needed_rbs, replace=False)
                                for rb_idx in selected_rbs:
                                    ue_bitmap[rb_idx] = 1
                        
                        ue_actions_proc.append(ue_bitmap)
                    
                    # 计算分配矩阵和碰撞
                    allocation = np.array(ue_actions_proc)
                    
                    # 更新BS的rb_state（非常重要！）
                    env.bs.rb_state = np.zeros(env.M, dtype=np.int32)
                    collision_count = 0
                    for i in range(env.M):
                        if allocation[:, i].sum() > 1:
                            allocation[:, i] = 0  # 碰撞时都不成功
                            collision_count += 1
                            env.bs.rb_state[i] = -1  # -1 表示碰撞
                        else:
                            # 666表示未分配，否则是占用该RB的UE ID
                            env.bs.rb_state[i] = np.argmax(allocation[:, i]) if allocation[:, i].sum() > 0 else 666
                    
                    episode_collisions += collision_count
                    env.bs.N_colli.append(collision_count)  # 更新碰撞计数
                    
                    # 更新环境状态(手动处理传输)
                    for ue_id, ue in enumerate(env.ues):
                        n_rbg = np.sum(allocation[ue_id])
                        tbs = n_rbg * env.bs.n_sc * env.bs.n_symb * ue.spec_eff
                        bits_to_send = min(ue.buffer, tbs)
                        
                        # 更新RBG统计
                        ue.ep_tot_rbgs += n_rbg
                        
                        # 传输成功判定
                        if np.random.rand() > env.tbl_err:
                            env.bs.Recv[ue.id].append(bits_to_send)
                            ue.rx_bits.append(bits_to_send)
                        else:
                            env.bs.Recv[ue.id].append(0)
                            ue.rx_bits.append(0)
                        
                        ue.remove_bits(bits_to_send)
                        ue.update_channel_state()
                        ue.arrival(env.episode_step)
                        
                        # 更新UE历史记录
                        ue.update_history(env.bs.rb_state, allocation[ue_id])
                    
                    # 更新BS历史记录
                    current_ue_needs = [
                        min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), env.M) 
                        for ue in env.ues
                    ]
                    env.bs.update_history(ue_needs=current_ue_needs, bs_action=bs_act_proc)
                    
                    env.episode_step += 1
                    done = env.episode_step >= env.T
                    
                    # 更新观测
                    if not done:
                        others_state = [
                            min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), env.M) 
                            for ue in env.ues
                        ]
                        cur_state_text['bs_obs'] = env.bs.get_observation(
                            ucm_all=ue_actions_proc,
                            dcm_all=bs_act_proc,
                            language=True,
                            current_goal="Maximize Total Throughput",
                            timestep=env.episode_step
                        )
            
            # 计算本episode的性能指标
            total_bits = sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
            throughput_mbps = total_bits / env.T / env.TTI / 1e6
            
            goodput_per_ue = [
                np.sum(bitlist) / env.T / env.TTI / 1e6 
                for bitlist in env.bs.Recv.values()
            ]
            
            rbg_per_ue = np.array([ue.ep_tot_rbgs for ue in env.ues])
            fairness_index = (np.sum(rbg_per_ue)**2) / (1e-3 + total_ue * np.sum(rbg_per_ue**2))
            
            collision_rate = episode_collisions / (env.T * env.M)
            
            # 存储结果
            results[case["name"]]["throughput"].append(throughput_mbps)
            results[case["name"]]["fairness"].append(fairness_index)
            results[case["name"]]["collision_rate"].append(collision_rate)
            results[case["name"]]["goodput_per_ue"].append(goodput_per_ue)
    
    return results

def print_and_save_results(results, save_dir="test_results"):
    """打印并保存测试结果"""
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("HETEROGENEOUS UE TEST RESULTS")
    print("="*80)
    
    summary = []
    
    for case_name, metrics in results.items():
        avg_throughput = np.mean(metrics["throughput"])
        std_throughput = np.std(metrics["throughput"])
        avg_fairness = np.mean(metrics["fairness"])
        std_fairness = np.std(metrics["fairness"])
        avg_collision = np.mean(metrics["collision_rate"])
        std_collision = np.std(metrics["collision_rate"])
        
        print(f"\n{case_name}:")
        print(f"  Throughput: {avg_throughput:.3f} ± {std_throughput:.3f} Mbps")
        print(f"  Fairness Index: {avg_fairness:.3f} ± {std_fairness:.3f}")
        print(f"  Collision Rate: {avg_collision:.3f} ± {std_collision:.3f}")
        
        # 计算每个UE的平均吞吐量
        avg_goodput_per_ue = np.mean(metrics["goodput_per_ue"], axis=0)
        print(f"  Goodput per UE: {[f'{g:.3f}' for g in avg_goodput_per_ue]}")
        
        summary.append({
            "case": case_name,
            "throughput": avg_throughput,
            "throughput_std": std_throughput,
            "fairness": avg_fairness,
            "fairness_std": std_fairness,
            "collision": avg_collision,
            "collision_std": std_collision
        })
        
    
    # 绘制对比图
    # plot_comparison(results, save_dir)
    
    # print(f"\nResults saved to {save_dir}/")

def plot_comparison(results, save_dir):
    """绘制性能对比图"""
    case_names = list(results.keys())
    short_names = ["Full Game", "3+2", "1+4", "Baseline"]
    
    throughputs = [np.mean(results[name]["throughput"]) for name in case_names]
    fairness_indices = [np.mean(results[name]["fairness"]) for name in case_names]
    collision_rates = [np.mean(results[name]["collision_rate"]) for name in case_names]
    
    throughput_stds = [np.std(results[name]["throughput"]) for name in case_names]
    fairness_stds = [np.std(results[name]["fairness"]) for name in case_names]
    collision_stds = [np.std(results[name]["collision_rate"]) for name in case_names]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Throughput
    axes[0].bar(short_names, throughputs, yerr=throughput_stds, capsize=5, color='skyblue', edgecolor='black')
    axes[0].set_ylabel('Throughput (Mbps)')
    axes[0].set_title('System Throughput')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Fairness
    axes[1].bar(short_names, fairness_indices, yerr=fairness_stds, capsize=5, color='lightgreen', edgecolor='black')
    axes[1].set_ylabel('Fairness Index')
    axes[1].set_title('Fairness Index')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Collision Rate
    axes[2].bar(short_names, collision_rates, yerr=collision_stds, capsize=5, color='salmon', edgecolor='black')
    axes[2].set_ylabel('Collision Rate')
    axes[2].set_title('Collision Rate')
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'heterogeneous_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(1113)
    np.random.seed(1113)
    
    # 加载配置
    args = Config().parse_args()
    
    # 修改测试相关参数
    args.min_ues = 5
    args.max_ues = 5
    args.m = 5
    args.t_steps = 24  # 可以根据需要调整
    
    # 指定训练好的BS模型路径
    bs_model_path = args.load_bs_path
    
    # 运行测试
    results = test_heterogeneous_scenario(
        args=args,
        bs_model_path=bs_model_path,
        num_eval_episodes=3  # 每个case运行3个episode
    )
    
    # 打印并保存结果
    print_and_save_results(results, save_dir="heterogeneous_ues")
    
    print("\n✓ Heterogeneous UE testing completed!")