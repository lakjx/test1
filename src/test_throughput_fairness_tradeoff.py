import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from env_core import UplinkEnvironment
from agent import Agent
from config import Config
from accelerate import Accelerator
from tqdm import tqdm


class TradeoffEnvironment(UplinkEnvironment):
    def __init__(self, spec_eff_list, *args, **kwargs):
        """
        spec_eff_list: list of float, 每个UE的固定频谱效率
        """
        self.spec_eff_list = spec_eff_list
        super().__init__(*args, **kwargs)
    
    def reset(self, multi_obj=False, no_commun_mode=False):
        result = super().reset(multi_obj, no_commun_mode, tradeoff_test = True)
        
        # 为每个UE设置固定的频谱效率，并禁用动态更新
        for i, ue in enumerate(self.ues):
            if i < len(self.spec_eff_list):
                ue.spec_eff = self.spec_eff_list[i]
                # 保存原始的update_channel_state方法
                ue._original_update_channel_state = ue.update_channel_state
                # 重写update_channel_state为空操作，保持频谱效率固定
                ue.update_channel_state = lambda: None
                ue.buffer = 30000
        return result


def greedy_policy(env, policy_type="max_weight"):
    """
    贪婪策略
    
    Args:
        env: 环境对象
        policy_type: str, "max_weight" 或 "round_robin"
    
    Returns:
        action_text: str, 格式为 "ue_id,ue_id,...,ue_id"，长度为M
    """
    if policy_type == "round_robin":
        return round_robin_policy(env)
    elif policy_type == "max_weight":
        return max_weight_policy(env)
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")


def max_weight_policy(env):
    """
    Max Weight策略：根据权重（spec_eff）按比例分配RB
    
    Returns:
        action_text: str, 格式为 "ue_id,ue_id,...,ue_id"，长度为M
    """
    # 计算每个UE的权重：buffer × spec_eff
    weights = []
    for ue in env.ues:
        weight =  ue.spec_eff
        weights.append(weight)
    
    weights = np.array(weights)
    total_weight = np.sum(weights)
    
    # # 如果总权重为0（所有UE都没数据），随机分配
    # if total_weight < 1e-6:
    #     action = [str(np.random.randint(0, env.U)) for _ in range(env.M)]
    #     action_text = ",".join(action)
    #     return action_text
    
    # 计算每个UE应该分配的RB数量（按权重比例）
    rb_allocation = (weights / total_weight * env.M).astype(int)
    
    # 处理四舍五入误差：确保总和等于M
    diff = env.M - np.sum(rb_allocation)
    if diff > 0:
        # 如果分配少了，给权重最大的UE补充
        sorted_indices = np.argsort(weights)[::-1]
        for i in range(diff):
            rb_allocation[sorted_indices[i % env.U]] += 1
    elif diff < 0:
        # 如果分配多了，从权重最小的UE减少
        sorted_indices = np.argsort(weights)
        for i in range(-diff):
            if rb_allocation[sorted_indices[i % env.U]] > 0:
                rb_allocation[sorted_indices[i % env.U]] -= 1
    
    # 构造动作文本：按照分配的RB数量为每个UE分配相应的RB
    action = []
    for ue_id in range(env.U):
        action.extend([str(ue_id)] * rb_allocation[ue_id])
    
    # 随机打乱以避免总是给同一个UE分配前面的RB
    np.random.shuffle(action)
    
    action_text = ",".join(action)
    
    return action_text


def round_robin_policy(env):
    """
    Round Robin策略：轮流将所有RB分配给一个UE
    每个时刻把所有资源都分配给一个UE，按顺序轮流
    这是最公平的策略，但吞吐量可能较低（因为可能分配给信道差的UE）
    
    Returns:
        action_text: str, 格式为 "ue_id,ue_id,...,ue_id"，长度为M
    """
    # 使用环境的episode_step作为轮转依据
    if not hasattr(env, '_rr_counter'):
        env._rr_counter = 0
    
    # 选择当前轮次的UE
    selected_ue = env._rr_counter % env.U
    env._rr_counter += 1
    
    # 所有RB都分配给选中的UE
    action = [str(selected_ue)] * env.M
    action_text = ",".join(action)
    
    return action_text


def proportional_fair_policy(env):
    """
    比例公平（Proportional Fair）策略：平衡吞吐率和公平性
    - 计算每个UE的优先级: priority = spec_eff / avg_throughput
    - 每个RB分配给优先级最高的UE（标准PF）
    - 使用时间窗口平均来平滑历史吞吐率
    
    Returns:
        action_text: str, 格式为 "ue_id,ue_id,...,ue_id"，长度为M
    """
    # 初始化历史平均吞吐率（使用spec_eff作为初始值更合理）
    if not hasattr(env, '_pf_avg_throughput'):
        # 初始化为各自的spec_eff，避免一开始就偏向低spec_eff的UE
        env._pf_avg_throughput = np.array([ue.spec_eff for ue in env.ues])
        env._pf_alpha = 0.9  # 时间窗口平滑系数
    
    # 计算当前每个UE的瞬时速率（基于spec_eff）
    instant_rates = np.array([ue.spec_eff for ue in env.ues])
    
    # 计算比例公平优先级: r_i(t) / R_i(t)
    priorities = instant_rates / (env._pf_avg_throughput + 1e-6)
    
    # 标准PF：所有RB都分配给优先级最高的UE
    best_ue = np.argmax(priorities)
    action = [str(best_ue)] * env.M
    action_text = ",".join(action)
    
    # 更新历史平均吞吐率（只更新被选中的UE）
    # 被选中的UE获得了M个RB的传输机会
    current_throughput = np.zeros(env.U)
    current_throughput[best_ue] = env.M * instant_rates[best_ue]
    
    # EWMA更新：R_i(t+1) = α * R_i(t) + (1-α) * r_i(t)
    env._pf_avg_throughput = (env._pf_alpha * env._pf_avg_throughput + 
                              (1 - env._pf_alpha) * current_throughput)
    
    return action_text


def slotted_aloha_policy(env):
    """
    Slotted ALOHA策略：每个UE根据传输概率决定是否在某个RB上传输
    - 初始传输概率：0.5
    - 碰撞后：p *= 0.95 (退避)
    - 成功传输后：p = 0.5 (恢复)
    
    注意：这是一个纯竞争协议，每个UE在所有RB上都可能尝试传输
    
    Returns:
        action_text: str, 格式为 "ue_id,ue_id,...,ue_id"，长度为M
    """
    # 初始化每个UE的传输概率
    if not hasattr(env, '_aloha_probs'):
        env._aloha_probs = [0.5] * env.U
    
    # 每个UE独立决定在哪些RB上传输（每个UE可以在多个RB上传输）
    ue_rb_decisions = np.zeros((env.U, env.M), dtype=int)
    for ue_id in range(env.U):
        for rb_id in range(env.M):
            # 每个RB独立决定是否传输
            if np.random.rand() < env._aloha_probs[ue_id]:
                ue_rb_decisions[ue_id, rb_id] = 1
    
    # 检测碰撞并构造动作
    action = []
    ue_success_count = [0] * env.U  # 记录每个UE成功传输的RB数
    ue_collision_count = [0] * env.U  # 记录每个UE发生碰撞的RB数
    
    for rb_id in range(env.M):
        transmitting_ues = np.where(ue_rb_decisions[:, rb_id] == 1)[0]
        if len(transmitting_ues) == 0:
            # 没有UE传输，RB空闲（浪费）
            # 为了兼容环境，随机分配一个UE但传输0数据
            action.append(str(np.random.randint(0, env.U)))
        elif len(transmitting_ues) == 1:
            # 成功传输
            ue_id = transmitting_ues[0]
            action.append(str(ue_id))
            ue_success_count[ue_id] += 1
        else:
            # 碰撞，所有参与的UE都失败
            # 为了兼容环境，随机选一个（但实际上是碰撞）
            action.append(str(transmitting_ues[0]))
            for ue_id in transmitting_ues:
                ue_collision_count[ue_id] += 1
    
    # 更新传输概率
    for ue_id in range(env.U):
        if ue_collision_count[ue_id] > 0:
            # 有碰撞，退避
            env._aloha_probs[ue_id] *= 0.95
            env._aloha_probs[ue_id] = max(env._aloha_probs[ue_id], 0.01)
        elif ue_success_count[ue_id] > 0:
            # 有成功传输，恢复
            env._aloha_probs[ue_id] = 0.5
    
    action_text = ",".join(action)
    return action_text


def test_policy(args, policy_type="max_weight", bs_model_path=None, num_eval_episodes=10):
    """
    测试单个策略的性能
    
    Args:
        args: 配置参数
        policy_type: str, 策略类型 ("max_weight", "round_robin", "proportional_fair", "slotted_aloha", "llm_model")
        bs_model_path: BS模型路径 (仅当policy_type="llm_model"时需要)
        num_eval_episodes: int, 评估回合数
    
    Returns:
        results: dict, 测试结果 {"throughput": [...], "fairness": [...]}
    """
    
    # 初始化Accelerator和agent（仅LLM模型需要）
    bs_agent = None
    if policy_type == "llm_model":
        if bs_model_path is None:
            raise ValueError("bs_model_path is required for llm_model policy")
        accelerator = Accelerator()
        print(f"Loading BS model from {bs_model_path}...")
        bs_agent = Agent(args, name="BS", accelerator=accelerator)
        bs_agent.load_model(bs_model_path)
        bs_agent.actor_model.eval()
        bs_agent.value_model.eval()
    
    # 定义频谱效率差异
    spec_eff_list = [0.45, 1.0, 0.85, 2.0, 0.15]  
    
    # 存储结果
    results = {
        "throughput": [],
        "fairness": [],
    }
    
    # 进行测试
    print(f"\n{'='*60}")
    print(f"Testing {policy_type.upper()}")
    print(f"{'='*60}")
    
    for episode in tqdm(range(num_eval_episodes), desc=f"{policy_type}"):
            # 创建环境（所有UE的p_a=1.0）
            env = TradeoffEnvironment(
                spec_eff_list=spec_eff_list,
                min_ues=5,
                max_ues=5,
                M=5,
                T_steps=args.t_steps,
                TTI=args.tti,
                buffer_size=10e9,
                L_sdu=args.l_sdu,
                p_a=[0.0] * 5, 
                tbl_error_rate=args.tbl_error_rate,
                cbl_error_rate=args.cbl_error_rate,
                scheduling="ai",
                language=True
            )
            
            cur_state_text, _ = env.reset()
            done = False
            
            while not done:
                # 根据策略类型选择动作
                if policy_type == "llm_model":
                    with torch.no_grad():
                        bs_action_info = bs_agent.select_action(
                            [cur_state_text['bs_obs']],
                            constraint_type="bs_ids",
                            M=env.M,
                            max_ue_id=env.U,
                            is_eval=True
                        )
                        bs_action_text = bs_action_info['action_text']
                        bs_action_text = bs_action_text[0] if isinstance(bs_action_text, list) else bs_action_text
                elif policy_type == "max_weight":
                    bs_action_text = max_weight_policy(env)
                elif policy_type == "round_robin":
                    bs_action_text = round_robin_policy(env)
                elif policy_type == "proportional_fair":
                    bs_action_text = proportional_fair_policy(env)
                elif policy_type == "slotted_aloha":
                    bs_action_text = slotted_aloha_policy(env)
                else:
                    raise ValueError(f"Unknown policy type: {policy_type}")
                
                # 处理动作
                bs_action_str = bs_action_text[0] if isinstance(bs_action_text, list) else bs_action_text
                bs_act_proc = [int(x.strip()) for x in bs_action_str.strip().strip(',').split(',') if x.strip()]
                
                # UE遵循BS指令
                ue_actions_proc = []
                for ue_id in range(5):
                    ue_bitmap = [1 if bs_act_proc[rb_idx] == ue_id else 0 for rb_idx in range(env.M)]
                    ue_actions_proc.append(ue_bitmap)
                
                # 计算分配和碰撞
                allocation = np.array(ue_actions_proc)
                
                # 更新BS的rb_state
                env.bs.rb_state = np.zeros(env.M, dtype=np.int32)
                collision_count = 0
                for i in range(env.M):
                    if allocation[:, i].sum() > 1:
                        env.bs.rb_state[i] = -1  # 碰撞
                        collision_count += 1
                    else:
                        allocated_ue = np.where(allocation[:, i] == 1)[0]
                        env.bs.rb_state[i] = allocated_ue[0] if len(allocated_ue) > 0 else -1
                
                env.bs.N_colli.append(collision_count)
                
                # 更新环境状态
                for ue_id, ue in enumerate(env.ues):
                    n_rbg = np.sum(allocation[ue_id])
                    tbs = n_rbg * env.bs.n_sc * env.bs.n_symb * ue.spec_eff
                    bits_to_send = min(ue.buffer, tbs)
                    
                    ue.ep_tot_rbgs += n_rbg
                    
                    # 记录传输比特数
                    ue.tx_bits.append(bits_to_send)
                    
                    # 传输成功判定
                    successfully_transmitted = 0
                    if np.random.rand() > env.tbl_err:
                        successfully_transmitted = bits_to_send
                        ue.rx_bits.append(successfully_transmitted)
                        # 更新BS的Recv记录
                        env.bs.Recv[ue_id].append(successfully_transmitted)
                    else:
                        ue.rx_bits.append(0)
                        env.bs.Recv[ue_id].append(0)
                    
                    # 从buffer中移除bits
                    ue.remove_bits(bits_to_send)
                    ue.update_channel_state()
                    
                    # 数据到达（需要传递episode_step）
                    ue.arrival(env.episode_step)
                
                # 更新BS历史记录
                current_ue_needs = [
                    min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), env.M) 
                    for ue in env.ues
                ]
                env.bs.update_history(ue_needs=current_ue_needs, bs_action=bs_act_proc)
                
                env.episode_step += 1
                done = env.episode_step >= env.T
                
                if not done:
                    # 获取下一个状态
                    bs_obs = env.bs.get_observation(None, None, language=True, timestep=env.episode_step)
                    cur_state_text = {'bs_obs': bs_obs, 'ue_obs': []}
            
            # 计算性能指标
            total_bits = sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
            throughput_mbps = total_bits / env.T / env.TTI / 1e6
            
            rbg_per_ue = np.array([ue.ep_tot_rbgs for ue in env.ues])
            fairness_index = (np.sum(rbg_per_ue)**2) / (1e-3 + 5 * np.sum(rbg_per_ue**2))
            
            # 添加调试信息：显示每个UE的频谱效率和分配的RBG数量
            if episode == 0:  # 只在第一个episode打印
                print(f"  Episode {episode}: {policy_type}")
                print(f"    Spec Eff: {[f'{ue.spec_eff:.2f}' for ue in env.ues]}")
                print(f"    RBGs allocated: {rbg_per_ue.tolist()}")
                print(f"    Throughput: {throughput_mbps:.3f} Mbps, Fairness: {fairness_index:.3f}")
            
            # 存储结果
            results["throughput"].append(throughput_mbps)
            results["fairness"].append(fairness_index)
    
    return results


def print_results(all_results):
    """打印测试结果"""
    print("\n" + "="*80)
    print("THROUGHPUT-FAIRNESS TRADE-OFF RESULTS")
    print("="*80)
    print("\nSpectrum Efficiency: UE0=0.45, UE1=1.0, UE2=0.85, UE3=2.0, UE4=0.15")
    print("Packet Arrival Rate: p_a = 0.0 for all UEs (fixed buffer)")
    print("\n" + "-"*80)
    print(f"{'Policy':<35} {'Throughput (Mbps)':<25} {'Fairness Index (JFI)':<25}")
    print("-"*80)
    
    for policy_name, metrics in all_results.items():
        throughput_mean = np.mean(metrics['throughput'])
        throughput_std = np.std(metrics['throughput'])
        fairness_mean = np.mean(metrics['fairness'])
        fairness_std = np.std(metrics['fairness'])
        
        print(f"{policy_name:<35} "
              f"{throughput_mean:>10.3f} ± {throughput_std:<8.3f}  "
              f"{fairness_mean:>10.3f} ± {fairness_std:<8.3f}")
    
    print("="*80 + "\n")





if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(1113)
    np.random.seed(1113)
    os.environ["CUDA_VISIBLE_DEVICES"] = '2'
    args = Config().parse_args()
    
    # 修改测试相关参数
    args.min_ues = 5
    args.max_ues = 5
    args.m = 5
    args.t_steps = 24
    args.llm_model_path = '/home/zj-xz/data_trx/Llama-3.2-1B'
    args.tokenizer_path = '/home/zj-xz/data_trx/Llama-3.2-1B'
    
    # 定义模型路径和对应的超参数
    model_configs = [
        ("LLM (α_th=1.0, α_fair=0.0)", '/home/zj-xz/data_trx/checkpoints/tradeoff_alpha_th1.0_fair0.0/final_model'),
        ("LLM (α_th=1.0, α_fair=0.2)", '/home/zj-xz/data_trx/checkpoints/tradeoff_alpha_th1.0_fair0.2/episode_800'),
        ("LLM (α_th=1.0, α_fair=0.3)", '/home/zj-xz/data_trx/checkpoints/tradeoff_alpha_th1.0_fair0.3/episode_1000'),
        ("LLM (α_th=1.0, α_fair=0.4)", '/home/zj-xz/data_trx/checkpoints/tradeoff_alpha_th1.0_fair0.4/episode_1300'),
        ("LLM (α_th=1.0, α_fair=0.5)", '/home/zj-xz/data_trx/checkpoints/tradeoff_alpha_th1.0_fair0.5/episode_1300'),
    ]
    
    num_eval_episodes = 3
    
    # 存储所有结果
    all_results = {}
    
    # 1. 测试基线算法
    print("\n" + "="*80)
    print("TESTING BASELINE ALGORITHMS")
    print("="*80)
    
    # Max Weight
    print("\nTesting Max Weight...")
    results_mw = test_policy(args, policy_type="max_weight", num_eval_episodes=num_eval_episodes)
    all_results['Max Weight'] = results_mw
    
    # Round Robin
    print("\nTesting Round Robin...")
    results_rr = test_policy(args, policy_type="round_robin", num_eval_episodes=num_eval_episodes)
    all_results['Round Robin'] = results_rr
    
    # # Proportional Fair
    # print("\nTesting Proportional Fair...")
    # results_pf = test_policy(args, policy_type="proportional_fair", num_eval_episodes=num_eval_episodes)
    # all_results['Proportional Fair'] = results_pf
    
    # Slotted ALOHA
    print("\nTesting Slotted ALOHA...")
    results_aloha = test_policy(args, policy_type="slotted_aloha", num_eval_episodes=num_eval_episodes)
    all_results['Slotted ALOHA'] = results_aloha
    
    # 2. 测试不同超参数的LLM模型
    print("\n" + "="*80)
    print("TESTING LLM MODELS WITH DIFFERENT HYPERPARAMETERS")
    print("="*80)
    
    for model_name, model_path in model_configs:
        print(f"\nTesting {model_name}...")
        try:
            results = test_policy(
                args, 
                policy_type="llm_model",
                bs_model_path=model_path,
                num_eval_episodes=num_eval_episodes
            )
            all_results[model_name] = results
        except Exception as e:
            print(f"  Warning: Failed to load model {model_name}: {e}")
            print(f"  Skipping this model...")
    
    # 3. 打印结果
    print_results(all_results)
    
    
    print("\n✓ Throughput-Fairness Trade-off Testing Completed!")

