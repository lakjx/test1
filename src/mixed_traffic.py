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

class TrafficPattern:
    """定义不同的流量模式"""
    def __init__(self, pattern_type, **kwargs):
        self.pattern_type = pattern_type
        self.params = kwargs
        
        # 用于ON-OFF模型
        self.on_off_state = 'OFF'  # 'ON' or 'OFF'
        self.on_off_timer = 0
        
        # 用于周期性流量
        self.periodic_counter = 0
        
    def generate_arrival(self, current_step, L_sdu):
        """根据流量模式生成数据包到达"""
        if self.pattern_type == 'bernoulli':
            # 伯努利到达
            p_a = self.params.get('p_a', 0.5)
            if np.random.rand() < p_a:
                return np.random.choice(L_sdu)
            return 0
            
        elif self.pattern_type == 'on_off':
            # ON-OFF模型：每隔一定周期突发多个数据包（一次性到达）
            burst_size = self.params.get('burst_size', 3)  # 每次突发的数据包数量
            burst_period = self.params.get('burst_period', 5)  # 突发周期（OFF duration）
            
            self.on_off_timer += 1
            if self.on_off_timer >= burst_period:
                self.on_off_timer = 0
                # 突发时刻：一次性到达多个数据包
                total_burst = sum([np.random.choice(L_sdu) for _ in range(burst_size)])
                return total_burst
            return 0
                
        elif self.pattern_type == 'periodic':
            # 周期性流量：每3 slot来一个数据包
            period = self.params.get('period', 3)
            self.periodic_counter += 1
            if self.periodic_counter >= period:
                self.periodic_counter = 0
                return np.random.choice(L_sdu)
            return 0
        
        return 0

class MixedTrafficEnvironment(UplinkEnvironment):
    """支持混合流量模式的环境"""
    def __init__(self, traffic_patterns, *args, **kwargs):
        """
        traffic_patterns: list of TrafficPattern objects, one per UE
        """
        self.traffic_patterns = traffic_patterns
        super().__init__(*args, **kwargs)
        
    def reset(self, multi_obj=False, no_commun_mode=False):
        result = super().reset(multi_obj, no_commun_mode)
        
        # 为每个UE设置流量模式
        for i, ue in enumerate(self.ues):
            if i < len(self.traffic_patterns):
                ue.traffic_pattern = self.traffic_patterns[i]
            else:
                # 默认使用伯努利流量
                ue.traffic_pattern = TrafficPattern('bernoulli', p_a=0.55)
            
            # 初始化延迟追踪（确保这些列表存在）
            if not hasattr(ue, 'packet_arrival_times'):
                ue.packet_arrival_times = []
            if not hasattr(ue, 'packet_sizes'):
                ue.packet_sizes = []
            ue.packet_delays = []  # 记录每个数据包的延迟
            ue.queue_lengths = []  # 记录每个时隙的队列长度
        
        return result
    
    def step(self, ue_actions, bs_actions, ue_agent=None, no_commun_mode=False):
        # 使用自定义的到达模式替换原始的arrival()
        for ue in self.ues:
            ue.update_channel_state()
            # 使用流量模式生成到达
            new_arrival = ue.traffic_pattern.generate_arrival(self.episode_step, self.L_sdu)
            if new_arrival > 0:
                ue.buffer = min(ue.buffer + new_arrival, ue.buffer_size)
                ue.packet_arrival_times.append(self.episode_step)
                ue.packet_sizes.append(new_arrival)
            
            # 记录队列长度
            ue.queue_lengths.append(ue.buffer)
        
        # 调用父类的step，但跳过arrival部分
        # 我们需要临时保存原始的arrival方法
        original_arrivals = []
        for ue in self.ues:
            original_arrivals.append(ue.arrival)
            ue.arrival = lambda x: None  # 临时禁用arrival
        
        # 执行step
        step_info = super().step(ue_actions, bs_actions, ue_agent, no_commun_mode)
        
        # 恢复arrival方法
        for i, ue in enumerate(self.ues):
            ue.arrival = original_arrivals[i]
        
        # 计算延迟（对于成功传输的数据包）
        for ue in self.ues:
            if ue.rx_bits and ue.rx_bits[-1] > 0:
                # 如果有数据包被成功传输
                transmitted_bits = ue.rx_bits[-1]
                
                # 计算有多少个完整数据包被传输（FIFO）
                remaining = transmitted_bits
                packets_transmitted = 0
                temp_arrival_times = ue.packet_arrival_times.copy()
                
                for i, packet_size in enumerate(ue.packet_sizes[:]):
                    if remaining >= packet_size:
                        # 完整数据包被传输
                        delay = self.episode_step - temp_arrival_times[i]
                        ue.packet_delays.append(delay)
                        remaining -= packet_size
                        packets_transmitted += 1
                    else:
                        break
        
        return step_info

def calculate_delay_metrics(ues):
    """计算延迟相关指标"""
    all_delays = []
    for ue in ues:
        all_delays.extend(ue.packet_delays)
    
    if not all_delays:
        return {
            'avg_delay': 0,
            'tail_latency_95': 0,
            'tail_latency_99': 0,
            'max_delay': 0
        }
    
    all_delays = np.array(all_delays)
    
    return {
        'avg_delay': np.mean(all_delays),  # 平均延迟（单位：slot）
        'tail_latency_95': np.percentile(all_delays, 95),  # 95%分位延迟
        'tail_latency_99': np.percentile(all_delays, 99),  # 99%分位延迟
        'max_delay': np.max(all_delays)  # 最大延迟
    }

def calculate_queue_stability(ues, T, L_pdu):
    """
    计算队列稳定性指标
    - avg_queue_length: 平均队列长度（PDU数目）
    - queue_variance: 队列长度方差（衡量稳定性）
    """
    all_queue_lengths_pdu = []
    
    for ue in ues:
        # 将队列长度从bits转换为PDU数目
        queue_lengths_pdu = [q / L_pdu for q in ue.queue_lengths]
        all_queue_lengths_pdu.extend(queue_lengths_pdu)
    
    if not all_queue_lengths_pdu:
        return {
            'avg_queue_length': 0,
            'queue_variance': 0,
            'queue_std': 0
        }
    
    all_queue_lengths_pdu = np.array(all_queue_lengths_pdu)
    
    return {
        'avg_queue_length': np.mean(all_queue_lengths_pdu),  # 平均队列长度（PDU数目）
        'queue_variance': np.var(all_queue_lengths_pdu),  # 队列方差
        'queue_std': np.std(all_queue_lengths_pdu),  # 队列标准差
        'max_queue_length': np.max(all_queue_lengths_pdu)  # 最大队列长度
    }

def calculate_packet_arrival_rate(ues, T):
    """
    计算包丢失率和到达统计
    - packet_loss_rate: 由于队列溢出导致的包丢失率
    - total_arrived_packets: 总到达包数
    - successfully_transmitted_packets: 成功传输包数
    """
    total_arrived = 0
    total_transmitted = 0
    total_in_queue = 0
    
    for ue in ues:
        # 成功传输的包
        total_transmitted += len(ue.packet_delays)
        # 还在队列中的包
        total_in_queue += len(ue.packet_sizes)
    
    # 总到达 = 已传输 + 队列中
    total_arrived = total_transmitted + total_in_queue
    
    # 计算成功传输率（与丢包率相反）
    if total_arrived > 0:
        success_rate = total_transmitted / total_arrived
        # 注意：这里的"loss"主要指还未传输的包（在队列中）
        # 在实际系统中，这些包可能由于超时或队列溢出而丢失
        packet_loss_rate = 1.0 - success_rate
    else:
        packet_loss_rate = 0.0
        success_rate = 1.0
    
    return {
        'packet_loss_rate': packet_loss_rate,
        'packet_success_rate': success_rate,
        'total_arrived': total_arrived,
        'total_transmitted': total_transmitted,
        'avg_packets_per_slot': total_arrived / T if T > 0 else 0
    }

def test_mixed_traffic_scenario(args, bs_model_path, num_eval_episodes=10):
    """
    测试混合流量场景
    """
    
    # 定义测试用例
    test_cases = [
        {
            "name": "Case 1: 5 Bernoulli (p=0.5)",
            "traffic_patterns": [
                TrafficPattern('bernoulli', p_a=0.55) for _ in range(5)
            ]
        },
        {
            "name": "Case 2: 3 Bernoulli + 2 Periodic",
            "traffic_patterns": [
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('periodic', period=3),
                TrafficPattern('periodic', period=3),
            ]
        },
        {
            "name": "Case 3: 3 Bernoulli + 2 ON-OFF",
            "traffic_patterns": [
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('on_off', burst_size=3, burst_period=5),
                TrafficPattern('on_off', burst_size=3, burst_period=5),
            ]
        },
        {
            "name": "Case 4: 3 Bernoulli + 1 Periodic + 1 ON-OFF",
            "traffic_patterns": [
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('bernoulli', p_a=0.55),
                TrafficPattern('periodic', period=3),
                TrafficPattern('on_off', burst_size=3, burst_period=5),
            ]
        },
    ]
    
    # 初始化Accelerator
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
        "avg_delay": [],
        "tail_latency_95": [],
        "tail_latency_99": [],
        "max_delay": [],  # 最大延迟
        "avg_queue_length": [],
        "queue_std": [],
        "max_queue_length": [],  # 最大队列长度
        "packet_loss_rate": [],  # 包丢失率
        "packet_success_rate": [],  # 包成功传输率
    } for case in test_cases}
    
    # 对每个case进行测试
    for case in test_cases:
        print(f"\n{'='*60}")
        print(f"Testing: {case['name']}")
        print(f"{'='*60}")
        
        # 打印流量模式信息
        for i, pattern in enumerate(case['traffic_patterns']):
            print(f"  UE {i}: {pattern.pattern_type}, params: {pattern.params}")
        
        for episode in tqdm(range(num_eval_episodes), desc=f"Evaluating {case['name']}"):
            # 创建混合流量环境
            env = MixedTrafficEnvironment(
                traffic_patterns=case['traffic_patterns'],
                min_ues=5,
                max_ues=5,
                M=5,
                T_steps=args.t_steps,
                TTI=args.tti,
                buffer_size=10e9,
                L_sdu=args.l_sdu,
                p_a=[0.5] * 5,  # 这个参数不会被使用，因为我们用traffic_pattern
                tbl_error_rate=args.tbl_error_rate,
                cbl_error_rate=args.cbl_error_rate,
                scheduling="ai",
                language=True
            )
            
            cur_state_text, _ = env.reset()
            done = False
            
            # 确保所有UE的packet追踪列表都已初始化
            for ue in env.ues:
                if not hasattr(ue, 'packet_arrival_times'):
                    ue.packet_arrival_times = []
                if not hasattr(ue, 'packet_sizes'):
                    ue.packet_sizes = []
                if not hasattr(ue, 'packet_delays'):
                    ue.packet_delays = []
                if not hasattr(ue, 'queue_lengths'):
                    ue.queue_lengths = []
            
            episode_collisions = 0
            
            with torch.no_grad():
                while not done:
                    # BS决策
                    bs_action_info = bs_agent.select_action(
                        [cur_state_text['bs_obs']],
                        constraint_type="bs_ids",
                        M=env.M,
                        max_ue_id=5,
                        is_eval=True
                    )
                    bs_action_text = bs_action_info['action_text']
                    bs_action_str = bs_action_text[0] if isinstance(bs_action_text, list) else bs_action_text
                    bs_act_proc = [int(x.strip()) for x in bs_action_str.strip().strip(',').split(',') if x.strip()]
                    
                    # UE遵循BS指令
                    ue_actions_proc = []
                    for ue_id in range(5):
                        ue_bitmap = [1 if bs_act_proc[rb_idx] == ue_id else 0 for rb_idx in range(env.M)]
                        ue_actions_proc.append(ue_bitmap)
                    
                    # 计算分配和碰撞
                    allocation = np.array(ue_actions_proc)
                    
                    # 更新BS的rb_state（非常重要！）
                    env.bs.rb_state = np.zeros(env.M, dtype=np.int32)
                    collision_count = 0
                    for i in range(env.M):
                        if allocation[:, i].sum() > 1:
                            allocation[:, i] = 0
                            collision_count += 1
                            env.bs.rb_state[i] = -1  # -1 表示碰撞
                        else:
                            # 666表示未分配，否则是占用该RB的UE ID
                            env.bs.rb_state[i] = np.argmax(allocation[:, i]) if allocation[:, i].sum() > 0 else 666
                    
                    episode_collisions += collision_count
                    env.bs.N_colli.append(collision_count)  # 更新碰撞计数
                    
                    # 更新环境状态
                    for ue_id, ue in enumerate(env.ues):
                        n_rbg = np.sum(allocation[ue_id])
                        tbs = n_rbg * env.bs.n_sc * env.bs.n_symb * ue.spec_eff
                        bits_to_send = min(ue.buffer, tbs)
                        
                        ue.ep_tot_rbgs += n_rbg
                        
                        # 传输成功判定
                        successfully_transmitted = 0
                        if np.random.rand() > env.tbl_err:
                            env.bs.Recv[ue.id].append(bits_to_send)
                            ue.rx_bits.append(bits_to_send)
                            successfully_transmitted = bits_to_send
                        else:
                            env.bs.Recv[ue.id].append(0)
                            ue.rx_bits.append(0)
                        
                        # 计算延迟（对于成功传输的数据包）- 在移除bits之前
                        if successfully_transmitted > 0:
                            remaining = successfully_transmitted
                            
                            # FIFO处理：从队列头部开始计算延迟
                            packets_to_remove = 0
                            for i in range(len(ue.packet_sizes)):
                                if remaining >= ue.packet_sizes[i]:
                                    delay = env.episode_step - ue.packet_arrival_times[i]
                                    ue.packet_delays.append(delay)
                                    remaining -= ue.packet_sizes[i]
                                    packets_to_remove += 1
                                else:
                                    break
                            
                            # 移除已传输的数据包记录
                            ue.packet_arrival_times = ue.packet_arrival_times[packets_to_remove:]
                            ue.packet_sizes = ue.packet_sizes[packets_to_remove:]
                        
                        # 从buffer中移除bits
                        ue.remove_bits(bits_to_send)
                        ue.update_channel_state()
                        
                        # 使用流量模式生成到达
                        new_arrival = ue.traffic_pattern.generate_arrival(env.episode_step, env.L_sdu)
                        if new_arrival > 0:
                            ue.buffer = min(ue.buffer + new_arrival, ue.buffer_size)
                            ue.packet_arrival_times.append(env.episode_step)
                            ue.packet_sizes.append(new_arrival)
                        
                        # 记录队列长度（在所有更新之后）
                        ue.queue_lengths.append(ue.buffer)
                        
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
            
            # 计算性能指标
            total_bits = sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
            throughput_mbps = total_bits / env.T / env.TTI / 1e6
            
            rbg_per_ue = np.array([ue.ep_tot_rbgs for ue in env.ues])
            fairness_index = (np.sum(rbg_per_ue)**2) / (1e-3 + 5 * np.sum(rbg_per_ue**2))
            
            # 计算延迟指标
            delay_metrics = calculate_delay_metrics(env.ues)
            
            # 计算队列稳定性指标（使用PDU数目）
            L_pdu = np.mean(env.L_sdu)  # 平均PDU大小
            queue_metrics = calculate_queue_stability(env.ues, env.T, L_pdu)
            
            # 计算包丢失率和传输统计
            packet_stats = calculate_packet_arrival_rate(env.ues, env.T)
            
            # 存储结果
            results[case["name"]]["throughput"].append(throughput_mbps)
            results[case["name"]]["fairness"].append(fairness_index)
            results[case["name"]]["avg_delay"].append(delay_metrics['avg_delay'])
            results[case["name"]]["tail_latency_95"].append(delay_metrics['tail_latency_95'])
            results[case["name"]]["tail_latency_99"].append(delay_metrics['tail_latency_99'])
            results[case["name"]]["max_delay"].append(delay_metrics['max_delay'])
            results[case["name"]]["avg_queue_length"].append(queue_metrics['avg_queue_length'])
            results[case["name"]]["queue_std"].append(queue_metrics['queue_std'])
            results[case["name"]]["max_queue_length"].append(queue_metrics['max_queue_length'])
            results[case["name"]]["packet_loss_rate"].append(packet_stats['packet_loss_rate'])
            results[case["name"]]["packet_success_rate"].append(packet_stats['packet_success_rate'])
    
    return results

def print_and_save_results(results, save_dir="mixed_traffic_results"):
    """打印并保存测试结果"""
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("MIXED TRAFFIC TEST RESULTS")
    print("="*80)
    
    summary = []
    
    for case_name, metrics in results.items():
        print(f"\n{case_name}:")
        print(f"  === Performance Metrics ===")
        print(f"  Throughput: {np.mean(metrics['throughput']):.3f} ± {np.std(metrics['throughput']):.3f} Mbps")
        print(f"  Fairness Index: {np.mean(metrics['fairness']):.3f} ± {np.std(metrics['fairness']):.3f}")
        
        print(f"\n  === Delay Metrics ===")
        print(f"  Avg Delay: {np.mean(metrics['avg_delay']):.2f} ± {np.std(metrics['avg_delay']):.2f} slots")
        print(f"  95th Percentile Latency: {np.mean(metrics['tail_latency_95']):.2f} ± {np.std(metrics['tail_latency_95']):.2f} slots")
        print(f"  99th Percentile Latency: {np.mean(metrics['tail_latency_99']):.2f} ± {np.std(metrics['tail_latency_99']):.2f} slots")
        print(f"  Max Delay: {np.mean(metrics['max_delay']):.2f} ± {np.std(metrics['max_delay']):.2f} slots")
        
        print(f"\n  === Queue Stability Metrics ===")
        print(f"  Avg Queue Length: {np.mean(metrics['avg_queue_length']):.2f} ± {np.std(metrics['avg_queue_length']):.2f} PDUs")
        print(f"  Queue Std Dev: {np.mean(metrics['queue_std']):.2f} ± {np.std(metrics['queue_std']):.2f} PDUs")
        print(f"  Max Queue Length: {np.mean(metrics['max_queue_length']):.2f} ± {np.std(metrics['max_queue_length']):.2f} PDUs")
        
        print(f"\n  === Packet Loss Metrics ===")
        print(f"  Packet Loss Rate: {np.mean(metrics['packet_loss_rate'])*100:.2f}% ± {np.std(metrics['packet_loss_rate'])*100:.2f}%")
        print(f"  Packet Success Rate: {np.mean(metrics['packet_success_rate'])*100:.2f}% ± {np.std(metrics['packet_success_rate'])*100:.2f}%")
        
        summary.append({
            "case": case_name,
            "throughput": float(np.mean(metrics['throughput'])),
            "throughput_std": float(np.std(metrics['throughput'])),
            "fairness": float(np.mean(metrics['fairness'])),
            "avg_delay": float(np.mean(metrics['avg_delay'])),
            "tail_latency_95": float(np.mean(metrics['tail_latency_95'])),
            "tail_latency_99": float(np.mean(metrics['tail_latency_99'])),
            "max_delay": float(np.mean(metrics['max_delay'])),
            "avg_queue_length": float(np.mean(metrics['avg_queue_length'])),
            "queue_std": float(np.mean(metrics['queue_std'])),
            "max_queue_length": float(np.mean(metrics['max_queue_length'])),
            "packet_loss_rate": float(np.mean(metrics['packet_loss_rate'])),
            "packet_success_rate": float(np.mean(metrics['packet_success_rate']))
        })
    
    # # 保存JSON结果
    # with open(os.path.join(save_dir, "results_summary.json"), "w") as f:
    #     json.dump(summary, f, indent=2)
    
    # # 绘制对比图
    # plot_mixed_traffic_comparison(results, save_dir)
    
    # print(f"\nResults saved to {save_dir}/")

def plot_mixed_traffic_comparison(results, save_dir):
    """绘制混合流量性能对比图"""
    case_names = list(results.keys())
    short_names = ["All Bernoulli", "3B+2P", "3B+2ON-OFF", "3B+1P+1ON-OFF"]
    
    # 提取指标
    metrics_to_plot = {
        'throughput': ('Throughput (Mbps)', 'skyblue'),
        'avg_delay': ('Average Delay (slots)', 'lightcoral'),
        'tail_latency_99': ('99% Tail Latency (slots)', 'salmon'),
        'avg_queue_length': ('Avg Queue Length (bits)', 'lightgreen'),
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (metric_key, (ylabel, color)) in enumerate(metrics_to_plot.items()):
        values = [np.mean(results[name][metric_key]) for name in case_names]
        stds = [np.std(results[name][metric_key]) for name in case_names]
        
        axes[idx].bar(short_names, values, yerr=stds, capsize=5, color=color, edgecolor='black')
        axes[idx].set_ylabel(ylabel)
        axes[idx].set_title(ylabel)
        axes[idx].grid(axis='y', alpha=0.3)
        axes[idx].tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'mixed_traffic_comparison.png'), dpi=300, bbox_inches='tight')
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
    args.t_steps = 48  # 更长的测试时间以观察流量模式效果
    
    # 指定训练好的BS模型路径
    bs_model_path = args.load_bs_path
    
    # 运行测试
    results = test_mixed_traffic_scenario(
        args=args,
        bs_model_path=bs_model_path,
        num_eval_episodes=1
    )
    
    # 打印并保存结果
    print_and_save_results(results, save_dir="mixed_traffic_results")
    
    print("\n✓ Mixed traffic testing completed!")