import torch
import numpy as np
from tqdm import tqdm
from accelerate import Accelerator
from config import Config
from agent import Agent
from env_core import UplinkEnvironment

class MultiCellSystem:
    def __init__(self, num_cells, ues_per_cell, shared_ue_pa=0.8, local_ues_pa=None, args=None):
        """
        初始化多小区系统
        
        Args:
            num_cells: 小区数量
            ues_per_cell: 每个小区的本地UE数量(不含共享UE)
            shared_ue_pa: 共享UE的到达概率
            local_ues_pa: 本地UE的到达概率列表,如果为None则使用默认值
            args: 配置参数
        """
        self.num_cells = num_cells
        self.ues_per_cell = ues_per_cell
        self.shared_ue_local_idx = ues_per_cell  # 共享UE在每个小区内的索引
        self.total_ues_per_cell = ues_per_cell + 1  # 包含共享UE
        
        # 计算全局UE数量: num_cells * ues_per_cell 个本地UE + 1个共享UE
        self.total_unique_ues = num_cells * ues_per_cell + 1
        self.shared_ue_global_idx = self.total_unique_ues - 1  # 共享UE的全局索引
        
        self.envs = []
        
        # 设置本地UE的到达概率
        if local_ues_pa is None:
            # 默认: 均匀分布在[0.1, 0.5]之间
            local_ues_pa = np.linspace(0.1, 0.5, ues_per_cell).tolist()
        elif len(local_ues_pa) != ues_per_cell:
            raise ValueError(f"local_ues_pa长度({len(local_ues_pa)})必须等于ues_per_cell({ues_per_cell})")
        
        print(f"Initializing {num_cells} Cells System:")
        print(f"  - UEs per cell: {ues_per_cell} (local) + 1 (shared) = {self.total_ues_per_cell}")
        print(f"  - Total unique UEs: {self.total_unique_ues}")
        print(f"  - Local UEs p_a: {local_ues_pa}")
        print(f"  - Shared UE p_a: {shared_ue_pa}")
        
        # 创建每个小区的环境
        for i in range(num_cells):
            cell_pas = local_ues_pa + [shared_ue_pa]  # 本地UE + 共享UE
            env = UplinkEnvironment(
                min_ues=self.total_ues_per_cell,
                max_ues=self.total_ues_per_cell,
                M=args.m,
                T_steps=args.t_steps,
                TTI=args.tti,
                buffer_size=10e9,
                L_sdu=args.l_sdu,
                p_a=cell_pas,
                tbl_error_rate=args.tbl_error_rate,
                cbl_error_rate=args.cbl_error_rate,
                scheduling=args.scheduling_method,
                language=True
            )
            self.envs.append(env)
        
        # 共享UE的全局buffer
        self.shared_ue_real_buffer = 0.0
        self.shared_ue_pa = shared_ue_pa

    def _get_global_ue_id(self, cell_id, local_ue_id):
        """将小区内的本地UE ID映射到全局UE ID"""
        if local_ue_id == self.shared_ue_local_idx:
            return self.shared_ue_global_idx  # 共享UE
        else:
            return cell_id * self.ues_per_cell + local_ue_id

    def reset(self):
        """重置所有环境"""
        for env in self.envs:
            env.reset()
            # 强制修正共享用户属性
            env.ues[self.shared_ue_local_idx].p_a = self.shared_ue_pa
            env.ues[self.shared_ue_local_idx].qos_profile = 'high_throughput'
        
        self.shared_ue_real_buffer = 0.0
        self._sync_shared_ue_state()

    def _sync_shared_ue_state(self):
        """同步共享UE的Buffer到所有环境"""
        for env in self.envs:
            env.ues[self.shared_ue_local_idx].buffer = self.shared_ue_real_buffer

    def step(self, bs_agent):
        """执行一个时间步"""
        # 1. 共享用户到达处理 (Global Arrival)
        shared_arrival_bits = 0
        if np.random.rand() < self.shared_ue_pa: 
            new_arri = np.random.choice(self.envs[0].L_sdu)
            self.shared_ue_real_buffer += new_arri
            shared_arrival_bits = new_arri
        self._sync_shared_ue_state()

        # 2. 构造观测 & 动作选择
        all_bs_obs = []
        for env in self.envs:
            # 使用上一步的UE动作作为输入
            ucm_input = env.last_ue_actions_proc 
            
            # 获取历史 DCM
            dcm_input = np.ones(env.M, dtype=np.int32) * -1
            if len(env.bs.bs_actions_history) > 0:
                dcm_input = env.bs.bs_actions_history[-1]

            obs_text = env.bs.get_observation(
                ucm_all=ucm_input, 
                dcm_all=dcm_input, 
                language=True, 
                timestep=env.episode_step
            )
            all_bs_obs.append(obs_text)

        bs_action_info = bs_agent.select_action(
            all_bs_obs,
            constraint_type="bs_ids",
            M=self.envs[0].M,
            max_ue_id=self.envs[0].U,
            is_eval=True
        )
        bs_action_texts = bs_action_info['action_text']

        # 3. 环境步进
        step_metrics = {
            'throughput_bits': np.zeros(self.total_unique_ues),
            'cell_throughput_bits': np.zeros(self.num_cells),  # 新增: 每个小区的吞吐量
            'collisions': 0,
            'jfi': 0
        }
        
        total_shared_tx = 0

        for cell_id, env in enumerate(self.envs):
            # 暂停共享用户内部到达
            original_pa = env.ues[self.shared_ue_local_idx].p_a
            env.ues[self.shared_ue_local_idx].p_a = 0.0 
            
            step_info = env.step(ue_actions=None, bs_actions=[[bs_action_texts[cell_id]]])
            
            env.ues[self.shared_ue_local_idx].p_a = original_pa
            
            cell_total_bits = 0  # 当前小区的总传输量
            
            # 统计每个UE的传输量
            for local_uid in range(self.total_ues_per_cell):
                bits = 0
                if env.bs.Recv[local_uid]:
                    bits = env.bs.Recv[local_uid][-1]
                
                # 映射到全局ID
                global_uid = self._get_global_ue_id(cell_id, local_uid)
                
                if local_uid == self.shared_ue_local_idx:
                    total_shared_tx += bits
                
                step_metrics['throughput_bits'][global_uid] += bits
                cell_total_bits += bits
            
            step_metrics['cell_throughput_bits'][cell_id] = cell_total_bits
            step_metrics['collisions'] += step_info['statistics']['collision_rate']
        
        # 4. 结算共享用户Buffer
        self.shared_ue_real_buffer = max(0, self.shared_ue_real_buffer - total_shared_tx)
        
        return step_metrics

def evaluate_multicell(args, n_cells=3, ues_per_cell=3, shared_ue_pa=0.8, local_ues_pa=None):
    """
    Args:
        args: 配置参数
        n_cells: 小区数量
        ues_per_cell: 每个小区的本地UE数量
        shared_ue_pa: 共享UE的到达概率
        local_ues_pa: 本地UE的到达概率列表
    """
    accelerator = Accelerator()
    bs_agent = Agent(args, name="BS", accelerator=accelerator)
    if args.load_bs_path:
        bs_agent.load_model(args.load_bs_path)
    bs_agent.actor_model.eval()
    
    system = MultiCellSystem(
        num_cells=n_cells,
        ues_per_cell=ues_per_cell,
        shared_ue_pa=shared_ue_pa,
        local_ues_pa=local_ues_pa,
        args=args
    )
    
    # 评估参数
    NUM_EPISODES = args.num_eval_episodes if hasattr(args, 'num_eval_episodes') else 3
    
    print(f"\n--- Multi-Cell Evaluation (System-Level) ---")
    print(f"Number of episodes: {NUM_EPISODES}")
    
    # 全局结果记录
    all_episode_throughputs = []
    all_episode_jfis = []
    all_episode_collisions = []
    all_episode_cell_throughputs = []  # 新增: 每个小区的吞吐量列表
    
    for ep in range(NUM_EPISODES):
        system.reset()
        
        # 记录该Episode每个用户累计传输的比特数
        ep_user_total_bits = np.zeros(system.total_unique_ues)
        ep_cell_total_bits = np.zeros(n_cells)  # 新增: 每个小区的累计传输量
        ep_total_collisions = 0
        
        for _ in tqdm(range(args.t_steps), desc=f"Ep {ep+1}/{NUM_EPISODES}", leave=False):
            step_metrics = system.step(bs_agent)
            
            ep_user_total_bits += step_metrics['throughput_bits']
            ep_cell_total_bits += step_metrics['cell_throughput_bits']
            ep_total_collisions += step_metrics['collisions']

        # Episode结算
        
        # 1. 系统总吞吐量 (Mbps)
        total_bits = np.sum(ep_user_total_bits)
        avg_throughput_mbps = total_bits / args.t_steps / args.tti / 1e6
        
        # 1.5 每个小区的吞吐量 (Mbps)
        cell_throughputs_mbps = ep_cell_total_bits / args.t_steps / args.tti / 1e6
        
        # 2. 系统公平性 (JFI)
        user_rates = ep_user_total_bits / args.t_steps
        
        if np.sum(user_rates) == 0:
            jfi = 0
        else:
            jfi = (np.sum(user_rates)**2) / (system.total_unique_ues * np.sum(user_rates**2))
        
        # 3. 平均碰撞率
        avg_collision_rate = ep_total_collisions / (args.t_steps * n_cells)
            
        all_episode_throughputs.append(avg_throughput_mbps)
        all_episode_jfis.append(jfi)
        all_episode_collisions.append(avg_collision_rate)
        all_episode_cell_throughputs.append(cell_throughputs_mbps)
        
        print(f"Episode {ep+1}:")
        print(f"  System T-put = {avg_throughput_mbps:.3f} Mbps, JFI = {jfi:.4f}, Collision = {avg_collision_rate:.4f}")
        for cell_id in range(n_cells):
            print(f"  Cell {cell_id} T-put = {cell_throughputs_mbps[cell_id]:.3f} Mbps")

    # 计算每个小区的平均吞吐量
    all_episode_cell_throughputs = np.array(all_episode_cell_throughputs)  # shape: (num_episodes, n_cells)
    mean_cell_throughputs = np.mean(all_episode_cell_throughputs, axis=0)
    std_cell_throughputs = np.std(all_episode_cell_throughputs, axis=0)

    print(f"\n=== Final Statistics ({n_cells} Cells, {system.total_unique_ues} Unique UEs) ===")
    print(f"Mean System Throughput: {np.mean(all_episode_throughputs):.3f} ± {np.std(all_episode_throughputs):.3f} Mbps")
    print(f"Mean System Fairness:   {np.mean(all_episode_jfis):.4f} ± {np.std(all_episode_jfis):.4f}")
    print(f"Mean Collision Rate:    {np.mean(all_episode_collisions):.4f} ± {np.std(all_episode_collisions):.4f}")
    print(f"\nPer-Cell Throughput:")
    for cell_id in range(n_cells):
        print(f"  Cell {cell_id}: {mean_cell_throughputs[cell_id]:.3f} ± {std_cell_throughputs[cell_id]:.3f} Mbps")
    
    return {
        'throughputs': all_episode_throughputs,
        'jfis': all_episode_jfis,
        'collisions': all_episode_collisions,
        'cell_throughputs': all_episode_cell_throughputs  # shape: (num_episodes, n_cells)
    }

if __name__ == "__main__":
    args = Config().parse_args()
    
    #  3个小区,每个小区3个本地UE
    # print("=== Scenario 1: 3 Cells, 3 UEs per cell ===")
    # evaluate_multicell(
    #     args, 
    #     n_cells=3, 
    #     ues_per_cell=3,
    #     shared_ue_pa=0.85,
    #     local_ues_pa=[0.1, 0.3, 0.5]
    # )
    
    # 5个小区,每个小区4个本地UE
    print("\n=== Scenario 2: 3 Cells, 4 UEs per cell ===")
    evaluate_multicell(
        args, 
        n_cells=4, 
        ues_per_cell=4,
        shared_ue_pa=0.85,
        local_ues_pa=[0.1, 0.2, 0.4, 0.6]
    )
    # evaluate_multicell(
    #     args, 
    #     n_cells=5, 
    #     ues_per_cell=4,
    #     shared_ue_pa=0.85,
    #     local_ues_pa=[0.1, 0.2, 0.4, 0.6]
    # )