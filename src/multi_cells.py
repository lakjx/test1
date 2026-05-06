import torch
import numpy as np
from tqdm import tqdm
from accelerate import Accelerator
from config import Config
from agent import Agent
from env_core import UplinkEnvironment

class HierarchicalMultiCellSystem:
    """
    层次化多小区系统架构:
    - Tier-0 (Macro BS): 负责跨小区资源协调和共享UE管理
    - Tier-1 (Micro BS): 负责各自小区内的本地UE调度
    
    优势:
    1. 模型重用: Tier-1 BS使用已训练的单小区模型
    2. 可扩展: 易于添加更多小区
    3. 灵活性: 支持不同的资源划分策略
    """
    
    def __init__(self, num_cells, ues_per_cell, shared_ue_pa=0.8, local_ues_pa=None, 
                 resource_partition_strategy="proportional", args=None):
        """
        Args:
            num_cells: 小区数量
            ues_per_cell: 每个小区的本地UE数量
            shared_ue_pa: 共享UE的到达概率
            local_ues_pa: 本地UE的到达概率列表
            resource_partition_strategy: 资源划分策略
                - "equal": 平均分配资源
                - "proportional": 按需求比例分配
                - "dynamic": 动态调整(基于负载)
            args: 配置参数
        """
        self.num_cells = num_cells
        self.ues_per_cell = ues_per_cell
        self.shared_ue_local_idx = ues_per_cell
        self.total_ues_per_cell = ues_per_cell + 1
        self.args = args
        
        # 全局资源池
        self.total_RBs = args.m*num_cells
        self.resource_partition_strategy = resource_partition_strategy
        
        # 计算全局UE数量
        self.total_unique_ues = num_cells * ues_per_cell + 1
        self.shared_ue_global_idx = self.total_unique_ues - 1
        
        # 设置本地UE的到达概率
        if local_ues_pa is None:
            local_ues_pa = np.linspace(0.1, 0.5, ues_per_cell).tolist()
        elif len(local_ues_pa) != ues_per_cell:
            raise ValueError(f"local_ues_pa长度必须等于ues_per_cell")
        
        self.local_ues_pa = local_ues_pa
        self.shared_ue_pa = shared_ue_pa
        
        # Tier-0: 宏基站 (资源协调器)
        self.macro_bs = MacroBaseStation(
            num_cells=num_cells,
            total_RBs=self.total_RBs,
            partition_strategy=resource_partition_strategy
        )
        
        # Tier-1: 微基站列表 (每个小区一个)
        self.micro_bs_list = []
        self.envs = []
        
        print(f"Initializing Hierarchical {num_cells}-Cell System:")
        print(f"  - Tier-0 (Macro BS): Resource coordinator with {self.total_RBs} RBs")
        print(f"  - Tier-1 (Micro BS): {num_cells} cells")
        print(f"  - UEs per cell: {ues_per_cell} (local) + 1 (shared)")
        print(f"  - Total unique UEs: {self.total_unique_ues}")
        print(f"  - Resource partition strategy: {resource_partition_strategy}")
        
        # 创建每个小区的环境
        for cell_id in range(num_cells):
            # 注意: 初始时每个环境的M设为total_RBs,实际分配在运行时动态调整
            cell_pas = local_ues_pa + [shared_ue_pa]
            env = UplinkEnvironment(
                min_ues=self.total_ues_per_cell,
                max_ues=self.total_ues_per_cell,
                M=self.total_RBs,  # 初始设为总资源数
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
        
    def _get_global_ue_id(self, cell_id, local_ue_id):
        """映射本地UE ID到全局UE ID"""
        if local_ue_id == self.shared_ue_local_idx:
            return self.shared_ue_global_idx
        else:
            return cell_id * self.ues_per_cell + local_ue_id
    
    def reset(self):
        """重置所有环境"""
        for env in self.envs:
            env.reset()
            env.ues[self.shared_ue_local_idx].p_a = self.shared_ue_pa
            env.ues[self.shared_ue_local_idx].qos_profile = 'high_throughput'
        
        self.shared_ue_real_buffer = 0.0
        self.macro_bs.reset()
        self._sync_shared_ue_state()
    
    def _sync_shared_ue_state(self):
        """同步共享UE的Buffer到所有环境"""
        for env in self.envs:
            env.ues[self.shared_ue_local_idx].buffer = self.shared_ue_real_buffer
    
    def step(self, bs_agent):
        """
        层次化调度步骤:
        1. Tier-0 (Macro BS): 收集各小区需求,划分资源
        2. Tier-1 (Micro BS): 在分配的资源内进行本地调度
        3. 数据传输和碰撞检测
        """
        # === Phase 1: 共享用户到达 ===
        if np.random.rand() < self.shared_ue_pa:
            new_arri = np.random.choice(self.envs[0].L_sdu)
            self.shared_ue_real_buffer += new_arri
        self._sync_shared_ue_state()
        
        # === Phase 2: Tier-0 资源划分 ===
        # 收集各小区的资源需求
        cell_demands = []
        for env in self.envs:
            total_demand = 0
            for ue in env.ues:
                if ue.buffer > 0:
                    needed_rbs = int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14)))
                    total_demand += min(needed_rbs, self.total_RBs)
            cell_demands.append(total_demand)
        
        # Macro BS决定资源分配
        rb_allocation = self.macro_bs.allocate_resources(cell_demands)
        
        print(f"Tier-0 Resource Allocation: {rb_allocation}")
        print(f"Cell Demands: {cell_demands}")
        
        # === Phase 3: Tier-1 本地调度 ===
        all_bs_obs = []
        rb_offset = 0  # 当前小区的RB起始索引
        
        for cell_id, env in enumerate(self.envs):
            # 更新环境的可用RB数量
            allocated_rbs = rb_allocation[cell_id]
            env.M,env.bs.M = allocated_rbs, allocated_rbs  # 动态调整可用RB数
            
            # 获取观测(仅使用分配的RB范围)
            ucm_input = env.last_ue_actions_proc
            dcm_input = np.ones(allocated_rbs, dtype=np.int32) * -1
            if len(env.bs.bs_actions_history) > 0:
                # 截取对应的历史动作
                last_action = env.bs.bs_actions_history[-1]
                dcm_input = last_action[:allocated_rbs] if len(last_action) >= allocated_rbs else np.pad(last_action, (0, allocated_rbs - len(last_action)), constant_values=-1)
            
            obs_text = env.bs.get_observation(
                ucm_all=ucm_input,
                dcm_all=dcm_input,
                language=True,
                timestep=env.episode_step
            )
            all_bs_obs.append(obs_text)
            
            rb_offset += allocated_rbs
        
        # BS Agent决策(批量处理所有小区)
        bs_action_info = bs_agent.select_action(
            all_bs_obs,
            constraint_type="bs_ids",
            M=max(rb_allocation),
            max_ue_id=self.total_ues_per_cell,
            is_eval=True
        )
        bs_action_texts = bs_action_info['action_text']
        
        # === Phase 4: 环境步进和碰撞检测 ===
        step_metrics = {
            'throughput_bits': np.zeros(self.total_unique_ues),
            'cell_throughput_bits': np.zeros(self.num_cells),
            'collisions': 0,
            'rb_allocation': rb_allocation.copy()
        }
        
        total_shared_tx = 0
        global_rb_state = np.ones(self.total_RBs, dtype=np.int32) * 666  # 全局RB状态
        
        rb_offset = 0
        for cell_id, env in enumerate(self.envs):
            allocated_rbs = rb_allocation[cell_id]
            
            # 暂停共享用户内部到达
            original_pa = env.ues[self.shared_ue_local_idx].p_a
            env.ues[self.shared_ue_local_idx].p_a = 0.0
            
            # 处理BS动作(可能需要截断)
            cell_bs_action = bs_action_texts[cell_id]
            
            step_info = env.step(ue_actions=None, bs_actions=[[cell_bs_action]])
            
            env.ues[self.shared_ue_local_idx].p_a = original_pa
            
            # 统计传输量
            cell_total_bits = 0
            for local_uid in range(self.total_ues_per_cell):
                bits = 0
                if env.bs.Recv[local_uid]:
                    bits = env.bs.Recv[local_uid][-1]
                
                global_uid = self._get_global_ue_id(cell_id, local_uid)
                
                if local_uid == self.shared_ue_local_idx:
                    total_shared_tx += bits
                
                step_metrics['throughput_bits'][global_uid] += bits
                cell_total_bits += bits
            
            step_metrics['cell_throughput_bits'][cell_id] = cell_total_bits
            step_metrics['collisions'] += step_info['statistics']['collision_rate']
            
            # 更新全局RB状态
            for i in range(allocated_rbs):
                global_rb_state[rb_offset + i] = env.bs.rb_state[i]
            
            rb_offset += allocated_rbs
        
        # 更新Macro BS统计
        self.macro_bs.update_statistics(cell_demands, rb_allocation, step_metrics['cell_throughput_bits'])
        
        # 结算共享用户Buffer
        self.shared_ue_real_buffer = max(0, self.shared_ue_real_buffer - total_shared_tx)
        
        return step_metrics


class MacroBaseStation:
    """
    Tier-0 宏基站: 负责跨小区资源协调
    """
    def __init__(self, num_cells, total_RBs, partition_strategy="proportional"):
        self.num_cells = num_cells
        self.total_RBs = total_RBs
        self.partition_strategy = partition_strategy
        
        # 统计信息
        self.history_demands = []
        self.history_allocations = []
        self.history_utilization = []
        
    def reset(self):
        self.history_demands = []
        self.history_allocations = []
        self.history_utilization = []
    
    def allocate_resources(self, cell_demands):
        """
        根据策略分配资源
        
        Args:
            cell_demands: 各小区的资源需求列表
            
        Returns:
            rb_allocation: 各小区分配的RB数量
        """
        cell_demands = np.array(cell_demands)
        
        if self.partition_strategy == "equal":
            # 平均分配
            base_allocation = self.total_RBs // self.num_cells
            remainder = self.total_RBs % self.num_cells
            allocation = np.array([base_allocation] * self.num_cells)
            allocation[:remainder] += 1
            
        elif self.partition_strategy == "proportional":
            # 按需求比例分配
            total_demand = np.sum(cell_demands)
            if total_demand == 0:
                # 如果没有需求,平均分配
                allocation = np.array([self.total_RBs // self.num_cells] * self.num_cells)
            else:
                allocation = (cell_demands / total_demand * self.total_RBs).astype(int)
                # 处理舍入误差
                diff = self.total_RBs - np.sum(allocation)
                if diff > 0:
                    # 优先分配给需求高的小区
                    priority_cells = np.argsort(cell_demands)[::-1]
                    allocation[priority_cells[:diff]] += 1
        
        elif self.partition_strategy == "dynamic":
            # 动态分配(随机分配)
            allocation = np.random.multinomial(self.total_RBs, [1/self.num_cells]*self.num_cells)

            # if len(self.history_utilization) == 0:
            #     # 初始使用比例分配
            #     return self.allocate_resources(cell_demands)
            
            # # 计算历史平均利用率
            # avg_util = np.mean(self.history_utilization[-5:], axis=0)  # 最近5步
            
            # # 利用率高的小区获得更多资源
            # weights = avg_util * cell_demands
            # total_weight = np.sum(weights)
            # if total_weight == 0:
            #     allocation = np.array([self.total_RBs // self.num_cells] * self.num_cells)
            # else:
            #     allocation = (weights / total_weight * self.total_RBs).astype(int)
            #     diff = self.total_RBs - np.sum(allocation)
            #     if diff > 0:
            #         priority_cells = np.argsort(weights)[::-1]
            #         allocation[priority_cells[:diff]] += 1
        
        else:
            raise ValueError(f"Unknown partition strategy: {self.partition_strategy}")
        
        # 确保每个小区至少有1个RB(如果有需求)
        for i in range(self.num_cells):
            if cell_demands[i] > 0 and allocation[i] == 0:
                allocation[i] = 1
        
        # 重新调整以确保总和等于total_RBs
        while np.sum(allocation) > self.total_RBs:
            # 从分配最多且需求满足的小区减少
            max_idx = np.argmax(allocation)
            if allocation[max_idx] > 1:
                allocation[max_idx] -= 1
        
        return allocation
    
    def update_statistics(self, demands, allocations, throughputs):
        """更新统计信息"""
        self.history_demands.append(demands)
        self.history_allocations.append(allocations)
        
        # 计算利用率(吞吐量/分配资源)
        utilization = []
        for i in range(self.num_cells):
            if allocations[i] > 0:
                util = min(throughputs[i] / (allocations[i] * 12 * 14 * 0.5), 1.0)  # 假设平均频谱效率0.5
            else:
                util = 0.0
            utilization.append(util)
        
        self.history_utilization.append(utilization)


def evaluate_hierarchical_multicell(args, n_cells=3, ues_per_cell=3, 
                                    shared_ue_pa=0.8, local_ues_pa=None,
                                    resource_strategy="proportional"):
    """
    评估层次化多小区系统
    """
    accelerator = Accelerator()
    bs_agent = Agent(args, name="BS", accelerator=accelerator)
    if args.load_bs_path:
        bs_agent.load_model(args.load_bs_path)
    bs_agent.actor_model.eval()
    
    system = HierarchicalMultiCellSystem(
        num_cells=n_cells,
        ues_per_cell=ues_per_cell,
        shared_ue_pa=shared_ue_pa,
        local_ues_pa=local_ues_pa,
        resource_partition_strategy=resource_strategy,
        args=args
    )
    
    NUM_EPISODES = args.num_eval_episodes if hasattr(args, 'num_eval_episodes') else 3
    
    print(f"\n--- Hierarchical Multi-Cell Evaluation ---")
    print(f"Number of episodes: {NUM_EPISODES}")
    
    all_episode_throughputs = []
    all_episode_jfis = []
    all_episode_collisions = []
    all_episode_cell_throughputs = []
    all_rb_allocations = []
    
    for ep in range(NUM_EPISODES):
        system.reset()
        
        ep_user_total_bits = np.zeros(system.total_unique_ues)
        ep_cell_total_bits = np.zeros(n_cells)
        ep_total_collisions = 0
        ep_rb_allocations = []
        
        for _ in tqdm(range(args.t_steps), desc=f"Ep {ep+1}/{NUM_EPISODES}", leave=False):
            step_metrics = system.step(bs_agent)
            
            ep_user_total_bits += step_metrics['throughput_bits']
            ep_cell_total_bits += step_metrics['cell_throughput_bits']
            ep_total_collisions += step_metrics['collisions']
            ep_rb_allocations.append(step_metrics['rb_allocation'])
        
        # Episode结算
        total_bits = np.sum(ep_user_total_bits)
        avg_throughput_mbps = total_bits / args.t_steps / args.tti / 1e6
        cell_throughputs_mbps = ep_cell_total_bits / args.t_steps / args.tti / 1e6
        
        user_rates = ep_user_total_bits / args.t_steps
        jfi = (np.sum(user_rates)**2) / (system.total_unique_ues * np.sum(user_rates**2)) if np.sum(user_rates) > 0 else 0
        
        avg_collision_rate = ep_total_collisions / (args.t_steps * n_cells)
        
        all_episode_throughputs.append(avg_throughput_mbps)
        all_episode_jfis.append(jfi)
        all_episode_collisions.append(avg_collision_rate)
        all_episode_cell_throughputs.append(cell_throughputs_mbps)
        all_rb_allocations.append(ep_rb_allocations)
        
        print(f"\nEpisode {ep+1}:")
        print(f"  System T-put = {avg_throughput_mbps:.3f} Mbps, JFI = {jfi:.4f}, Collision = {avg_collision_rate:.4f}")
        for cell_id in range(n_cells):
            avg_rb_alloc = np.mean([alloc[cell_id] for alloc in ep_rb_allocations])
            print(f"  Cell {cell_id}: T-put = {cell_throughputs_mbps[cell_id]:.3f} Mbps, Avg RB = {avg_rb_alloc:.1f}")
    
    # 最终统计
    all_episode_cell_throughputs = np.array(all_episode_cell_throughputs)
    mean_cell_throughputs = np.mean(all_episode_cell_throughputs, axis=0)
    std_cell_throughputs = np.std(all_episode_cell_throughputs, axis=0)
    
    print(f"\n=== Final Statistics (Hierarchical {n_cells}-Cell System) ===")
    print(f"Resource Strategy: {resource_strategy}")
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
        'cell_throughputs': all_episode_cell_throughputs,
        'rb_allocations': all_rb_allocations
    }


if __name__ == "__main__":
    args = Config().parse_args()
    
    # 测试不同资源划分策略
    # for strategy in ["equal", "proportional", "dynamic"]:
    strategy = "dynamic"
    print(f"\n{'='*60}")
    print(f"Testing strategy: {strategy}")
    print(f"{'='*60}")
    
    evaluate_hierarchical_multicell(
        args,
        n_cells=4,
        ues_per_cell=4,
        shared_ue_pa=0.85,
        local_ues_pa=[0.1, 0.2, 0.4, 0.6],
        resource_strategy=strategy
    )