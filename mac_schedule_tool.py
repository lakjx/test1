import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import List
from tqdm import tqdm
from transformers import AutoModelForCausalLM,AutoTokenizer,AutoConfig,LogitsProcessor
from peft import LoraConfig, get_peft_model
import sys,os
import random,math,argparse,time,json,re
from gym import spaces

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

class UserEquipment:
    def __init__(self, id, M,buffer_size, L_sdu, p_a, TTI):
        self.id = id
        self.buffer_size = buffer_size
        self.L_sdu = L_sdu
        self.p_a = p_a      # arrival probability
        self.total_RBGs = M  # total number of RBGs
        self.buffer = 0
        self.TTI = TTI
        self.ucm_vocab = 4

        # --- Heterogeneous QoS ---
        self.qos_profile = np.random.choice(['low_latency', 'high_throughput', 'best_effort'])
        self.packet_arrival_times = []  # 记录每个数据包的到达时间步
        self.packet_sizes = []  # 记录每个数据包的大小
        if self.qos_profile == 'low_latency':
            self.max_delay_steps = 3  # 最多等待3个调度周期
            self.priority_weight = 3.0  # 高优先级权重
        elif self.qos_profile == 'high_throughput':
            self.max_delay_steps = 10  # 可以等待更长时间
            self.priority_weight = 1.0  # 中等优先级权重
        else:  # best_effort
            self.max_delay_steps = 20  # 尽力而为，可以等很久
            self.priority_weight = 0.5  # 低优先级权重

        # --- Dynamic Channel State (Spectrum Efficiency) ---
        self.channel_states = ['poor', 'medium', 'good']
        self.spec_eff_map = {'poor': 0.15, 'medium': 0.45, 'good': 0.85}
        # Transition matrix for channel state (rows: current, cols: next)
        # self.channel_transition_matrix = {
        #     'poor':   [0.80, 0.19, 0.01],
        #     'medium': [0.0, 1, 0.0],
        #     'good':   [0.0, 0.0, 1]
        # }
        # self.channel_state = 'good'  # 初始状态
        # self.spec_eff = self.spec_eff_map[self.channel_state]
        spec_eff_list = [0.85, 0.45, 0.15]  
        self.spec_eff = spec_eff_list[self.id % len(spec_eff_list)]
        self.tx_bits = []   # bits transmitted
        self.rx_bits = []

        #PF Protocol Component
        self.avg_throughput = 0
        self.request_rgbs = 0

        # --- Historical Information for Enhanced Observation ---
        self.history_length = 3  # 记录过去3个时刻
        self.rb_state_history = []  # RB状态历史 (每个RB的占用状态)
        self.action_history = []   # 动作历史
        self.my_allocation_history = []  # 我的分配历史

        #定义观测空间
        self.observation_space = spaces.Discrete(100) #假设最大所需RBGs为100

        #定义动作空间
        # am: 是否传输数据 (0 or 1); a_bmp: RBG位图 (每个RBG是否使用 0 or 1); ac: UCM控制信息 
        self.action_space = spaces.Dict({
            'am': spaces.Discrete(2),
            'a_bmp': spaces.MultiBinary(self.total_RBGs),
            'ac': spaces.Discrete(self.ucm_vocab+1)  # 假设最多有x种UCM类型 + 1个不传输选项
        })

        self.reset()

    def update_channel_state(self):
        return 0
        """Updates the channel state based on a Markov transition matrix."""
        self.channel_state = np.random.choice(
            self.channel_states,
            p=self.channel_transition_matrix[self.channel_state]
        )
        self.spec_eff = self.spec_eff_map[self.channel_state]

    def reset(self):
        self.ep_tot_rbgs = 0
        self.instruct_from_bs = []
        self.packet_arrival_times = []  # Reset packet times
        self.packet_sizes = []  # Reset packet sizes

        # Reset historical information
        self.rb_state_history = []
        self.action_history = []
        self.my_allocation_history = []

        self.last_obs = None
        self.last_reward = 0

        self.observation = np.zeros(self.observation_space.n)
        self.action = {
            'am': 0,
            'a_bmp': np.zeros(self.total_RBGs, dtype=int),
            'ac': 0
        }

    def update_history(self, rb_state, my_allocation):
        """更新UE的历史记录
        rb_state: 所有RB的状态数组 (如 [0, 1, -1, 666] 表示RB0被UE0占用，RB1被UE1占用，RB2碰撞，RB3空闲)
        my_allocation: 该UE的分配bitmap (如 [1, 0, 1, 0])
        """
        # 更新RB状态历史
        self.rb_state_history.append(rb_state.copy() if isinstance(rb_state, np.ndarray) else rb_state[:])
        
        # 更新动作历史
        self.action_history.append(self.action)
        
        # 更新我的分配历史
        self.my_allocation_history.append(my_allocation.copy() if isinstance(my_allocation, np.ndarray) else my_allocation[:])
        
        # 只保留最近的history_length个时刻
        if len(self.rb_state_history) > self.history_length:
            self.rb_state_history.pop(0)
            self.action_history.pop(0)
            self.my_allocation_history.pop(0)

    def get_history_info(self):
        """格式化历史信息为字符串"""
        if not self.rb_state_history:
            return "History: No previous data"
        
        history_lines = []
        for i, (rb_state, action, my_allocation) in enumerate(zip(
            self.rb_state_history, self.action_history, self.my_allocation_history)):
            
            step_offset = len(self.rb_state_history) - i
            
            # 格式化RB状态 (将数字转换为更可读的格式)
            rb_state_str = []
            for j, state in enumerate(rb_state):
                if state == -1:
                    rb_state_str.append(f"Collision")
                elif state == 666:
                    rb_state_str.append(f"Free")
                else:
                    rb_state_str.append(f"UE{state}")
            
            action_str = ",".join(map(str, action)) if isinstance(action, (list, np.ndarray)) else str(action)
            my_allocation_str = ",".join(map(str, my_allocation)) if isinstance(my_allocation, (list, np.ndarray)) else str(my_allocation)
            
            history_lines.append(f"t-{step_offset}: RBs=[{' '.join(rb_state_str)}], MyAction=[{action_str}], Got=[{my_allocation_str}]")
        
        return "; ".join(history_lines)

    def get_observation(self, dcm, language=False, others_state=None, no_commun_mode=False):
        ot = int(np.ceil(self.buffer / (self.spec_eff * 12 * 14))) if self.buffer > 0 else 0
        ot = min(ot, self.total_RBGs)
        
        if language:
            history_info = self.get_history_info()
            
            if no_commun_mode:
                others_ot = ",".join(map(str, others_state)) if others_state else "unknown"
                
                ue_query_prompt = f"""Task: Select Resource Blocks for data transmission without BS coordination.
Your ID is {self.id}, You need {ot} RBs out of total {self.total_RBGs} RBs available.
Other UEs need RBs: {others_ot}.
{history_info}
Output format: comma-separated binary sequence (1=select RB, 0=not select)
Example: 1,0,1,0,0 (for 5 RBs, selecting RB 0 and 2)
Decision:"""
            else:
                if all(np.array(dcm) == -1):
                    self.instruct_from_bs = [0] * self.total_RBGs
                else:
                    self.instruct_from_bs = [1 if item == self.id else 0 for item in dcm ]
                others_ot = ",".join(map(str, others_state))
                
                ue_query_prompt = f"""Task: Select Resource Blocks for data transmission.
Your ID is {self.id}, You need {ot} RBs, other UEs need: {others_ot}, total {self.total_RBGs} RBs.
The BS dcm is {",".join(map(str, dcm))}, suggested RBs are {sum(self.instruct_from_bs)}.
{history_info}
Output format: 1 for accept, 0 for reject
Decision:"""

            return "\n".join(line.strip() for line in ue_query_prompt.splitlines()).strip()
        else:
            # 为非语言模型提供数值化观测
            s_ori = {
                'ot': ot,                  # 需要的RB数（按描述，UE观测即 ot）
                'buffer': float(self.buffer),
                'spec_eff': float(self.spec_eff),
                'ep_tot_rbgs': float(self.ep_tot_rbgs),
                'dcm': (dcm)  # UE 接收的下行 DCM token（通信动作）
            }
            return s_ori
    
    def get_rwd(self, transmitted_bits, collision_count):
        reward = 0.0
        
        # 1. 吞吐量奖励 - 主要激励
        throughput_reward = transmitted_bits
        reward += throughput_reward
        
        # 2. 碰撞惩罚
        collision_penalty = -collision_count * 5  # 每个碰撞RB惩罚5
        reward += collision_penalty
                
        self.last_reward = reward
        return reward

    def arrival(self, episode_step):
        # Bernoulli arrivals of fixed-size SDUs
        if np.random.rand() < self.p_a:
            new_arri = np.random.choice(self.L_sdu)
            self.buffer = min(self.buffer + new_arri, self.buffer_size)
            # 记录数据包到达的时间步和大小
            self.packet_arrival_times.append(episode_step)
            self.packet_sizes.append(new_arri)

    def remove_bits(self, bits):
        self.buffer = max(self.buffer - bits, 0)
        # FIFO removal of packet arrival times and sizes
        remaining_bits = bits
        while remaining_bits > 0 and self.packet_sizes:
            if self.packet_sizes[0] <= remaining_bits:
                # 完全移除第一个数据包
                remaining_bits -= self.packet_sizes[0]
                self.packet_arrival_times.pop(0)
                self.packet_sizes.pop(0)
            else:
                # 部分移除第一个数据包
                self.packet_sizes[0] -= remaining_bits
                remaining_bits = 0

    def get_qos_urgency(self, current_step):
        """计算QoS紧急程度，用于调度优先级计算"""
        if not self.packet_arrival_times:
            return 0.0
        
        # 计算最老数据包的等待时间
        oldest_wait_time = current_step - self.packet_arrival_times[0]
        
        # 计算紧急程度 (0-1之间，越接近1越紧急)
        urgency = min(oldest_wait_time / self.max_delay_steps, 1.0)
        
        # 根据QoS类型调整紧急程度
        return urgency * self.priority_weight

    # def rbg_selection(self):
    #     #action是由0,1构成的bitmap
    #     # act_enable = np.random.randint(0, 2, 1)
    #     act_enable = np.ones(1)  # always enable action
    #     act_bitmap = np.random.randint(0, 2, self.total_RBGs)
    #     self.action = np.concatenate((act_enable, act_bitmap))
    #     return self.action
    
    def calculate_statistics(self):
        g = self.rx_bits[-1] / self.TTI /1e6
        ee = self.rx_bits[-1] /max(1, self.tx_bits[-1])
        if ee > 1:
            raise ValueError("Energy efficiency cannot exceed 1")
        alpha = 0.1
        self.avg_throughput = (1 - alpha) * self.avg_throughput + alpha * g
        return g, ee
    
    def send_scheduling_request(self):
        if self.buffer > 0:
            rgbs_needed = int(np.ceil(self.buffer / (self.spec_eff * 12*14)))
            self.request_rgbs = min(rgbs_needed, self.total_RBGs)
            return True,self.request_rgbs
        else:
            self.request_rgbs = 0
            return False,0

class BaseStation:
    def __init__(self, ues, M_rbg, n_sc_per_rb, n_symb_per_slot, tbl_error_target):
        self.M = M_rbg  # number of RBGs
        self.n_sc = n_sc_per_rb
        self.n_symb = n_symb_per_slot
        self.tbl_error_target = tbl_error_target
        self.ues = ues
        self.ue_num = len(self.ues)
        self.dcm_vocab = 6
        self.Recv = {ue.id: [] for ue in self.ues}
        self.N_colli = []

        self.history_length = 3
        self.ue_needs_history = []
        self.bs_actions_history = []
        
        self.observation_space = spaces.Dict({
            'c': spaces.Box(low=0, high=self.ue_num+1, shape=(self.M,), dtype=np.int32),
            'g': spaces.Box(low=0, high=1, shape=(self.ue_num,), dtype=np.float32),
            'eta': spaces.Box(low=2, high=4, shape=(self.ue_num,), dtype=np.float32)
        })
        self.action_space = spaces.MultiDiscrete([self.dcm_vocab+1] * self.ue_num)

        self.possible_goals = [
            "Maximize Total Throughput",
            "Maximize Fairness",
            "Balance Throughput and Fairness"
        ]
        self.reset()
    def reset(self):
        self.last_obs = None
        self.last_reward = 0
        self.rb_state = np.ones(self.M, dtype=np.int32)*666

        self.ue_needs_history = []
        self.bs_actions_history = []
    def update_history(self, ue_needs, bs_action):
        self.ue_needs_history.append(ue_needs.copy())
        self.bs_actions_history.append(bs_action.copy() if isinstance(bs_action, (list, np.ndarray)) else bs_action)
        
        if len(self.ue_needs_history) > self.history_length:
            self.ue_needs_history.pop(0)
            self.bs_actions_history.pop(0)
    def get_observation(self,ucm_all,dcm_all,language=False,current_goal="",timestep=0):
        c = self.rb_state.copy()
        
        last_recv = np.array([self.Recv[ue_id][-1] if self.Recv[ue_id] else 0 for ue_id in range(self.ue_num)])
        max_recv = max(last_recv.max(), 1)
        g = last_recv / max_recv
        
        eta = np.array([ue.spec_eff for ue in self.ues])
        
        if language:
            c_text = []
            for i in range(len(c)):
                if c[i] == 666:
                    c_text.append("Unassigned")
                elif c[i] == -1:
                    c_text.append("Collision")
                else:
                    c_text.append(f"{c[i]}")
            channel_info = ",".join(c_text)

            # print(f"BS channel info: {c_text}")
            
            current_ue_info = []
            current_ue_needs = []
            for ue in self.ues:
                needed_rbs = int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))) if ue.buffer > 0 else 0
                current_ue_needs.append(needed_rbs)
                current_ue_info.append(f"UE{ue.id}: spec_eff={ue.spec_eff:.2f}, needs={needed_rbs}RBs")
            history_info = self._format_history_info()
            bs_query_prompt = f"""Task: Allocate {self.M} RBs to {self.ue_num} UEs at time step {timestep}
            Current UE Status: {'; '.join(current_ue_info)}
            Current RBs Status: {channel_info}
            {history_info}
            Output format: comma-separated UE IDs
            Allocation:"""

            return "\n".join(line.strip() for line in bs_query_prompt.splitlines()).strip()

        else:
            s_ori = {'c': c, 'g': g, 'eta': eta, 'ucm': ucm_all, 'dcm': dcm_all}
            return s_ori
    def _format_history_info(self):
        if not self.ue_needs_history:
            return "History: No previous data"
        
        history_lines = []
        history_lines.append("History:")
        
        for i, (ue_needs, bs_action) in enumerate(zip(
            self.ue_needs_history, self.bs_actions_history)):
            
            step_offset = len(self.ue_needs_history) - i
            ue_needs_str = ",".join([f"{ue_needs[j]}" for j in range(len(ue_needs))])
            
            if isinstance(bs_action, str):
                bs_action_str = bs_action
            elif isinstance(bs_action, (list, np.ndarray)):
                bs_action_str = ",".join(map(str, bs_action))
            else:
                bs_action_str = str(bs_action)
                      
            history_lines.append(f"  t-{step_offset}: Needs=[{ue_needs_str}], Allocation=[{bs_action_str}]]")
        
        return "\n".join(history_lines)
    def get_rwd(self, tot_throughput, current_rbg_state, bsact, qos_violations=0, 
                current_goal: str = "Maximize Total Throughput", 
                alpha_throughput=1.0, alpha_fairness=0.0):
        """
        计算奖励，支持吞吐率-公平性的权衡
        
        Args:
            tot_throughput: 总吞吐率 (Mbps)
            current_rbg_state: 当前RBG分配状态
            bsact: BS动作
            qos_violations: QoS违规次数
            current_goal: 当前目标
            alpha_throughput: 吞吐率权重 (0-1)
            alpha_fairness: 公平性权重 (0-1)，通常 alpha_fairness = 1 - alpha_throughput
        
        Returns:
            r: 总奖励
            jfi: Jain公平性指数
            priority_reward: 优先级奖励
            normalized_throughput: 归一化吞吐率
            normalized_fairness: 归一化公平性
        """
        # 计算原始指标
        avg_throughput = tot_throughput / self.ue_num  # 平均吞吐率 (Mbps)
        
        # Jain's fairness index (JFI) - 范围 [0, 1]
        jfi = (np.sum(current_rbg_state)**2) / (1e-3 + self.ue_num * np.sum([np.sum(v)**2 for v in current_rbg_state]))
        #计算当前bsact对应的jfi,bsact是标识每个M的ueid， e.g. [0,1,2,3,4]是jfi=1, [0,0,0,0,0]是jfi=0.2
        jfi2_rbg_state = []
        for ueid in range(self.ue_num):
            ue_rbg = np.sum([1 for assigned_ue in bsact if assigned_ue == ueid])
            jfi2_rbg_state.append(ue_rbg)
        jfi_2 = (np.sum(jfi2_rbg_state)**2) / (1e-3 + self.ue_num * np.sum([v**2 for v in jfi2_rbg_state]))
        # 碰撞惩罚
        r_c = -3 * self.N_colli[-1]
        
        priority_reward = self._calculate_priority_allocation_reward(bsact) if bsact else 0.1

        # 归一化吞吐率到 [0, ~1] 范围
        # 假设单UE最大吞吐率约为 spec_eff * M * 12 * 14 * 1e-6/5e-4 = 0.336 * spec_eff * M
        # 对于5个UE，平均最大吞吐率约为 1/5*max(spec_eff) * M * 0.336 = 0.336 * 2 * 5 / 5 = 0.672 Mbps
        # max_expected_throughput = 0.672  # 可根据实际情况调整
        max_expected_throughput = 1/self.ue_num * max(ue.spec_eff for ue in self.ues) * self.M * 0.336
        normalized_throughput = min(avg_throughput / max_expected_throughput, 1.0)
        
        # JFI已经在 [0, 1] 范围内
        normalized_fairness = jfi
        
        # 根据不同目标计算奖励
        if current_goal == "Balance Throughput and Fairness":
            r = 20*alpha_throughput * normalized_throughput + 20*alpha_fairness * jfi_2 + r_c * 0.1
        elif current_goal == "Maximize Fairness":
            r = 20*normalized_fairness + r_c * 0.1
        elif current_goal == "Maximize Total Throughput":
            r = 20*normalized_throughput + r_c * 0.1
        else:
            # r = 10*normalized_throughput + 10*normalized_fairness + r_c * 0.1
            r = 100*avg_throughput + 0*jfi+ r_c * 0.1

        self.last_reward = r
        return r, jfi, priority_reward, normalized_throughput, normalized_fairness
    
    # Round Robin Resource Allocation
    def RoundRobin_allocation(self, ues):
        allocation = np.zeros((len(ues), self.M))
        
        # 获取有请求的UE列表
        active_ues = []
        for ue in ues:
            has_request, _ = ue.send_scheduling_request()
            if has_request:
                active_ues.append(ue)
        
        if not active_ues:
            for ue in ues:
                ue.tx_bits.append(0)
            return allocation
        
        # 记录已分配的RBG
        allocated_rbgs = np.zeros(self.M, dtype=bool)
        remaining_rbgs = self.M
        
        np.random.shuffle(active_ues) 

        # 轮流为每个活跃UE分配一个RBG，直到所有RBG都被分配或没有更多请求
        while remaining_rbgs > 0 and active_ues:
            for ue in active_ues[:]:  # 使用副本进行迭代，以便可以移除元素
                # 为当前UE分配一个RBG
                for i in range(self.M):
                    if not allocated_rbgs[i]:
                        allocation[ue.id, i] = 1
                        allocated_rbgs[i] = True
                        remaining_rbgs -= 1
                        break
                
                if remaining_rbgs == 0:
                    break
        
        # 计算每个UE获得的资源和对应可传输的比特数
        for ue in ues:
            actual_allocated = np.sum(allocation[ue.id])
            if actual_allocated > 0:
                ue.tx_bits.append(
                    min(
                        float(ue.buffer),  # 显式转换为浮点数避免类型错误
                        actual_allocated * self.n_sc * self.n_symb * ue.spec_eff
                    )
                )
            else:
                ue.tx_bits.append(0)
        
        return allocation
    def slotted_aloha_allocation(self, ues, p_tx):
        """
        在S-ALOHA中，每个有数据的UE以概率 p_tx 决定在本时隙发送。
        如果决定发送，它会请求所有它需要的RBs。
        """
        allocation = np.zeros((len(ues), self.M))
        for ue in ues:
            tx_attempt = False
            if ue.buffer > 0 and np.random.rand() < p_tx:
                # UE决定发送
                has_request, n_rbgs = ue.send_scheduling_request()
                if has_request:
                    # 随机选择 n_rbgs 个RBs
                    rbgs_to_occupy = np.random.choice(self.M, n_rbgs, replace=False) 
                    allocation[ue.id, rbgs_to_occupy] = 1                   
                    tx_attempt = True
            
            # 计算tx_bits，即使是尝试发送，也要记录
            if tx_attempt:
                ue.tx_bits.append(min(ue.buffer, np.sum(allocation[ue.id]) * self.n_sc * self.n_symb * ue.spec_eff))
            else:
                ue.tx_bits.append(0)
        return allocation
    
    def _calculate_priority_allocation_reward(self, bsact, current_rbg_state=None):
        if len(bsact) == 0:
            return 0.1
    
        # 获取所有用户的p_a值
        user_priorities = np.array([ue.p_a for ue in self.ues])
        
        # 从bsact中统计每个UE分配到的RB数量
        ue_allocations = np.zeros(self.ue_num)
        total_allocated_rbs = 0
        
        for ue_id in bsact:
            ue_allocations[ue_id] += 1
            total_allocated_rbs += 1
        
        if total_allocated_rbs == 0:
            return 0.1
        
        weighted_allocation = np.dot(user_priorities, ue_allocations)
        
        max_possible_weighted = np.max(user_priorities) * total_allocated_rbs
        
        if max_possible_weighted > 0:
            priority_efficiency = weighted_allocation / max_possible_weighted
        else:
            priority_efficiency = 0.1
        
        priority_efficiency = max(priority_efficiency, 0.001)
        priority_efficiency = min(priority_efficiency, 1.0)
        
        return priority_efficiency

class UplinkEnvironment:
    def __init__(self, min_ues, max_ues, M, T_steps, TTI, buffer_size, L_sdu, p_a,
                 tbl_error_rate, cbl_error_rate, scheduling="pf", language=False,
                 alpha_throughput=1.0, alpha_fairness=0.0):
        self.min_ues = min_ues
        self.max_ues = max_ues
        self.M = M
        self.T = T_steps
        self.TTI = TTI
        self.p_a = p_a
        self.buffer_size = buffer_size
        self.L_sdu = L_sdu

        self.tbl_err = tbl_error_rate
        self.cbl_err = cbl_error_rate

        self.scheduling_method = scheduling
        self.language = language
        
        self.alpha_throughput = alpha_throughput
        self.alpha_fairness = alpha_fairness
        
        self.reset()

    def reset(self,multi_obj = False, no_commun_mode=False, tradeoff_test = False):
        self.episode_step = 0

        self.U = np.random.randint(self.min_ues, self.max_ues + 1)
        # print(f"--- New Episode: Resetting environment with {self.U} UEs ---")

        # Initialize BS and UEs
        self.ues = [UserEquipment(u,self.M,self.buffer_size, self.L_sdu, self.p_a[u%3], self.TTI) for u in range(self.U)]
        self.bs = BaseStation(self.ues,self.M, n_sc_per_rb=12, n_symb_per_slot=14,
                            tbl_error_target=self.tbl_err)

        self.current_goal = np.random.choice(self.bs.possible_goals) if multi_obj else "Maximize Total Throughput"
        # print(f"--- System Goal for this episode: {self.current_goal} ---")

        self.last_ue_actions_proc = [np.zeros(self.M, dtype=int) for _ in range(self.U)]

        if not self.language:
            ue_obs_ori = [agent.get_observation(dcm=0) for agent in self.ues]
            bs_obs_ori= self.bs.get_observation(ucm_all=[0]*self.U, dcm_all=[0]*self.U)
            return {"ue_obs": ue_obs_ori, "bs_obs": bs_obs_ori}, None
        else:
            if no_commun_mode:
                others_state = [0] * self.U
                ue_obs_text = [agent.get_observation(dcm=None, language=True, others_state=others_state, no_commun_mode=True) for agent in self.ues]
                return {"ue_obs": ue_obs_text, "bs_obs": None}, None
            else:
                temp_d = np.ones(self.M, dtype=np.int32)*-1
                temp_u = [np.ones(self.M, dtype=np.int32)*-1 for _ in range(self.U)]
                ue_obs_text = [agent.get_observation(dcm=temp_d, language=True, others_state=[0]*self.U) for agent in self.ues]
                bs_obs_text = self.bs.get_observation(ucm_all=temp_u, dcm_all=temp_d, language=True,current_goal=self.current_goal)
                return {"ue_obs": ue_obs_text, "bs_obs": bs_obs_text}, None

    def step(self, ue_actions, bs_actions, ue_agent=None, no_commun_mode=False):
        is_no_commun_mode = (bs_actions is None) or no_commun_mode
        
        for ue in self.ues:
            ue.update_channel_state()
        
        for ue in self.ues:
            ue.arrival(self.episode_step)
        current_ue_needs_for_bshistory = []
        for ue in self.ues:
            needed_rbs = int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))) if ue.buffer > 0 else 0
            needed_rbs = min(needed_rbs, self.M)
            current_ue_needs_for_bshistory.append(needed_rbs)
        
        self.episode_step += 1
        bs_act_proc,coll_count = None,0
        bonusReward = 0  # Initialize bonus reward
        
        if is_no_commun_mode and self.language:
            if ue_agent is not None:
                others_state = [
                    min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), self.M) for ue in self.ues
                ]
                cur_ue_obs_text = [
                    ue.get_observation(dcm=None, language=True, others_state=others_state, no_commun_mode=True) 
                    for ue in self.ues
                ]
                ue_action_info = ue_agent.select_action(
                    cur_ue_obs_text,
                    constraint_type="ue_bitmap",
                    M=self.M,
                )
                ue_act_proc = []
                for action_text in ue_action_info['action_text']:
                    try:
                        bitmap = [int(x.strip()) for x in action_text.split(',')]
                        if len(bitmap) != self.M:
                            bitmap = bitmap[:self.M] + [0] * max(0, self.M - len(bitmap))
                        ue_act_proc.append(bitmap)
                    except:
                        ue_act_proc.append([0] * self.M)
                
                allocation = np.array(ue_act_proc)  # shape (U, M)
                
                for ii, ue in enumerate(self.ues):
                    ue.tx_bits.append(
                        min(
                            ue.buffer,
                            np.sum(allocation[ii]) * self.bs.n_sc * self.bs.n_symb * ue.spec_eff
                        )
                    )
                
                coll_count = 0
                self.bs.rb_state = np.zeros(self.M, dtype=np.int32)
                for i in range(self.M):
                    if allocation[:, i].sum() > 1:
                        allocation[:, i] = np.zeros(self.U)
                        coll_count += 1
                        self.bs.rb_state[i] = -1  # -1 indicates collision
                    else:
                        self.bs.rb_state[i] = np.argmax(allocation[:, i]) if allocation[:, i].sum() > 0 else 666
                
                self.bs.N_colli.append(coll_count)
                
            else:
                allocation = np.zeros((self.U, self.M))
                for ue in self.ues:
                    ue.tx_bits.append(0)
                    
        elif is_no_commun_mode:
            allocation = []
            for ii, ue in enumerate(self.ues):
                allocation.append(ue_actions[ii]['a_bmp'])
                ue.tx_bits.append(
                    min(
                        ue.buffer,
                        np.sum(ue_actions[ii]['a_bmp']) * self.bs.n_sc * self.bs.n_symb * ue.spec_eff
                    )
                )
            allocation = np.stack(allocation)  # shape (U, M)
        elif self.scheduling_method == "pf":
            allocation = self.bs.proportional_fair_allocation(self.ues)
            self.bs.N_colli.append(0)
        elif self.scheduling_method == "rr":
            allocation = self.bs.RoundRobin_allocation(self.ues)
            self.bs.N_colli.append(0)
        elif self.scheduling_method == "saloha":
            allocation = self.bs.slotted_aloha_allocation(self.ues, p_tx=0.5)
             #collision detection
            coll_count =0
            self.bs.rb_state = np.zeros(self.M, dtype=np.int32)  # Reset RB state
            for i in range(self.M):
                if allocation[:,i].sum() > 1:
                    allocation[:,i] = np.zeros(self.U)
                    coll_count += 1
                    self.bs.rb_state[i] = -1  # -1 indicates collision
                else:
                    self.bs.rb_state[i] = np.argmax(allocation[:,i]) if allocation[:,i].sum() > 0 else 666  # 666 indicates no allocation           
            self.bs.N_colli.append(coll_count) # Update collision count
        else:
            if not self.language:    
                allocation = []
                for ii,ue in enumerate(self.ues):
                    allocation.append(ue_actions[ii]['a_bmp'])
                    ue.tx_bits.append(
                        min(
                            ue.buffer,
                            np.sum(ue_actions[ii]['a_bmp'])*self.bs.n_sc*self.bs.n_symb*ue.spec_eff
                        )
                    )
                allocation = np.stack(allocation) #shape (U, M)
            else:
                ue_act_proc, bs_act_proc, bonusReward = self.language_action_proc(ue_actions, bs_actions)
                if ue_agent is not None:
                    others_state = [
                        min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), self.M) for ue in self.ues
                    ]
                    cur_ue_obs_text = [ue.get_observation(dcm=bs_act_proc,language=True,others_state=others_state) for ue in self.ues]
                    ue_action_info = ue_agent.select_action(
                        cur_ue_obs_text,
                        constraint_type="ue_bitmap",
                        M=self.M,
                    )
                    ue_act_proc, bonusReward = self.language_action_proc2(
                        true_ueactions=ue_action_info['action_text'],
                        dcm_instructions=bs_act_proc,
                        others_needs=others_state
                    )
                self.last_ue_actions_proc = ue_act_proc  # Store processed actions for next step
                                
                # print(f"Processed UEs' actions: {ue_act_proc}, BS's action: {bs_act_proc}")
                allocation = np.stack(ue_act_proc)  # shape (U, M)
                for ii,ue in enumerate(self.ues):
                    ue.tx_bits.append(
                        min(
                            ue.buffer,
                            np.sum(allocation[ii])*self.bs.n_sc*self.bs.n_symb*ue.spec_eff
                        )
                    )
                bs_action_for_history = bs_act_proc
                self.bs.update_history(
                    ue_needs=current_ue_needs_for_bshistory,
                    bs_action=bs_action_for_history,
                )
            #collision detection
            coll_count =0
            self.bs.rb_state = np.zeros(self.M, dtype=np.int32)  # Reset RB state
            for i in range(self.M):
                if allocation[:,i].sum() > 1:
                    allocation[:,i] = np.zeros(self.U)
                    coll_count += 1
                    self.bs.rb_state[i] = -1  # -1 indicates collision
                else:
                    self.bs.rb_state[i] = np.argmax(allocation[:,i]) if allocation[:,i].sum() > 0 else 666  # 666 indicates no allocation           
            self.bs.N_colli.append(coll_count) # Update collision count
        
        goodput_u,egy_eff_u = [],[]
        ue_rewards = []
        cur_rbg_u = []
        for ue in self.ues:
            n_rbg = np.sum(allocation[ue.id])
            ue.ep_tot_rbgs += n_rbg
            cur_rbg_u.append(n_rbg)

            if self.language:
                ue.action = ue_act_proc[ue.id]  # Update UE action with processed bitmap

            tbs = n_rbg * self.bs.n_sc * self.bs.n_symb * ue.spec_eff
            bits_to_send = min(ue.buffer, tbs)  # convert to bits
            # print(f"UE {ue.id}({ue.p_a})({ue.spec_eff}) sending {bits_to_send:.2f} bits, with bitmap {allocation[ue.id]}, current buffer {ue.buffer:.2f} bits")

            if  np.random.rand() > self.tbl_err:
                self.bs.Recv[ue.id].append(bits_to_send)
                ue.rx_bits.append(bits_to_send)
            else:
                self.bs.Recv[ue.id].append(0)
                ue.rx_bits.append(0)
            
            g, ee = ue.calculate_statistics()
            goodput_u.append(g)
            egy_eff_u.append(ee)

            ue.update_history(self.bs.rb_state, allocation[ue.id]) if self.language else None

            ue_rewards.append(0) if self.scheduling_method != "ai" else None
            
            ue.remove_bits(bits_to_send)
        
        # print("UEs' total RBGs:", [f"{ue.ep_tot_rbgs:.2f}" for ue in self.ues])
        
        rbg_u = np.array([ue.ep_tot_rbgs for ue in self.ues])
        sum_fairness_index = np.sum(rbg_u)**2 / (1e-3 + self.U * np.sum([ii**2 for ii in rbg_u]))

        g_modified = np.array(goodput_u)
        g_modified[g_modified == 0] = 1     # replace 0 to 1 for goodput
        geo_mertic =np.power(np.prod(g_modified), 1/self.U)
        if self.language and not is_no_commun_mode:
            bs_rewards, jfi, priority_reward, throughput_reward, jfi_reward = self.bs.get_rwd(
                                            np.sum(np.array(goodput_u)),
                                            np.array(cur_rbg_u),
                                            bs_act_proc,
                                            #   qos_violations,
                                            current_goal=self.current_goal,
                                            alpha_throughput=self.alpha_throughput,
                                            alpha_fairness=self.alpha_fairness)
            
            ue_rwdDict = self._calculate_ue_reward(np.sum(np.array(goodput_u)*self.TTI*1e6),coll_count,bonusReward)
            ue_rewards = [ue_rwdDict["total_reward"]]*self.U
        elif is_no_commun_mode:
            # shared_reward = 10.0*sum(goodput_u) - 5*coll_count + 10*sum_fairness_index
            shared_reward = 50.0*sum(goodput_u) - 5*coll_count
            ue_rewards = [shared_reward] * self.U
            bs_rewards = 0  # No BS in no-commun mode
            jfi = sum_fairness_index
            priority_reward = 0
            throughput_reward = 10.0*sum(goodput_u)
            jfi_reward = jfi
        else:
            shared_reward = 10.0*sum(goodput_u) - 5*coll_count
            ue_rewards = [shared_reward]*self.U
            bs_rewards = shared_reward

        stat={ "geo_goodputs":geo_mertic,
               "avg_goodputs":np.mean(goodput_u),
               "avg_energy_efficiency":np.mean(egy_eff_u),
               "collision_rate": self.bs.N_colli[-1]/self.M,
               "fairness_index": jfi if (self.language or is_no_commun_mode) else 0.0,
               "sum_fairness_index": sum_fairness_index,
               "bs_priority_reward": priority_reward if (self.language or is_no_commun_mode) else 0.0,
               "bs_throughput_reward": throughput_reward if (self.language or is_no_commun_mode) else 0.0,
               "bs_jfi_reward": jfi_reward if (self.language or is_no_commun_mode) else 0.0,
               "total_rbg_u": rbg_u,
               "ue_bonus_reward": bonusReward if (self.language or is_no_commun_mode) else 0.0,
            #   "qos_violations": qos_violations,
            #   "qos_violation_rate": qos_violations / self.U if self.U > 0 else 0,
            #   "qos_violation_details": qos_violation_details,
        }
        
        if not self.language and not is_no_commun_mode:
            new_ue_obs_ori = [ue.get_observation(dcm=bs_actions[ue.id]) for ue in self.ues]
            new_bs_obs_ori = self.bs.get_observation(
                        ucm_all=[ue_actions[ue.id]['ac'] for ue in self.ues], 
                        dcm_all=bs_actions
                    )

            done = self.episode_step >= self.T
            info = {
                "ue_rewards": ue_rewards,
                "bs_rewards": bs_rewards,
                "ue_obs": new_ue_obs_ori,
                "bs_obs": new_bs_obs_ori,
                "allocation": allocation,
                "statistics": stat,
                "done": done
            }
        elif is_no_commun_mode:
            # No-communication mode: only UE observations needed
            others_state = [
                min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), self.M) for ue in self.ues
            ]
            new_ue_obs_text = [ue.get_observation(dcm=None, language=True, others_state=others_state, no_commun_mode=True) for ue in self.ues]
            next_state = {"ue_obs": new_ue_obs_text, "bs_obs": None}

            
            done = self.episode_step >= self.T
            return {
                "ue_rewards": ue_rewards,
                "bs_rewards": None,  # No BS in no-commun mode
                "ue_obs": new_ue_obs_text,
                "allocation": allocation,
                "statistics": stat,
                "done": done,
                "cur_ue_obs": cur_ue_obs_text if ue_agent is not None else None,
                "ue_act_info":ue_action_info if ue_agent is not None else None,
            }
        else:
            others_state = [
                        min(int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))), self.M) for ue in self.ues
                    ]
            new_ue_obs_text = [ue.get_observation(dcm=bs_act_proc,language=True,others_state=others_state) for ue in self.ues]
            new_bs_obs_text = self.bs.get_observation(
                        ucm_all=self.last_ue_actions_proc, # e.g., [[0,1,1,...], [0,1,0,...], ...] bitmap of UEs'
                        dcm_all=bs_act_proc,  # e.g., M-length [0,1,2,...], id for each UE                        
                        language=True,
                        current_goal=self.current_goal,
                        timestep=self.episode_step
                    )
            done = self.episode_step >= self.T
            info = {
                "ue_rewards": ue_rewards,
                "bs_rewards": bs_rewards,
                "ue_obs": new_ue_obs_text,
                "bs_obs": new_bs_obs_text,
                "allocation": allocation,
                "statistics": stat,
                "done": done,
                "cur_ue_obs": cur_ue_obs_text if ue_agent is not None else None,
                "ue_act_info":ue_action_info if ue_agent is not None else None,
            }
        return info
    
    def language_action_proc(self, ue_actions, bs_actions):
        """
        ue_actions: shape (U, seq_length) bitmap of RBs selection, e.g., [[1 0 1 ...], [0 1 0 ...], ...]
        bs_actions: shape (1, seq_length) id map of RBs allocation, e.g., [[5 1 2 ...]]
        """
        UE_bonusrwd = 0.0
        #解析BS动作
        bs_action_text = bs_actions[0] 
        
        bs_act_proc = [int(x) for x in bs_action_text[0].strip().strip(',').split(',')]
            
        #解析UE动作
        ue_act_proc = []
        if ue_actions is None: # UEs follow BS instructions
            for ue_idx in range(self.U):
                ue_bitmap = [0] * self.M
                for rb_idx in range(self.M):
                    if bs_act_proc[rb_idx] == ue_idx:
                        ue_bitmap[rb_idx] = 1
                ue_act_proc.append(ue_bitmap)
        else:
            raise NotImplementedError("UE actions processing is not implemented yet.")

        return ue_act_proc,bs_act_proc, UE_bonusrwd
    
    def language_action_proc2(self, true_ueactions, dcm_instructions,others_needs):
        """
        Processes the true UE actions and DCM instructions to generate a bitmap for each UE.
        true_ueactions: e.g., ['1', '0', '1', ...]
        dcm_instructions: e.g., [1, 2, 3] (the DCMs assigned by BS)
        """
        ue_act_proc = []
        bonus = 0.0

        for i, ue_action_text in enumerate(true_ueactions):
                decision = ue_action_text.strip().lower()
                need_i = others_needs[i]

                if decision == '1':
                    # 决策：接受 -> 动作完全遵从BS指令
                    ue_bitmap = [1 if dcm_instructions[rb_idx] == i else 0 for rb_idx in range(self.M)]
                    ue_act_proc.append(ue_bitmap)

                    cur_assigned = sum(ue_bitmap)
                    if cur_assigned != need_i:
                        bonus -= 15.0
                    else:
                        bonus += 10.0

                elif decision == '0':
                    # 决策：修改 -> 执行新的“智能修改”启发式算法
                    ue_bitmap, dcm_instructions, delta_saved = self._perform_intelligent_modification(i, dcm_instructions, others_needs)
                    ue_act_proc.append(ue_bitmap)
                    bonus  += delta_saved

                else:
                    raise ValueError(f"Invalid UE decision: {decision}")
                        
        return ue_act_proc, bonus


    def _perform_intelligent_modification(self, modifying_id, bs_act_proc, others_needs):
        """
        A more robust heuristic algorithm for a UE that decides to 'Modify'.
        This function ONLY determines the action for ue_modifying.
        """
        U = self.U
        M = self.M

        # 初始bitmap：完全遵照BS的指示
        ue_bitmap = [1 if (0 <= bs_act_proc[rb] < U and bs_act_proc[rb] == modifying_id) else 0 for rb in range(M)]
        assigned = sum(ue_bitmap)
        need = int(min(others_needs[modifying_id], M))
        delta_saved = 0.0

        # 工具：统计每个UE当前分配数量
        def count_allocation():
            counts = [0] * U
            for v in bs_act_proc:
                if 0 <= v < U:
                    counts[v] += 1
            return counts

        # 情况1：需求==分配 -> 修改是错误选择，惩罚
        if need == assigned:
            delta_saved -= 20  # 惩罚错误的modify
            return ue_bitmap, bs_act_proc, delta_saved

        # 情况2：需求<分配 -> 释放多余RBs，更新BS指示为未分配(-1)
        elif need < assigned:
            to_release = assigned - need
            # 简单策略：从高索引往回释放；也可换成更复杂启发式
            owned_indices = [idx for idx in range(M) if ue_bitmap[idx] == 1]
            for idx in reversed(owned_indices):
                if to_release <= 0:
                    break
                ue_bitmap[idx] = 0
                bs_act_proc[idx] = -1  # 标记为空闲，后续UE可用
                to_release -= 1
            delta_saved += 15
            return ue_bitmap, bs_act_proc, delta_saved

        # 情况3：需求>分配 -> 从过量分配的其他UE抢占，必要时使用空闲RB
        shortage = need - assigned
        counts = count_allocation()

        # 计算各UE的过量分配余量
        surplus_by_user = {
            uid: max(0, counts[uid] - int(min(others_needs[uid], M)))
            for uid in range(U) if uid != modifying_id
        }

        # 生成可抢占列表（按余量从大到小）
        donors_sorted = sorted(
            [uid for uid, s in surplus_by_user.items() if s > 0],
            key=lambda uid: surplus_by_user[uid],
            reverse=True
        )

        stolen = 0
        # 逐个donor扫描其RB，按需抢占
        for donor in donors_sorted:
            if shortage <= 0:
                break
            # 找到当前分配给该donor的RB索引
            donor_rbs = [idx for idx, v in enumerate(bs_act_proc) if v == donor]
            for idx in donor_rbs:
                if surplus_by_user[donor] <= 0 or shortage <= 0:
                    break
                # 抢占
                bs_act_proc[idx] = modifying_id
                if ue_bitmap[idx] == 0:
                    ue_bitmap[idx] = 1
                surplus_by_user[donor] -= 1
                shortage -= 1
                stolen += 1

        # 如仍有缺口，尝试占用空闲RB
        if shortage > 0:
            free_indices = [idx for idx, v in enumerate(bs_act_proc) if v < 0 or v >= U]
            for idx in free_indices:
                if shortage <= 0:
                    break
                bs_act_proc[idx] = modifying_id
                ue_bitmap[idx] = 1
                shortage -= 1

        delta_saved += 15

        return ue_bitmap, bs_act_proc, delta_saved


    def _calculate_ue_reward(self, tot_throughput, coll_count, bonusReward):
        """
        Calculate the reward for a UE based on its throughput and saved RBGs.
        """
        reward_throughput = tot_throughput / self.U  # 平均吞吐量
        reward_collisions = coll_count * -5
        reward_bonus = bonusReward

        
        return {
            "reward_throughput": reward_throughput,
            "reward_collisions": reward_collisions,
            "reward_bonus": reward_bonus,
            "total_reward": reward_bonus
        }

    def get_heuristic_actions(self, heuristic_type="pf"):
        """
        生成基于启发式算法的UE和BS动作。
        返回的格式与agent输出的格式兼容，以便在训练循环中直接使用。
        """
        if heuristic_type == "pf":
            # 运行PF算法得到分配矩阵
            allocation = self.bs.proportional_fair_allocation(self.ues) # shape: [U, M]
        elif heuristic_type == "rr":
            allocation = self.bs.RoundRobin_allocation(self.ues) # shape: [U, M]
        else:
            raise ValueError("Unknown heuristic type")
            
        ue_actions_tuple = []
        
        # 将分配矩阵转换为 (am, a_bmp, ac) 格式
        ams = []
        a_bmps = []
        acs = []
        
        for i in range(self.U):
            ue_alloc = allocation[i]
            if np.sum(ue_alloc) > 0:
                ams.append(1)
            else:
                ams.append(0)
            a_bmps.append(ue_alloc)
            acs.append(0) # ac可以是一个虚拟值，因为它在启发式算法中没有意义
            
        # BS的动作也可以是虚拟的，或者基于分配结果
        # 这里我们用一个简单的映射：将资源分配给哪个UE
        bs_actions = np.full(self.M, -1, dtype=np.int32)
        for rb_idx in range(self.M):
            allocated_ue = np.where(allocation[:, rb_idx] == 1)[0]
            if len(allocated_ue) > 0:
                bs_actions[rb_idx] = allocated_ue[0]
        
        # 将bs_actions填充/裁剪到长度为U
        # 注意：这只是为了匹配BS Actor的输出维度，实际在环境中可能不会这样使用
        final_bs_actions = np.zeros(self.U, dtype=np.int32)
        # 一个简单的策略：让每个UE的DCM是它自己的ID，如果它获得了任何资源
        for ue_id in range(self.U):
            if np.sum(allocation[ue_id]) > 0:
                final_bs_actions[ue_id] = ue_id % (self.bs.dcm_vocab + 1)
            else:
                 final_bs_actions[ue_id] = 0


        return (np.array(ams), np.array(a_bmps), np.array(acs)), final_bs_actions

class GPT2DiscreteActionAgent:
    def __init__(self, num_rbs, num_ues, device='cuda', model_path=None, train_episodes=1000):
        self.device = device
        self.num_rbs = num_rbs
        self.num_ues = num_ues
        
        if model_path is None:
            raise ValueError("model_path must be provided if args.llm_modelpath is not defined")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.actor_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16
            # torch_dtype=torch.float32
        )
        
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.actor_model = get_peft_model(self.actor_model, lora_config)
        self.actor_model.to(device)
        self.actor_model.print_trainable_parameters()
        
        self.value_model = ValueHeadModuleFn(
            model_name_or_path=model_path,
            model_type="causal",
            use_bf16=True,
        )
        # 添加LoRA到value model
        self.value_model.backbone = get_peft_model(self.value_model.backbone, lora_config)
        self.value_model.to(device)
        
        # 缓存number_token_ids，每次使用时创建新的logits_processor
        self.number_token_ids = self.tokenizer.convert_tokens_to_ids([str(i) for i in range(num_ues)])
        
        # PPO参数 - 与agent.py保持一致
        self.actor_lr = 1e-4
        self.value_lr = 5e-5
        self.clip_epsilon = 0.2
        self.entropy_coef = 0.15
        self.value_loss_coef = 0.5
        self.max_grad_norm = 0.5
        self.ppo_epochs = 3
        self.batch_size = 32
        self.gamma = 0.99
        self.lam = 0.95
        
        self.actor_optimizer = optim.Adam(self.actor_model.parameters(), lr=self.actor_lr)
        self.value_optimizer = optim.Adam(self.value_model.parameters(), lr=self.value_lr)
        
        self.max_training_steps = train_episodes
        # Try to get from args if available and train_episodes is default
        # if 'args' in globals() and hasattr(args, 'train_episodes'):
        #      self.max_training_steps = args.train_episodes

        self.actor_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=self.max_training_steps, eta_min=1e-6)
        self.value_scheduler = CosineAnnealingLR(self.value_optimizer, T_max=self.max_training_steps, eta_min=1e-6)
        
        self.episode_buffer = []
    
    def select_action(self, state_text, is_eval=False):
        """选择动作 - 使用AlternatingLogitsProcessor"""
        inputs = self.tokenizer(state_text, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        prompt_len = input_ids.shape[1]
        
        # 每次都创建新的logits_processor，避免状态累积
        logits_processor = AlternatingLogitsProcessor(
            tokenizer=self.tokenizer,
            number_token_ids=self.number_token_ids
        )
        
        # 生成动作序列 (格式: 0,1,2,0,1)
        generation_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": 2 * self.num_rbs - 1,  # num_rbs个数字 + (num_rbs-1)个逗号
            "do_sample": not is_eval,
            "logits_processor": [logits_processor],
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if not is_eval:
            generation_kwargs["temperature"] = 1.0
        else:
            generation_kwargs["temperature"] = None
            generation_kwargs["top_p"] = None

        with torch.no_grad():
            generated = self.actor_model.generate(**generation_kwargs)
        
        # 提取action部分
        action_tokens = generated[:, prompt_len:]
        action_text = self.tokenizer.decode(action_tokens[0], skip_special_tokens=True)
        
        # 解析为动作列表
        try:
            actions = [int(x.strip()) for x in action_text.split(',')]
            # 确保长度正确
            if len(actions) != self.num_rbs:
                actions = actions[:self.num_rbs] + [0] * (self.num_rbs - len(actions))
        except:
            actions = [0] * self.num_rbs  # 解析失败，默认全部分配给UE0
        
        if is_eval:
            return actions, action_text, None, None
        else:
            # 计算log_prob和entropy
            with torch.no_grad():
                log_prob, entropy = self.compute_log_probs_and_entropy(
                    input_ids, attention_mask, action_tokens
                )
            
            return actions, action_text, action_tokens, log_prob.squeeze()
    
    def compute_log_probs_and_entropy(self, input_ids, attention_mask, target_sequences):
        """计算log_prob和entropy - 复用model.py的逻辑"""
        prompt_len = input_ids.shape[1]
        batch_size = input_ids.shape[0]
        
        # 拼接input和target
        full_sequences = torch.cat([input_ids, target_sequences], dim=1)
        full_attention_mask = torch.cat([
            attention_mask,
            torch.ones(batch_size, target_sequences.shape[1], device=self.device)
        ], dim=1)
        
        # Forward pass
        outputs = self.actor_model(
            input_ids=full_sequences,
            attention_mask=full_attention_mask,
        )
        
        # 提取target部分的logits
        target_len = target_sequences.shape[1]
        target_logits = outputs.logits[:, prompt_len-1:prompt_len+target_len-1, :]
        
        # 计算log_probs
        log_probs_all = torch.nn.functional.log_softmax(target_logits, dim=-1)
        
        # 收集target token的log_prob
        target_log_probs = torch.gather(
            log_probs_all,
            dim=2,
            index=target_sequences.unsqueeze(-1)
        ).squeeze(-1)
        
        # 处理padding
        target_mask = (target_sequences != self.tokenizer.pad_token_id).float()
        target_log_probs = target_log_probs * target_mask
        
        # Sum log probs
        sentence_log_prob = target_log_probs.sum(dim=1)
        
        # Entropy
        probs = torch.nn.functional.softmax(target_logits, dim=-1)
        entropy = -(probs * log_probs_all).sum(dim=-1)
        entropy = (entropy * target_mask).sum(dim=1) / target_mask.sum(dim=1).clamp(min=1)
        
        return sentence_log_prob, entropy
    
    def compute_value(self, state_texts):
        """计算state value"""
        inputs = self.tokenizer(state_texts, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        with torch.no_grad():
            values = self.value_model(input_ids, attention_mask).squeeze()
        
        if values.dim() == 0:
            values = values.unsqueeze(0)
        
        return values.cpu().numpy()
    
    def store_experience(self, state_text, actions, action_text, action_tokens, log_prob, reward, next_state_text, done):
        """存储经验"""
        self.episode_buffer.append({
            'state': state_text,
            'actions': actions,
            'action_text': action_text,
            'action_tokens': action_tokens.detach().cpu() if action_tokens is not None else None,
            'log_prob': log_prob.detach() if log_prob is not None else None,
            'reward': reward,
            'next_state': next_state_text,
            'done': done
        })
    
    def compute_advantages_and_returns(self, experiences):
        """计算GAE - 与agent.py完全一致"""
        states = [exp['state'] for exp in experiences]
        next_states = [exp['next_state'] for exp in experiences]
        rewards = [exp['reward'] for exp in experiences]
        dones = [exp['done'] for exp in experiences]
        
        with torch.no_grad():
            values = self.compute_value(states)
            next_values = self.compute_value(next_states)
        
        advantages = []
        returns = []
        gae = 0
        
        for t in reversed(range(len(experiences))):
            if dones[t]:
                next_value = 0
                gae = 0
            else:
                next_value = next_values[t]
            
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.lam * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        advantages = np.array(advantages)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        returns = np.array(returns)
        
        for i, exp in enumerate(experiences):
            exp['advantage'] = advantages[i]
            exp['return'] = returns[i]
    
    def train_ppo(self):
        """PPO训练 - 与agent.py逻辑一致"""
        if len(self.episode_buffer) == 0:
            return None
        
        self.compute_advantages_and_returns(self.episode_buffer)
        
        all_experiences = self.episode_buffer.copy()
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(self.ppo_epochs):
            indices = np.random.permutation(len(all_experiences))
            
            for start_idx in range(0, len(all_experiences), self.batch_size):
                batch_indices = indices[start_idx:start_idx + self.batch_size]
                batch = [all_experiences[i] for i in batch_indices]
                
                policy_loss, entropy_loss = self.update_policy_batch(batch)
                value_loss = self.update_value_batch(batch)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                total_entropy += -entropy_loss
                
                num_updates += 1
        
        self.episode_buffer = []
        
        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }
    
    def update_policy_batch(self, batch):
        """更新策略网络"""
        self.actor_model.train()
        
        states = [exp['state'] for exp in batch]
        old_log_probs = torch.stack([exp['log_prob'] for exp in batch]).to(self.device)
        advantages = torch.tensor([exp['advantage'] for exp in batch], dtype=torch.float32, device=self.device)
        
        # 准备action_tokens
        action_tokens_list = [exp['action_tokens'] for exp in batch]
        
        # Normalize action_tokens维度
        normalized_sequences = []
        for seq in action_tokens_list:
            if seq.dim() == 0:
                seq = seq.unsqueeze(0)
            elif seq.dim() == 2:
                seq = seq.squeeze(0)
            normalized_sequences.append(seq)
        
        max_action_len = max(seq.shape[0] for seq in normalized_sequences)
        
        padded_action_sequences = []
        for seq in normalized_sequences:
            pad_len = max_action_len - seq.shape[0]
            if pad_len > 0:
                padded = torch.cat([seq, torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)])
            else:
                padded = seq
            padded_action_sequences.append(padded)
        
        action_tokens_tensor = torch.stack(padded_action_sequences).to(self.device)
        
        # Tokenize states
        inputs = self.tokenizer(states, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # 计算当前log_probs
        cur_log_probs, entropies = self.compute_log_probs_and_entropy(
            input_ids, attention_mask, action_tokens_tensor
        )
        
        # PPO clip
        ratio = torch.exp(cur_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        entropy_loss = -entropies.mean() * self.entropy_coef
        total_loss = policy_loss
        
        self.actor_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_model.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        
        return policy_loss.item(), entropy_loss.item()
    
    def update_value_batch(self, batch):
        """更新价值网络"""
        self.value_model.train()
        
        states = [exp['state'] for exp in batch]
        returns = torch.tensor([exp['return'] for exp in batch], dtype=torch.float32, device=self.device)
        
        inputs = self.tokenizer(states, return_tensors='pt', padding=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        predicted_values = self.value_model(input_ids, attention_mask).squeeze()
        
        if predicted_values.dim() == 0:
            predicted_values = predicted_values.unsqueeze(0)
        
        value_loss = nn.MSELoss()(predicted_values, returns) * self.value_loss_coef
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), self.max_grad_norm)
        self.value_optimizer.step()
        
        return value_loss.item()
    
    def update_lr(self):
        """更新学习率"""
        self.actor_scheduler.step()
        self.value_scheduler.step()
    
    def get_lr(self):
        """获取当前学习率"""
        return {
            'actor_lr': self.actor_optimizer.param_groups[0]['lr'],
            'value_lr': self.value_optimizer.param_groups[0]['lr']
        }
    
    def save_model(self, save_path):
        """保存LoRA adapter权重和优化器状态"""
        os.makedirs(save_path, exist_ok=True)
        
        # 保存actor model的LoRA权重
        actor_path = os.path.join(save_path, 'actor_adapters')
        self.actor_model.save_pretrained(actor_path)
        
        # # 保存value model
        # value_path = os.path.join(save_path, 'value_model.pt')
        # torch.save({
        #     'value_model_state_dict': self.value_model.state_dict(),
        #     'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
        #     'value_optimizer_state_dict': self.value_optimizer.state_dict(),
        # }, value_path)
        
        print(f"Model saved to {save_path}")
    
    def load_model(self, load_path):
        """加载LoRA adapter权重和优化器状态"""
        # 加载actor model的LoRA权重
        actor_path = os.path.join(load_path, 'actor_adapters')
        from peft import PeftModel
        self.actor_model = PeftModel.from_pretrained(
            self.actor_model.base_model.model,
            actor_path,
            is_trainable=True
        )
        self.actor_model.to(self.device)
        
    #     # 加载value model和优化器
    #     value_path = os.path.join(load_path, 'value_model.pt')
    #     checkpoint = torch.load(value_path, map_location=self.device)
    #     self.value_model.load_state_dict(checkpoint['value_model_state_dict'])
    #     self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
    #     self.value_optimizer.load_state_dict(checkpoint['value_optimizer_state_dict'])
        
    #     print(f"Model loaded from {load_path}")

class AlternatingLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, number_token_ids,separator_token: str = ","):
        self.number_token_ids = number_token_ids
        self.number_token_ids_tensor = None
        
        self.separator_token_id = tokenizer.encode(separator_token, add_special_tokens=False)[0]
        self.prompt_length = -1

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.prompt_length == -1:
            self.prompt_length = input_ids.shape[-1]
        
        if self.number_token_ids_tensor is None:
            self.number_token_ids_tensor = torch.tensor(
                self.number_token_ids, 
                dtype=torch.long, 
                device=scores.device
            )

        batch_size = input_ids.shape[0]
        vocab_size = scores.shape[-1]
        
        valid_number_ids = self.number_token_ids_tensor[self.number_token_ids_tensor < vocab_size]
        if len(valid_number_ids) == 0:
            raise ValueError(f"No valid token IDs found in number_token_ids")

        generated_ids = input_ids[:, self.prompt_length:]

        mask = torch.full_like(scores, float('-inf'))

        for i in range(batch_size):
            last_token_id = None
            if generated_ids.shape[-1] > 0:
                last_token_id = generated_ids[i, -1].item()

            if last_token_id is None or last_token_id == self.separator_token_id:
                mask[i].index_fill_(0, valid_number_ids, 0)
            elif last_token_id in self.number_token_ids:
                if self.separator_token_id < vocab_size:
                    mask[i, self.separator_token_id] = 0
            else:
                if self.separator_token_id < vocab_size:
                    mask[i, self.separator_token_id] = 0

        return scores + mask

class ValueHeadModuleFn(nn.Module):
    def __init__(self, model_name_or_path: str, model_type: str = "causal",use_bf16: bool = False, quantization_bits: int = None):
        super().__init__()
        self._model_type = model_type
        self._model_name_or_path = model_name_or_path
        self._use_bf16 = use_bf16
        self._quantization_bits = quantization_bits

        self.initialize()
    def initialize(self):    
        config = AutoConfig.from_pretrained(self._model_name_or_path)   
        if hasattr(config,"hidden_size"):
            self._hidden_size = config.hidden_size
        elif hasattr(config,"n_embd"):
            self._hidden_size = config.n_embd
        else:
            raise AttributeError(f"无法从模型配置中获取hiddent_size大小")
       
        load_kwargs = {
            "low_cpu_mem_usage": True,
            "use_cache": False,
        }
        
        if self._quantization_bits == 8:
            from transformers import BitsAndBytesConfig
            load_kwargs.update({
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_8bit=True,
                    load_in_8bit_fp32_cpu_offload=False,
                    bnb_8bit_quant_type="nf4",
                    bnb_8bit_use_double_quant=True,
                    bnb_8bit_compute_dtype=torch.bfloat16 if self._use_bf16 else torch.float16, 
                )
            })
        elif self._quantization_bits == 4:
            from transformers import BitsAndBytesConfig
            load_kwargs.update({
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if self._use_bf16 else torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            })
        else:
            model_dtype = torch.float32
            if self._use_bf16:
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                    model_dtype = torch.bfloat16
                    print(f"为 {self._model_name_or_path} 启用 bfloat16。")
                else:
                    print(f"警告: 请求为 {self._model_name_or_path} 使用 bfloat16,但当前设备不支持。将使用 float32。")
            load_kwargs["torch_dtype"] = model_dtype

        self.backbone = AutoModelForCausalLM.from_pretrained(
            self._model_name_or_path,
            **load_kwargs
        )
        
        self.value_head_op = torch.nn.Sequential(
            torch.nn.Linear(self._hidden_size, 1024),
            torch.nn.ReLU(), 
            torch.nn.Linear(1024, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 1)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True)
        last_hidden_state = outputs.hidden_states[-1]
        if self._model_type == "causal":
            model_head = last_hidden_state[:, -1, :]
        else:
            model_head = last_hidden_state[:, 0, :]
        value = self.value_head_op(model_head.to(torch.float32))
        return value

def evaluate_agent(agent, env, num_eval_episodes=3, system_prompt=None, **kwargs): 
    all_episode_throughputs = []
    all_episode_fairness = []
    all_episode_rb_allocations = []
    
    for eval_ep in range(num_eval_episodes):
        state_dict, _ = env.reset()
        
        for i, ue in enumerate(env.ues):
            ue.spec_eff = [0.45, 1.0, 0.85, 2.0, 0.15][i]
            ue.buffer = 10000
            # ue.spec_eff = 0.85
        
        episode_rb_alloc = np.zeros(5)
        episode_throughputs = []
        episode_fairness_scores = []
        
        for step in range(env.T):
            state_text = state_dict['bs_obs']
            
            # Note: We no longer inject system_prompt directly here to avoid structure mismatch.
            # Instead, we expect the environment to be initialized with parameters parsed from the prompt.
                
            actions, action_text, _, _ = agent.select_action(state_text, is_eval=True)
            bs_actions = [[action_text]]
            step_info = env.step(ue_actions=None, bs_actions=bs_actions)
            
            for ue_id in actions:
                if 0 <= ue_id < 5:
                    episode_rb_alloc[ue_id] += 1
            
            # # 记录吞吐率和公平性 (如果step_info中有)
            # if 'throughput' in step_info:
            #     episode_throughputs.append(step_info['throughput'])
            # if 'fairness' in step_info:
            #     episode_fairness_scores.append(step_info['fairness'])
            
            state_dict = {'bs_obs': step_info['bs_obs']}
            
            if step_info['done']:
                break
        total_bits = sum([np.sum(bitlist) for bitlist in env.bs.Recv.values()])
        avg_throughput = total_bits / (env.T * env.TTI * 1e6)  # Mbps
        rbg_per_ue = np.array([ue.ep_tot_rbgs for ue in env.ues])
        jfi = (np.sum(rbg_per_ue) ** 2) / (len(rbg_per_ue) * np.sum(rbg_per_ue ** 2) + 1e-8)
        episode_throughputs.append(avg_throughput)
        episode_fairness_scores.append(jfi)

        total_rbs = episode_rb_alloc.sum()
        if total_rbs > 0:
            rb_allocation_ratio = episode_rb_alloc / total_rbs
        else:
            rb_allocation_ratio = np.zeros(5)
        
        all_episode_rb_allocations.append(rb_allocation_ratio)
        
        if episode_throughputs:
            all_episode_throughputs.append(np.mean(episode_throughputs))
        if episode_fairness_scores:
            all_episode_fairness.append(np.mean(episode_fairness_scores))
        
        # print(f"  Eval {eval_ep+1}: RB Allocation={episode_rb_alloc}, Ratio={rb_allocation_ratio}")
    
    avg_rb_allocation = np.mean(all_episode_rb_allocations, axis=0)
    std_rb_allocation = np.std(all_episode_rb_allocations, axis=0)
    
    eval_metrics = {
        'avg_rb_allocation': avg_rb_allocation,
        'std_rb_allocation': std_rb_allocation,
    }
    
    if all_episode_throughputs:
        eval_metrics['avg_throughput'] = np.mean(all_episode_throughputs)
        eval_metrics['std_throughput'] = np.std(all_episode_throughputs)
    
    if all_episode_fairness:
        eval_metrics['avg_fairness'] = np.mean(all_episode_fairness)
        eval_metrics['std_fairness'] = np.std(all_episode_fairness)
    
    # Print evaluation results
    print(f"\n{'='*70}")
    print("Results:")
    print(f"{'='*70}")
    print(f"Average RB Allocation Ratio:")
    # for ue_id in range(5):
    #     print(f"  UE{ue_id}: {avg_rb_allocation[ue_id]*100:.2f}% (±{std_rb_allocation[ue_id]*100:.2f}%)")
    
    if 'avg_throughput' in eval_metrics:
        print(f"\nAverage Throughput: {eval_metrics['avg_throughput']:.3f} Mbps (±{eval_metrics['std_throughput']:.3f})")
    
    if 'avg_fairness' in eval_metrics:
        print(f"Average Fairness Index: {eval_metrics['avg_fairness']:.4f} (±{eval_metrics['std_fairness']:.4f})")
    
    return eval_metrics


class MacAgent:
    """
    Wrapper class for the BS-Agent to be used as a demo tool.
    Allows dynamic configuration based on system prompt analysis.
    """
    def __init__(self, model_path, num_rbs=5, num_ues=5, device='cuda', load_checkpoint_path=None, model_registry=None):
        self.device = device
        self.default_num_rbs = num_rbs
        self.default_num_ues = num_ues
        self.model_path = model_path
        self.current_num_rbs = num_rbs
        self.current_num_ues = num_ues
        
        # Registry for specialized models: {(num_ues, num_rbs): checkpoint_path}
        self.model_registry = model_registry if model_registry else {}
        self.default_checkpoint = load_checkpoint_path
        
        print("Initializing MacAgent Base Model...")
        # Initialize the agent with default configuration first
        self.agent = GPT2DiscreteActionAgent(
            num_rbs=num_rbs, 
            num_ues=num_ues, 
            device=device, 
            model_path=model_path,
            train_episodes=1
        )

        
        if self.default_checkpoint:
            self.agent.load_model(self.default_checkpoint)
        
        print("MacAgent Ready.")

    def _parse_prompt_for_config(self, prompt):
        """
        Intelligently parse the system prompt to extract environment parameters.
        Looks for patterns like "N UEs", "M RBs", "N users", "M resource blocks".
        """
        config = {}
        
        # Regex for User Equipment count
        ue_patterns = [
            r'(\d+)\s*UEs?',
            r'(\d+)\s*users?',
            r'number of users\s*[:=]\s*(\d+)',
            r'UE count\s*[:=]\s*(\d+)'
        ]
        for pattern in ue_patterns:
            match = re.search(pattern, prompt, re.IGNORECASE)
            if match:
                config['num_ues'] = int(match.group(1))
                break
                
        # Regex for Resource Block count
        rb_patterns = [
            r'(\d+)\s*RBs?',
            r'(\d+)\s*RBGs?',
            r'(\d+)\s*resource blocks?',
            r'M\s*=\s*(\d+)'
        ]
        for pattern in rb_patterns:
            match = re.search(pattern, prompt, re.IGNORECASE)
            if match:
                config['num_rbs'] = int(match.group(1))
                break
                
        return config

    def _update_agent_if_needed(self, required_ues, required_rbs):
        """
        Re-initialize or update agent if dimensions change or specialized model is available.
        """
        target_checkpoint = self.default_checkpoint
        
        # Check if we have a specialized model for this config
        if (required_ues, required_rbs) in self.model_registry:
            target_checkpoint = self.model_registry[(required_ues, required_rbs)]
            print(f"  [Auto-Config] Found specialized expert model for {required_ues}UEs/{required_rbs}RBs.")
        
        # If dimensions changed, we MUST re-init the agent structure (tokenizer ids etc)
        if required_ues != self.current_num_ues or required_rbs != self.current_num_rbs:
            print(f"  [Auto-Config] Re-initializing Agent Structure: {self.current_num_ues}UEs -> {required_ues}UEs, {self.current_num_rbs}RBs -> {required_rbs}RBs")
            self.agent = GPT2DiscreteActionAgent(
                num_rbs=required_rbs, 
                num_ues=required_ues, 
                device=self.device, 
                model_path=self.model_path,
                train_episodes=1
            )
            # Update current state
            self.current_num_ues = required_ues
            self.current_num_rbs = required_rbs
            
            if target_checkpoint:
                print(f"  [Auto-Config] Loading weights from: {target_checkpoint}")
                try:
                    self.agent.load_model(target_checkpoint)
                except Exception as e:
                    print(f"  [Warning] Failed to load checkpoint: {e}. Using base model.")
        
        elif target_checkpoint != self.default_checkpoint: 
             print(f"  [Auto-Config] Switching to specialized expert model: {target_checkpoint}")
             self.agent.load_model(target_checkpoint)

    def run(self, system_prompt, num_steps=30, packet_arrival=[0.0, 0.0, 0.0]):
        """
        Run the agent with intelligent parsing of the system prompt.
        """
        print("\n" + "="*50)
        print("MAC Agent: analyzing System Prompt...")
        
        # 1. Parse Prompt
        extracted_config = self._parse_prompt_for_config(system_prompt)
        
        target_ues = extracted_config.get('num_ues', self.default_num_ues)
        target_rbs = extracted_config.get('num_rbs', self.default_num_rbs)
        
        print(f"  [Analysis] Detected Scenario Requirements from Prompt:")
        print(f"    - User Count (N): {target_ues} (Default: {self.default_num_ues})" if 'num_ues' in extracted_config else f"    - User Count (N): {self.default_num_ues} (Default used)")
        print(f"    - Resource Blocks (M): {target_rbs} (Default: {self.default_num_rbs})" if 'num_rbs' in extracted_config else f"    - Resource Blocks (M): {self.default_num_rbs} (Default used)")
        
        self._update_agent_if_needed(target_ues, target_rbs)
        
        env = UplinkEnvironment(
            min_ues=target_ues,
            max_ues=target_ues,
            M=target_rbs,
            T_steps=num_steps,
            TTI=5e-4,
            buffer_size=10e9,
            L_sdu=256,
            p_a=packet_arrival,
            tbl_error_rate=0,
            cbl_error_rate=0,
            scheduling="language",
            language=True,
            alpha_throughput=1.0,
            alpha_fairness=0.4
        )
        
        print(f"  [Execution] Running simulation with specialized {target_ues}UE/{target_rbs}RB configuration...")
        
        metrics = evaluate_agent(self.agent, env, num_eval_episodes=3, system_prompt=system_prompt)
        
        print("="*50 + "\n")
        
        return {
            "throughput": metrics.get('avg_throughput', 0),
            "fairness": metrics.get('avg_fairness', 0),
            "rb_allocation": metrics.get('avg_rb_allocation', [])
        }


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"

    UECOUNT = 5 #3-5
    RBCOUNT = 3 #3-5

    agent = MacAgent(
        model_path="/home/zj-xz/data_trx/Llama-3.2-1B",
        load_checkpoint_path="/home/zj-xz/data_trx/checkpoints/llm_dynamicU3-5_maxTh/episode_4500",
    )
    prompt_a = f"""
    System: You are a MAC scheduler in a 5G/6G wireless network. We now have {UECOUNT} users and {RBCOUNT} Resource Blocks available.
    Try to maximize system throughput as much as possible.
    """
    agent.run(prompt_a)


    # expert_models = {
    # (5, 5): "/home/zj-xz/data_trx/checkpoints/llm_dynamicU3-5_maxTh/episode_4500",
    # # (5, 5): "/home/zj-xz/data_trx/checkpoints/llm_dynamicU3-5_initbuff/episode_2100"
    # }
