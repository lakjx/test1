import numpy as np
from gym import spaces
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
        """
        改进的观测函数，提供更丰富的实时状态信息
        """
        # 计算需要的RB数量
        ot = int(np.ceil(self.buffer / (self.spec_eff * 12 * 14))) if self.buffer > 0 else 0
        ot = min(ot, self.total_RBGs)  # 不能超过总RB数
        
        if language:
            # 获取历史信息
            history_info = self.get_history_info()
            
            if no_commun_mode:
                # No communication mode: UE直接选择RB bitmap
                others_ot = ",".join(map(str, others_state)) if others_state else "unknown"
                
                ue_query_prompt = f"""Task: Select Resource Blocks for data transmission without BS coordination.
Your ID is {self.id}, You need {ot} RBs out of total {self.total_RBGs} RBs available.
Other UEs need RBs: {others_ot}.
{history_info}
Output format: comma-separated binary sequence (1=select RB, 0=not select)
Example: 1,0,1,0,0 (for 5 RBs, selecting RB 0 and 2)
Decision:"""
            else:
                # Original communication mode
                if all(np.array(dcm) == -1):
                    self.instruct_from_bs = [0] * self.total_RBGs
                else:
                    self.instruct_from_bs = [1 if item == self.id else 0 for item in dcm ]  # 将dcm转换为0/1位图
                #其他UE需要的RBs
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
            # 计算当前缓冲区数据量所需的RBG数量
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

        # 添加历史记录
        self.history_length = 3  # 记录过去3个时刻
        self.ue_needs_history = []
        self.bs_actions_history = []
        
        # 定义观察空间
        # c: 信道信息向量 - 每个RB的状态 (0, 1, ..., U, U+1)
        # g: 从每个UE接收到的标准化比特数 (0-1)
        # η: 每个UE的频谱效率
        self.observation_space = spaces.Dict({
            'c': spaces.Box(low=0, high=self.ue_num+1, shape=(self.M,), dtype=np.int32),
            'g': spaces.Box(low=0, high=1, shape=(self.ue_num,), dtype=np.float32),
            'eta': spaces.Box(low=2, high=4, shape=(self.ue_num,), dtype=np.float32)
        })
        # 定义动作空间  对于每个UE，决定发送哪个DCM (0表示不发送)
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
        """更新历史记录"""
        self.ue_needs_history.append(ue_needs.copy())
        self.bs_actions_history.append(bs_action.copy() if isinstance(bs_action, (list, np.ndarray)) else bs_action)
        
        # 只保留最近的history_length个时刻
        if len(self.ue_needs_history) > self.history_length:
            self.ue_needs_history.pop(0)
            self.bs_actions_history.pop(0)
    def get_observation(self,ucm_all,dcm_all,language=False,current_goal="",timestep=0):
        # c: 信道信息向量
        c = self.rb_state.copy()
        
        # g: 从每个UE接收到的标准化比特数
        last_recv = np.array([self.Recv[ue_id][-1] if self.Recv[ue_id] else 0 for ue_id in range(self.ue_num)])
        max_recv = max(last_recv.max(), 1)  # 避免除零错误
        g = last_recv / max_recv
        
        # η: 每个UE的频谱效率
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

            print(f"BS channel info: {c_text}")
            
            # 当前时刻UE信息##########加入pre后引入
            current_ue_info = []
            current_ue_needs = []
            for ue in self.ues:
                needed_rbs = int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))) if ue.buffer > 0 else 0
                current_ue_needs.append(needed_rbs)
                current_ue_info.append(f"UE{ue.id}: spec_eff={ue.spec_eff:.2f}, needs={needed_rbs}RBs")
                # current_ue_info.append(f"UE{ue.id}: data_rate={ue.p_a:.2f}, needs={needed_rbs}RBs")
            history_info = self._format_history_info()
            bs_query_prompt = f"""Task: Allocate {self.M} RBs to {self.ue_num} UEs at time step {timestep}
            Current UE Status: {'; '.join(current_ue_info)}
            Current RBs Status: {channel_info}
            {history_info}
            Output format: comma-separated UE IDs
            Allocation:"""

            return "\n".join(line.strip() for line in bs_query_prompt.splitlines()).strip()
            # ue_info = []
            # for ue in self.ues:
            #     needed_rbs = int(ue.buffer / (ue.spec_eff * 12 * 14))
            #     ue_info.append(f"UE{ue.id}: data_rate={ue.p_a:.2f}, needs={needed_rbs}RBs, last={" ".join(map(str,dcm_all))}")

            # bs_query_prompt = f"""Task: Allocate {self.M} RBs to {self.ue_num} UEs at time step {timestep}
            # UE Status: {'; '.join(ue_info)}
            # RBs Status: {channel_info}
            # Output format: comma-separated UE IDs
            # Allocation:"""

            # return "\n".join(line.strip() for line in bs_query_prompt.splitlines()).strip()
        else:
            s_ori = {'c': c, 'g': g, 'eta': eta, 'ucm': ucm_all, 'dcm': dcm_all}
            return s_ori
    def _format_history_info(self):
        """格式化历史信息为字符串"""
        if not self.ue_needs_history:
            return "History: No previous data"
        
        history_lines = []
        history_lines.append("History:")
        
        # 从最旧到最新显示历史
        for i, (ue_needs, bs_action) in enumerate(zip(
            self.ue_needs_history, self.bs_actions_history)):
            
            step_offset = len(self.ue_needs_history) - i
            ue_needs_str = ",".join([f"{ue_needs[j]}" for j in range(len(ue_needs))])
            
            # 处理bs_action，确保它是列表格式
            if isinstance(bs_action, str):
                # 如果是字符串格式如 "0,1,2,0,1"，直接使用
                bs_action_str = bs_action
            elif isinstance(bs_action, (list, np.ndarray)):
                # 如果是列表格式，转换为字符串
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
    
        allocation = np.zeros((len(ues), self.M))
        requests = []
        for ue in ues:
            has_request, n_rbgs = ue.send_scheduling_request()
            if has_request:
                # 计算PF优先级指标: 瞬时速率 / 平均吞吐量
                pf_metric = ue.spec_eff / (ue.avg_throughput + 1e-6) 
                requests.append((ue, n_rbgs, pf_metric))
        
        # 按照PF指标降序排序
        requests.sort(key=lambda x: x[2], reverse=True)
        
        # 分配资源
        remaining_rbgs = self.M
        allocated_rbgs = np.zeros(self.M, dtype=bool)  # 跟踪已分配的RBG
        
        for ue, n_rbgs_requested, _ in requests:
            if remaining_rbgs <= 0:
                break
                
            # 分配资源数量 = min(请求数量, 剩余数量)
            n_rbgs_to_allocate = min(n_rbgs_requested, remaining_rbgs)
            
            # 寻找n_rbgs_to_allocate个未分配的RBG
            count = 0
            for i in range(self.M):
                if not allocated_rbgs[i]:
                    allocation[ue.id, i] = 1
                    allocated_rbgs[i] = True
                    count += 1
                    if count >= n_rbgs_to_allocate:
                        break
            
            remaining_rbgs -= n_rbgs_to_allocate
            
            # 计算分配到的实际RBG数量
            actual_allocated = np.sum(allocation[ue.id])
            
            # 更新UE的tx_bits
            ue.tx_bits.append(
                min(
                    ue.buffer, 
                    actual_allocated * self.n_sc * self.n_symb * ue.spec_eff
                )
            )
        # 为未获得资源的UE添加0传输
        for ue in ues:
            if np.sum(allocation[ue.id]) == 0:
                ue.tx_bits.append(0)        
        return allocation
    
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
        
        # 计算加权分配：高p_a用户获得的资源权重更高
        weighted_allocation = np.dot(user_priorities, ue_allocations)
        
        # 计算最大可能的加权分配（所有资源都给最高p_a用户）
        max_possible_weighted = np.max(user_priorities) * total_allocated_rbs
        
        if max_possible_weighted > 0:
            priority_efficiency = weighted_allocation / max_possible_weighted
        else:
            priority_efficiency = 0.1
        
        # 确保返回值在有效范围内
        priority_efficiency = max(priority_efficiency, 0.001)
        priority_efficiency = min(priority_efficiency, 1.0)
        
        return priority_efficiency
        # # 获取所有用户的p_a值
        # user_priorities = np.array([ue.p_a for ue in self.ues])
        # current_allocations = np.array(current_rbg_state)

        # max_possible_weighted = np.max(user_priorities) * np.sum(current_allocations)

        # weighted_allocation = np.dot(user_priorities, current_allocations)
        # if max_possible_weighted > 0:
        #     priority_efficiency = weighted_allocation / max_possible_weighted
        # else:
        #     priority_efficiency = 0.0

        # return priority_efficiency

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
        self.language = language  # 是否使用语言模型进行调度
        
        # 吞吐率-公平性权衡参数
        self.alpha_throughput = alpha_throughput
        self.alpha_fairness = alpha_fairness
        
        self.reset()

    def reset(self,multi_obj = False, no_commun_mode=False, tradeoff_test = False):
        self.episode_step = 0

        self.U = np.random.randint(self.min_ues, self.max_ues + 1)
        print(f"--- New Episode: Resetting environment with {self.U} UEs ---")

        # Initialize BS and UEs
        self.ues = [UserEquipment(u,self.M,self.buffer_size, self.L_sdu, self.p_a[u%3], self.TTI) for u in range(self.U)]
        self.bs = BaseStation(self.ues,self.M, n_sc_per_rb=12, n_symb_per_slot=14,
                            tbl_error_target=self.tbl_err)
        # if not tradeoff_test:
        #     spec_eff_list =  np.random.permutation([1.2, 1.0, 0.85, 0.45, 0.15])
        #     for idx, ue in enumerate(self.ues):
        #         ue.spec_eff = spec_eff_list[idx % len(spec_eff_list)]
        #         ue.buffer = 20000
        #         print(f"UE{ue.id} initialized with spec_eff: {ue.spec_eff}")
        self.current_goal = np.random.choice(self.bs.possible_goals) if multi_obj else "Maximize Total Throughput"
        print(f"--- System Goal for this episode: {self.current_goal} ---")

        self.last_ue_actions_proc = [np.zeros(self.M, dtype=int) for _ in range(self.U)]

        if not self.language:
            ue_obs_ori = [agent.get_observation(dcm=0) for agent in self.ues]
            bs_obs_ori= self.bs.get_observation(ucm_all=[0]*self.U, dcm_all=[0]*self.U)
            return {"ue_obs": ue_obs_ori, "bs_obs": bs_obs_ori}, None
        else:
            if no_commun_mode:
                # No communication mode: only UE observations needed
                others_state = [0] * self.U  # Initial state, all UEs need 0 RBs
                ue_obs_text = [agent.get_observation(dcm=None, language=True, others_state=others_state, no_commun_mode=True) for agent in self.ues]
                return {"ue_obs": ue_obs_text, "bs_obs": None}, None
            else:
                # Original communication mode
                temp_d = np.ones(self.M, dtype=np.int32)*-1
                temp_u = [np.ones(self.M, dtype=np.int32)*-1 for _ in range(self.U)]
                ue_obs_text = [agent.get_observation(dcm=temp_d, language=True, others_state=[0]*self.U) for agent in self.ues]
                bs_obs_text = self.bs.get_observation(ucm_all=temp_u, dcm_all=temp_d, language=True,current_goal=self.current_goal)
                return {"ue_obs": ue_obs_text, "bs_obs": bs_obs_text}, None

    def step(self, ue_actions, bs_actions, ue_agent=None, no_commun_mode=False):
        # Handle no-communication mode (bs_actions is None or no_commun_mode flag)
        is_no_commun_mode = (bs_actions is None) or no_commun_mode
        
        # Update channel states for all UEs
        for ue in self.ues:
            ue.update_channel_state()
        
        # Arrivals
        for ue in self.ues:
            ue.arrival(self.episode_step)
        current_ue_needs_for_bshistory = []
        for ue in self.ues:
            needed_rbs = int(np.ceil(ue.buffer / (ue.spec_eff * 12 * 14))) if ue.buffer > 0 else 0
            needed_rbs = min(needed_rbs, self.M)  # 不能超过总RB数
            current_ue_needs_for_bshistory.append(needed_rbs)
        
        self.episode_step += 1
        # Resource allocation (non-contiguous RBG selection)
        bs_act_proc,coll_count = None,0
        bonusReward = 0  # Initialize bonus reward
        
        if is_no_commun_mode and self.language:
            # No-communication language mode: UE agents directly select RB bitmaps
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
                # Process UE actions directly to bitmap format
                ue_act_proc = []
                for action_text in ue_action_info['action_text']:
                    try:
                        # Parse comma-separated binary sequence
                        bitmap = [int(x.strip()) for x in action_text.split(',')]
                        # Ensure correct length
                        if len(bitmap) != self.M:
                            bitmap = bitmap[:self.M] + [0] * max(0, self.M - len(bitmap))
                        ue_act_proc.append(bitmap)
                    except:
                        # Fallback: all zeros if parsing fails
                        ue_act_proc.append([0] * self.M)
                
                allocation = np.array(ue_act_proc)  # shape (U, M)
                
                # Calculate transmitted bits for each UE
                for ii, ue in enumerate(self.ues):
                    ue.tx_bits.append(
                        min(
                            ue.buffer,
                            np.sum(allocation[ii]) * self.bs.n_sc * self.bs.n_symb * ue.spec_eff
                        )
                    )
                
                # Collision detection for no_commun mode
                coll_count = 0
                self.bs.rb_state = np.zeros(self.M, dtype=np.int32)
                for i in range(self.M):
                    if allocation[:, i].sum() > 1:
                        # Collision: set all conflicting allocations to 0
                        allocation[:, i] = np.zeros(self.U)
                        coll_count += 1
                        self.bs.rb_state[i] = -1  # -1 indicates collision
                    else:
                        self.bs.rb_state[i] = np.argmax(allocation[:, i]) if allocation[:, i].sum() > 0 else 666
                
                self.bs.N_colli.append(coll_count)
                
            else:
                # Fallback if no ue_agent provided
                allocation = np.zeros((self.U, self.M))
                for ue in self.ues:
                    ue.tx_bits.append(0)
                    
        elif is_no_commun_mode:
            # No-communication mode: only UE actions, no BS coordination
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
                    # if ue_actions[ii]['am'] == 1:
                    allocation.append(ue_actions[ii]['a_bmp'])
                    ue.tx_bits.append(
                        min(
                            ue.buffer,
                            np.sum(ue_actions[ii]['a_bmp'])*self.bs.n_sc*self.bs.n_symb*ue.spec_eff
                        )
                    )
                    # else:
                    #     allocation.append(np.zeros(self.M))
                    #     ue.tx_bits.append(0)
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
                                
                print(f"Processed UEs' actions: {ue_act_proc}, BS's action: {bs_act_proc}")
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
        
        # Transmission
        goodput_u,egy_eff_u = [],[]
        ue_rewards = []
        cur_rbg_u = []
        for ue in self.ues:
            #计算总公平系数  
            n_rbg = np.sum(allocation[ue.id])
            ue.ep_tot_rbgs += n_rbg
            cur_rbg_u.append(n_rbg)

            if self.language:
                ue.action = ue_act_proc[ue.id]  # Update UE action with processed bitmap

            # calculate TBS
            tbs = n_rbg * self.bs.n_sc * self.bs.n_symb * ue.spec_eff
            bits_to_send = min(ue.buffer, tbs)  # convert to bits
            print(f"UE {ue.id}({ue.p_a})({ue.spec_eff}) sending {bits_to_send:.2f} bits, with bitmap {allocation[ue.id]}, current buffer {ue.buffer:.2f} bits")

            # success if no collision and below TBLER
            if  np.random.rand() > self.tbl_err:
                self.bs.Recv[ue.id].append(bits_to_send)
                ue.rx_bits.append(bits_to_send)
            else:
                self.bs.Recv[ue.id].append(0)
                ue.rx_bits.append(0)
            
            # calculate statistics
            g, ee = ue.calculate_statistics()
            goodput_u.append(g)
            egy_eff_u.append(ee)

            # Update UE history with current RB state and allocation
            ue.update_history(self.bs.rb_state, allocation[ue.id]) if self.language else None

            ue_rewards.append(0) if self.scheduling_method != "ai" else None
            
            ue.remove_bits(bits_to_send)
        
        #UE total RBGs until now
        print("UEs' total RBGs:", [f"{ue.ep_tot_rbgs:.2f}" for ue in self.ues])
        
        #TODO # Calculate QoS violations
        # qos_violations = 0
        # qos_violation_details = []
        # for ue in self.ues:
        #     if ue.packet_arrival_times:
        #         oldest_wait_time = self.episode_step - ue.packet_arrival_times[0]
        #         if oldest_wait_time > ue.max_delay_steps:
        #             qos_violations += 1
        #             qos_violation_details.append({
        #                 'ue_id': ue.id,
        #                 'qos_type': ue.qos_profile,
        #                 'wait_time': oldest_wait_time,
        #                 'max_allowed': ue.max_delay_steps
        #             })

        # Calculate fairness index using ep_tot_rbgs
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
        
        #获得新的观测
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

# Example usage
if __name__ == '__main__':
    seed = 42
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    total_throughput = 0.0
    total_fairness = 0.0
    for _ in range(5):  # Run 5 repeat
        env = UplinkEnvironment(
            max_ues=5,
            min_ues=5,
            M=5,
            T_steps=24,
            TTI=5e-4,
            buffer_size=1e9,
            L_sdu=[256],
            # p_a=[0.1,0.3,0.8],
            p_a=[0.6,0.6,0.6,0.6,0.6],
            tbl_error_rate=0.01,
            cbl_error_rate=0.01,
            scheduling="saloha",  # "pf", "rr", "saloha", "ai"
        )
        s0,s1 = 0,0
        fair = 0
        
        for t in range(env.T):
            #random generation of actions
            ue_actions = [env.ues[i].action_space.sample() for i in range(env.U)]
            bs_actions = env.bs.action_space.sample()
            step_stat = env.step(ue_actions,bs_actions)['statistics']
            # print(f"-------Step {t+1}/{env.T} completed-------")
            # print(f"Geo-Goodputs: {step_stat['geo_goodputs']:.2f} Mbps")
            # print(f"Avg-Goodputs: {step_stat['avg_goodputs']:.2f} Mbps")
            # print(f"Fairness Index: {step_stat['sum_fairness_index']:.2f}")
            # print(f"Energy Efficiency: {step_stat['avg_energy_efficiency']*100:.2f}%")
            # print(f"Collision Rate: {step_stat['collision_rate']*100:.2f}%")  
            # s0 += step_stat['geo_goodputs']
            # fair += step_stat['fairness_index']

        for _,bitlist in env.bs.Recv.items():
            s1 += np.sum(bitlist)
        # print("-"*50)
        # print(f"Geo-Goodput: {s0/env.T:.3f} Mbps")
        # print(f"Throughput: {s1/env.T/env.TTI/1e6 :.3f} Mbps" )  # in Mbps
        # goodput_by_ue = np.array([np.sum(bitlist) for bitlist in env.bs.Recv.values()]) / env.T / env.TTI / 1e6
        # print(f"Goodput by UE: {[f'{gp:.3f}' for gp in goodput_by_ue]} Mbps")
        # print(f"Fairness Index: {fair/env.T:.3f}")
        final_throughput_mbps = s1 / env.T / env.TTI / 1e6  # in Mbps
        total_throughput += final_throughput_mbps
        total_fairness += step_stat['sum_fairness_index']
        print(f"Final Throughput: {final_throughput_mbps:.3f} Mbps")
        print(f"Fairness Index: {step_stat['sum_fairness_index']:.3f}")
        print("-"*50)
    print(f"Average Throughput over 5 episodes: {total_throughput/5:.3f} Mbps")
    print(f"Average Fairness Index over 5 episodes: {total_fairness/5:.3f}")
    print("All episodes completed.")