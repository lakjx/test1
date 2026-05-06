import numpy as np
from gym import spaces

class UserEquipment:
    def __init__(self, id, M,buffer_size, L_sdu, p_a, TTI):
        self.id = id
        self.buffer_size = buffer_size
        self.L_sdu = L_sdu
        self.p_a = p_a      # arrival probability
        self.total_RBGs = M  # total number of RBGs
        self.buffer = 0.0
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
        self.channel_transition_matrix = {
            'poor':   [0.80, 0.19, 0.01],
            'medium': [0.0, 1, 0.0],
            'good':   [0.0, 0.0, 1]
        }
        self.channel_state = 'good'  # 初始状态
        self.spec_eff = self.spec_eff_map[self.channel_state]

        self.tx_bits = []   # bits transmitted
        self.rx_bits = []

        #PF Protocol Component
        self.avg_throughput = 0
        self.request_rgbs = 0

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

        self.last_obs = None
        self.last_reward = 0

        self.observation = np.zeros(self.observation_space.n)
        self.action = {
            'am': 0,
            'a_bmp': np.zeros(self.total_RBGs, dtype=int),
            'ac': 0
        }

    def get_observation(self, dcm, language=False, others_state=None):
        """
        改进的观测函数，提供更丰富的实时状态信息
        """
        # 计算需要的RB数量
        ot = int(np.ceil(self.buffer / (self.spec_eff * 12 * 14))) if self.buffer > 0 else 0
        ot = min(ot, self.total_RBGs)  # 不能超过总RB数
        
        if language:
            if all(np.array(dcm) == -1):
                self.instruct_from_bs = [0] * self.total_RBGs
            else:
                self.instruct_from_bs = [1 if item == self.id else 0 for item in dcm ]  # 将dcm转换为0/1位图
            #其他UE需要的RBs
            others_ot = ",".join(map(str, others_state))
            
            ue_query_prompt = f"""Task: Select Resource Blocks for data transmission.
            Your ID is {self.id}, the RBs each UE needs is {others_ot}, there are total {self.total_RBGs} RBs.
            The BS dcm is {",".join(map(str, dcm))}, suggested RBs are {sum(self.instruct_from_bs)}.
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
                'dcm': int(dcm)  # UE 接收的下行 DCM token（通信动作）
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
    
    def calculate_statistics(self):
        g = self.rx_bits[-1] / self.TTI /1e6
        ee = self.rx_bits[-1] / max(1, self.tx_bits[-1])
        if ee > 1:
            # This should no longer happen with the corrected logic in step()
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
        # 定义观察空间
        self.observation_space = spaces.Dict({
            'c': spaces.Box(low=0, high=self.ue_num+1, shape=(self.M,), dtype=np.int32),
            'g': spaces.Box(low=0, high=1, shape=(self.ue_num,), dtype=np.float32),
            'eta': spaces.Box(low=2, high=4, shape=(self.ue_num,), dtype=np.float32)
        })
        # 定义动作空间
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
        self.pending_requests = []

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
            for i in range(self.M):
                if c[i] == 666:
                    c_text.append("Unassigned")
                elif c[i] == -1:
                    c_text.append("Collision")
                else:
                    c_text.append(f"{c[i]}")
            channel_info = ",".join(c_text)

            print(f"BS channel info: {c_text}")
            ue_info = []
            for ue in self.ues:
                needed_rbs = int(ue.buffer / (ue.spec_eff * 12 * 14))
                ue_info.append(f"UE{ue.id}: data_rate={ue.p_a:.2f}, needs={needed_rbs}RBs, last={" ".join(map(str,dcm_all))}")

            bs_query_prompt = f"""Task: Allocate {self.M} RBs to {self.ue_num} UEs at time step {timestep}
            UE Status: {'; '.join(ue_info)}
            RBs Status: {channel_info}
            Output format: comma-separated UE IDs
            Allocation:"""

            return "\n".join(line.strip() for line in bs_query_prompt.splitlines()).strip()
        else:
            s_ori = {'c': c, 'g': g, 'eta': eta, 'ucm': ucm_all, 'dcm': dcm_all}
            return s_ori

    def get_rwd(self,tot_throughput,current_rbg_state, bsact, qos_violations=0, current_goal: str = "Maximize Total Throughput"):
        r_g = tot_throughput/self.ue_num
        
        jfi = (np.sum(current_rbg_state)**2)/(1e-3+self.ue_num*np.sum([np.sum(v)**2 for v in current_rbg_state]))
       
        #collision avoidance
        r_c = -3*self.N_colli[-1]
        
        priority_reward = self._calculate_priority_allocation_reward(bsact) if bsact else 0.1
        
        if current_goal == "Balance Throughput and Fairness":
            w_fairness = 5.0
            r = 50*r_g + w_fairness * jfi + r_c
        elif current_goal == "Maximize Fairness":
            w_fairness = 50.0
            r = w_fairness * jfi + r_c
        elif current_goal == "Maximize Total Throughput":
            r = r_g + 20*priority_reward
        else:
            r = 50*r_g + r_c

        self.last_reward = r
        return r, jfi, 10*priority_reward, r_g/2,10*jfi

    def proportional_fair_allocation(self, requests, info_accuracy=0.5):
        """Schedules based on pending requests with imperfect information."""
        allocation = np.zeros((len(self.ues), self.M))
        processed_requests = []
        
        active_ue_ids_in_requests = {ue.id for ue, _ in requests}

        for ue, n_rbgs in requests:
            # Introduce estimation error for UE state
            if np.random.rand() > info_accuracy:
                # Information is outdated or estimated incorrectly
                estimated_spec_eff = ue.spec_eff * (0.8 + 0.5 * np.random.rand())
                estimated_buffer = ue.buffer * (0.1+ 0.6 * np.random.rand())
                estimated_avg_throughput = max(ue.avg_throughput * (0.8 + 0.4 * np.random.rand()), 1e-6)
            else:
                # Information is accurate
                estimated_spec_eff = ue.spec_eff
                estimated_buffer = ue.buffer
                estimated_avg_throughput = ue.avg_throughput
            
            # Use estimated values to calculate the PF metric
            pf_metric = estimated_spec_eff / (estimated_avg_throughput + 1e-6)
            
            # Resource demand is also based on the flawed estimation
            estimated_n_rbgs = int(np.ceil(estimated_buffer / (estimated_spec_eff * 12 * 14)))
            estimated_n_rbgs = min(estimated_n_rbgs, self.M)
            
            processed_requests.append((ue, estimated_n_rbgs, pf_metric))
        
        # Allocation logic remains the same, but uses flawed request data
        processed_requests.sort(key=lambda x: x[2], reverse=True)
        
        remaining_rbgs = self.M
        allocated_rbgs = np.zeros(self.M, dtype=bool)
        
        for ue, n_rbgs_requested, _ in processed_requests:
            if remaining_rbgs <= 0:
                break
            
            n_rbgs_to_allocate = min(n_rbgs_requested, remaining_rbgs)
            
            count = 0
            for i in range(self.M):
                if not allocated_rbgs[i]:
                    allocation[ue.id, i] = 1
                    allocated_rbgs[i] = True
                    count += 1
                    if count >= n_rbgs_to_allocate:
                        break
            remaining_rbgs -= n_rbgs_to_allocate
        
        # The ACTUAL transmission is based on the TRUE state, not the estimate
        for ue in self.ues:
            if ue.id in active_ue_ids_in_requests:
                actual_allocated = np.sum(allocation[ue.id])
                ue.tx_bits.append(
                    min(ue.buffer, actual_allocated * self.n_sc * self.n_symb * ue.spec_eff)
                )
            else:
                 ue.tx_bits.append(0)
                
        return allocation
    
    def RoundRobin_allocation(self, requests, fairness_constraint=True):
        """Performs a weighted Round Robin based on pending requests."""
        allocation = np.zeros((len(self.ues), self.M))
        
        active_ues = [ue for ue, _ in requests]
        
        if not active_ues:
            for ue in self.ues:
                ue.tx_bits.append(0)
            return allocation
        
        allocated_rbgs = np.zeros(self.M, dtype=bool)
        remaining_rbgs = self.M
        
        # Introduce imperfect polling: some UEs might be skipped or preferred
        if fairness_constraint:
            # Simulate scheduling preference: higher priority users get more chances
            priority_weights = [ue.p_a for ue in active_ues]
            weighted_active_ues = []
            for ue, weight in zip(active_ues, priority_weights):
                # Determine how many times the UE appears in the polling list based on priority
                repeat_times = max(1, int(weight * 10)) # Higher priority UEs appear more often
                weighted_active_ues.extend([ue] * repeat_times)
            np.random.shuffle(weighted_active_ues)
            polling_list = weighted_active_ues
        else:
            polling_list = active_ues
            np.random.shuffle(polling_list)

        # Limit polling rounds to avoid overly ideal allocation
        max_rounds = 3
        current_round = 0
        
        while remaining_rbgs > 0 and any(polling_list) and current_round < max_rounds:
            for ue in polling_list:
                if remaining_rbgs <= 0:
                    break
                
                # Allocate one RBG to the current UE
                for i in range(self.M):
                    if not allocated_rbgs[i]:
                        allocation[ue.id, i] = 1
                        allocated_rbgs[i] = True
                        remaining_rbgs -= 1
                        break
            current_round += 1
        
        # Calculate transmitted bits for all UEs
        active_ue_ids = {ue.id for ue in active_ues}
        for ue in self.ues:
            if ue.id in active_ue_ids:
                actual_allocated = np.sum(allocation[ue.id])
                ue.tx_bits.append(
                    min(float(ue.buffer), actual_allocated * self.n_sc * self.n_symb * ue.spec_eff)
                )
            else:
                ue.tx_bits.append(0)
        
        return allocation

    def slotted_aloha_allocation(self, ues, p_tx):
        allocation = np.zeros((len(ues), self.M))
        for ue in ues:
            tx_attempt = False
            if ue.buffer > 0 and np.random.rand() < p_tx:
                has_request, n_rbgs = ue.send_scheduling_request()
                if has_request:
                    rbgs_to_occupy = np.random.choice(self.M, n_rbgs, replace=False) 
                    allocation[ue.id, rbgs_to_occupy] = 1                   
                    tx_attempt = True
            
            if tx_attempt:
                ue.tx_bits.append(min(ue.buffer, np.sum(allocation[ue.id]) * self.n_sc * self.n_symb * ue.spec_eff))
            else:
                ue.tx_bits.append(0)
        return allocation
    
    def _calculate_priority_allocation_reward(self, bsact, current_rbg_state=None):
        if len(bsact) == 0:
            return 0.1
    
        user_priorities = np.array([ue.p_a for ue in self.ues])
        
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
                 tbl_error_rate, cbl_error_rate,scheduling="pf", language=False):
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
        self.reset()

    def reset(self,multi_obj = False):
        self.episode_step = 0

        self.U = np.random.randint(self.min_ues, self.max_ues + 1)
        print(f"--- New Episode: Resetting environment with {self.U} UEs ---")

        # Initialize BS and UEs
        self.ues = [UserEquipment(u,self.M,self.buffer_size, self.L_sdu, self.p_a[u%3], self.TTI) for u in range(self.U)]
        self.bs = BaseStation(self.ues,self.M, n_sc_per_rb=12, n_symb_per_slot=14,
                            tbl_error_target=self.tbl_err)
        
        self.current_goal = np.random.choice(self.bs.possible_goals) if multi_obj else "Maximize Total Throughput"
        print(f"--- System Goal for this episode: {self.current_goal} ---")

        self.last_ue_actions_proc = [np.zeros(self.M, dtype=int) for _ in range(self.U)]

        if not self.language:
            ue_obs_ori = [agent.get_observation(dcm=0) for agent in self.ues]
            bs_obs_ori= self.bs.get_observation(ucm_all=[0]*self.U, dcm_all=[0]*self.U)
            return {"ue_obs": ue_obs_ori, "bs_obs": bs_obs_ori}, None
        else:
            temp_d = np.ones(self.M, dtype=np.int32)*-1
            temp_u = [np.ones(self.M, dtype=np.int32)*-1 for _ in range(self.U)]
            ue_obs_text = [agent.get_observation(dcm=temp_d, language=True, others_state=[0]*self.U) for agent in self.ues]
            bs_obs_text = self.bs.get_observation(ucm_all=temp_u, dcm_all=temp_d, language=True,current_goal=self.current_goal)
            return {"ue_obs": ue_obs_text, "bs_obs": bs_obs_text}, None

    def step(self, ue_actions, bs_actions, ue_agent=None):
        # 1. Update channel states
        for ue in self.ues:
            ue.update_channel_state()
        
        # 2. Resource Allocation (determines tx_bits)
        bs_act_proc = None
        if self.scheduling_method == "pf":
            allocation = self.bs.proportional_fair_allocation(self.bs.pending_requests)
            self.bs.N_colli.append(0)
        elif self.scheduling_method == "rr":
            allocation = self.bs.RoundRobin_allocation(self.bs.pending_requests)
            self.bs.N_colli.append(0)
        elif self.scheduling_method == "saloha":
            allocation = self.bs.slotted_aloha_allocation(self.ues, p_tx=0.5)
            # Collision detection for S-ALOHA
            coll_count = 0
            self.bs.rb_state = np.zeros(self.M, dtype=np.int32)
            for i in range(self.M):
                if allocation[:,i].sum() > 1:
                    allocation[:,i] = np.zeros(self.U)
                    coll_count += 1
                    self.bs.rb_state[i] = -1
                else:
                    self.bs.rb_state[i] = np.argmax(allocation[:,i]) if allocation[:,i].sum() > 0 else 666
            self.bs.N_colli.append(coll_count)
        else: # "ai" scheduling
            if not self.language:    
                allocation = []
                for ii,ue in enumerate(self.ues):
                    if ue_actions[ii]['am'] == 1:
                        allocation.append(ue_actions[ii]['a_bmp'])
                        ue.tx_bits.append(
                            min(
                                ue.buffer,
                                np.sum(ue_actions[ii]['a_bmp'])*self.bs.n_sc*self.bs.n_symb*ue.spec_eff
                            )
                        )
                    else:
                        allocation.append(np.zeros(self.M))
                        ue.tx_bits.append(0)
                allocation = np.stack(allocation)
            else:
                # Language model processing...
                pass # Placeholder for language logic

            # Collision detection for AI
            coll_count = 0
            self.bs.rb_state = np.zeros(self.M, dtype=np.int32)
            for i in range(self.M):
                if allocation[:,i].sum() > 1:
                    allocation[:,i] = np.zeros(self.U) # Nullify colliding transmissions
                    coll_count += 1
                    self.bs.rb_state[i] = -1
                else:
                    self.bs.rb_state[i] = np.argmax(allocation[:,i]) if allocation[:,i].sum() > 0 else 666
            self.bs.N_colli.append(coll_count)
        
        # 3. Transmission (determines rx_bits from tx_bits)
        goodput_u, egy_eff_u = [], []
        ue_rewards = []
        cur_rbg_u = []
        for ue in self.ues:
            n_rbg = np.sum(allocation[ue.id])
            ue.ep_tot_rbgs += n_rbg
            cur_rbg_u.append(n_rbg)

            # Bits transmitted is the last value appended to tx_bits list
            bits_transmitted = ue.tx_bits[-1]
            
            # Model transmission success (TBL error)
            if np.random.rand() > self.tbl_err:
                bits_received = bits_transmitted
            else:
                bits_received = 0
            
            # Append to rx_bits and BS reception log
            ue.rx_bits.append(bits_received)
            self.bs.Recv[ue.id].append(bits_received)
            
            # Calculate statistics (now it is safe)
            g, ee = ue.calculate_statistics()
            goodput_u.append(g)
            egy_eff_u.append(ee)
            
            # Remove successfully transmitted bits from UE buffer
            ue.remove_bits(bits_received)

        print("UEs' total RBGs:", [f"{ue.ep_tot_rbgs:.2f}" for ue in self.ues])
        
        # Calculate rewards and statistics
        rbg_u = np.array([ue.ep_tot_rbgs for ue in self.ues])
        sum_fairness_index = np.sum(rbg_u)**2 / (1e-3 + self.U * np.sum([ii**2 for ii in rbg_u]))
        g_modified = np.array(goodput_u)
        g_modified[g_modified == 0] = 1
        geo_mertic = np.power(np.prod(g_modified), 1/self.U)
        
        if self.language:
            # Language model reward calculation...
            pass # Placeholder
        else:
            coll_count_for_reward = self.bs.N_colli[-1] if self.bs.N_colli else 0
            shared_reward = 10.0 * sum(goodput_u) - 5 * coll_count_for_reward
            bs_rewards = shared_reward
            jfi, priority_reward, throughput_reward, jfi_reward, bonusReward = 0.0, 0.0, 0.0, 0.0, 0.0

        stat = {
            "geo_goodputs": geo_mertic,
            "avg_goodputs": np.mean(goodput_u),
            "avg_energy_efficiency": np.mean(egy_eff_u),
            "collision_rate": self.bs.N_colli[-1]/self.M if self.bs.N_colli else 0.0,
            "fairness_index": jfi,
            "sum_fairness_index": sum_fairness_index,
            "bs_priority_reward": priority_reward,
            "bs_throughput_reward": throughput_reward,
            "bs_jfi_reward": jfi_reward,
            "total_rbg_u": rbg_u,
            "ue_bonus_reward": bonusReward,
        }
        
        # 4. New data arrivals for the NEXT time step
        for ue in self.ues:
            ue.arrival(self.episode_step)

        # 5. Collect new scheduling requests for the NEXT time step
        if self.scheduling_method in ["pf", "rr"]:
            self.bs.pending_requests.clear()
            for ue in self.ues:
                has_request, n_rbgs = ue.send_scheduling_request()
                if has_request:
                    self.bs.pending_requests.append((ue, n_rbgs))

        self.episode_step += 1
        done = self.episode_step >= self.T
        
        # Get next observations
        if not self.language:
            new_ue_obs_ori = [ue.get_observation(dcm=bs_actions[ue.id]) for ue in self.ues]
            new_bs_obs_ori = self.bs.get_observation(ucm_all=[ue_actions[ue.id]['ac'] for ue in self.ues], dcm_all=bs_actions)
            info = {"ue_rewards": ue_rewards, "bs_rewards": bs_rewards, "ue_obs": new_ue_obs_ori, "bs_obs": new_bs_obs_ori, "allocation": allocation, "statistics": stat, "done": done}
        else:
            # Language model observation generation...
            pass # Placeholder

        return info

    # ... (language processing methods remain unchanged) ...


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
    for _ in range(5):  # Run 5 repeats
        env = UplinkEnvironment(
            max_ues=5,
            min_ues=5,
            M=5,
            T_steps=24,
            TTI=5e-4,
            buffer_size=1e9,
            L_sdu=[256],
            p_a=[0.5,0.4,0.5],
            tbl_error_rate=0.001,
            cbl_error_rate=0.01,
            scheduling="saloha",  # "pf", "rr", "saloha", "ai"
        )
        s1 = 0
        
        for t in range(env.T):
            # Dummy actions for non-AI schedulers
            ue_actions = [env.ues[i].action_space.sample() for i in range(env.U)]
            bs_actions = env.bs.action_space.sample() # bs_actions should be a list/array
            step_info = env.step(ue_actions, bs_actions)
            step_stat = step_info['statistics']

        for _,bitlist in env.bs.Recv.items():
            s1 += np.sum(bitlist)

        final_throughput_mbps = s1 / env.T / env.TTI / 1e6
        total_throughput += final_throughput_mbps
        total_fairness += step_stat['sum_fairness_index']
        print(f"Final Throughput: {final_throughput_mbps:.3f} Mbps")
        print(f"Fairness Index: {step_stat['sum_fairness_index']:.3f}")
        print("-"*50)

    print(f"Average Throughput over 5 episodes: {total_throughput/5:.3f} Mbps")
    print(f"Average Fairness Index over 5 episodes: {total_fairness/5:.3f}")
    print("All episodes completed.")