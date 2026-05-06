from transformers import get_linear_schedule_with_warmup,get_cosine_schedule_with_warmup,AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model
from typing import List, Tuple
from model import ValueHeadModuleFn, PolicyModuleFn  
from torch.optim.lr_scheduler import LambdaLR
from config import Config
from accelerate import Accelerator
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
def count_trainable_params(model, model_name=""):
    """Counts and prints the number of trainable parameters in a model."""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"--- [{model_name}] Trainable Params: {trainable_params} | Total Params: {total_params} ---")
    return trainable_params

class Agent:
    def __init__(self, config, name, accelerator: Accelerator = None):
        self.config = config
        self.accelerator = accelerator
        self.name = name
        
        #PPO特定参数
        self.clip_epsilon = config.clip_epsilon
        self.entropy_coef = config.entropy_coef
        self.value_loss_coef = config.value_loss_coef
        self.max_grad_norm = config.max_grad_norm
        self.ppo_epochs = config.ppo_epochs
        self.batch_size = config.batch_size

        #初始化tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.actor_model = PolicyModuleFn(
            model_name_or_path=config.llm_model_path,
            tokenizer=self.tokenizer,
            use_bf16=config.use_bf16
        )#.to(self.accelerator.device)   

        self.value_model = ValueHeadModuleFn(
            model_name_or_path=config.llm_model_path,
            model_type="causal",
            use_bf16=config.use_bf16
        )#.to(self.accelerator.device)
        if not config.use_pretrained_weights:
            print(f"Randomly reinitializing {self.name} model weights (no pretrained knowledge)...")
            self._reinitialize_model_weights()
        #创建优化器
        self.actor_optimizer = None
        self.value_optimizer = None
        self.actor_scheduler = None
        self.value_scheduler = None

        self.cur_ep_buff = []  # 当前episode的经验缓存
        self.cur_ep_buff_multiple = None

        self.replay_buffer = PPOEpisodeBuffer()

        # 训练统计
        self.episode_count = 0
    
    def init_lora_adapters(self):
        if self.config.use_lora:
            if "Qwen" in self.config.llm_model_path:
                lora_config = LoraConfig(
                    r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
                )
            else:
                lora_config = LoraConfig(
                    r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                )

            self.actor_model.base_model = get_peft_model(self.actor_model.base_model, lora_config)
            self.value_model.backbone = get_peft_model(self.value_model.backbone, lora_config)
            print("Initialized new LoRA adapters.")
            self.actor_model.base_model.print_trainable_parameters()
            self.value_model.backbone.print_trainable_parameters()
        
        self._create_optimizers()

    def _create_optimizers(self):
        """Helper function to create optimizers."""
        self.actor_optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.actor_model.parameters()), 
            lr=self.config.actor_lr
        )
        self.value_optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.value_model.parameters()), 
            lr=self.config.value_lr
        )
        update_frequency = 1
        num_total_updates = 750
        num_warmup_steps = 0

        self.actor_scheduler = get_linear_schedule_with_warmup(
            optimizer=self.actor_optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_total_updates
        )
        self.value_scheduler = get_linear_schedule_with_warmup(
            optimizer=self.value_optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_total_updates
        )

        # Prepare models, optimizers, and schedulers with Accelerate
        self.actor_model, self.actor_optimizer, self.actor_scheduler = self.accelerator.prepare(
            self.actor_model, self.actor_optimizer, self.actor_scheduler
        )
        self.value_model, self.value_optimizer, self.value_scheduler = self.accelerator.prepare(
            self.value_model, self.value_optimizer, self.value_scheduler
        )
    def _reinitialize_model_weights(self):
        """随机重新初始化模型权重，抛弃预训练知识"""
        def init_weights(module):
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, torch.nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, torch.nn.LayerNorm):
                torch.nn.init.ones_(module.weight)
                torch.nn.init.zeros_(module.bias)
        
        # 重新初始化actor模型
        self.actor_model.base_model.apply(init_weights)
        print(f"Actor model weights randomly reinitialized for {self.name}")
        
        # 重新初始化value模型的backbone
        self.value_model.backbone.apply(init_weights)
        print(f"Value model backbone weights randomly reinitialized for {self.name}")

    def store_experience(self, state: str, 
                        action_text: str, 
                        action_sequence: torch.Tensor, 
                        log_prob: torch.Tensor, 
                        reward: float, 
                        next_state: str | None, 
                        done: bool):
        experience = {
            'state': state,
            'action': action_text,
            # 关键修复：detach并转到CPU，避免显存泄漏
            'action_sequence': action_sequence.detach().cpu() if action_sequence is not None else None,
            # 关键修复：detach并squeeze log_prob，确保是标量，避免广播错误
            'log_prob': log_prob.detach().squeeze() if log_prob is not None else None,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'step': len(self.cur_ep_buff),
        }
        self.cur_ep_buff.append(experience)
        if done:
            self.replay_buffer.add_episode(self.cur_ep_buff, self.episode_count)
            self.cur_ep_buff = []  # 重置当前episode buffer
            # self.episode_count += 1
    
    def store_experience_multiple(self, states: List[str],
                                  action_texts: List[str], 
                                  action_sequences: List[torch.Tensor], 
                                  log_probs: List[torch.Tensor], 
                                  rewards: List[float], 
                                  next_states: List[str | None], 
                                  dones: bool):
        """同时收集和存入多个episode"""
        number = len(states)
        if number == 0:
            return

        # 初始化或调整 cur_ep_buff_multiple 大小
        if self.cur_ep_buff_multiple is None:
            self.cur_ep_buff_multiple = [[] for _ in range(number)]
        elif len(self.cur_ep_buff_multiple) != number:
            # TODO 如果UE数量发生变化，这里简单重新初始化。
            print(f"Warning: Number of UEs changed from {len(self.cur_ep_buff_multiple)} to {number}. Re-initializing temp buffers.")
            self.cur_ep_buff_multiple = [[] for _ in range(number)]
        
        for i in range(number):
            experience = {
                'state': states[i],
                'action': action_texts[i],
                'action_sequence': action_sequences[i],
                'log_prob': log_probs[i],
                'reward': rewards[i],
                'next_state': next_states[i] if next_states else None, # 确保next_states列表不为None
                'done': dones, 
                'step': len(self.cur_ep_buff_multiple[i]), # 当前UE的episode内的步数
            }
            self.cur_ep_buff_multiple[i].append(experience)
        if dones:
            for i in range(number):
                if self.cur_ep_buff_multiple[i]:  # 确保该UE的buffer中有数据
                    self.replay_buffer.add_episode(self.cur_ep_buff_multiple[i], self.episode_count)
                            
            self.cur_ep_buff_multiple = None  # 重置temp buffer
            # self.episode_count += 1 
    
    def should_update(self,update_frequency, min_episodes_for_update=None) -> bool:
        if min_episodes_for_update is None:
            min_episodes_for_update = update_frequency
        
        # 检查是否有足够的新episode数据
        normal_episodes = sum(1 for ep_id in self.replay_buffer.episode_ids if ep_id >= 0)
        
        return (normal_episodes >= min_episodes_for_update and 
                self.episode_count % update_frequency == 0)
    
    def select_action(self, state,constraint_type: str = None, M: int = None, max_ue_id: int = None,is_eval: bool = False):
        if is_eval:
            tmp = 0.2
        else:
            progress = min(1.0, self.episode_count / 2000)
            tmp = 3.0 - 1.8 * progress  # 从3.0逐渐减小到0.2
        #如果模型是Qwen模型，则禁用thinking模式
        if "Qwen" in self.config.llm_model_path:
            messages = [[{"role": "user", "content": prompt}] for prompt in state]
            state = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
                    )
        inputs = self.tokenizer(state, return_tensors='pt', padding=True, truncation=True)
        input_ids = inputs['input_ids'].to(self.accelerator.device)
        attention_mask = inputs['attention_mask'].to(self.accelerator.device)    
        with torch.no_grad():
            generated_sequences, sentence_log_prob, _, token_log_probs = self.actor_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                constraint_type=constraint_type, # 传递约束类型
                M=M,
                # temperature=1.0 if not is_eval else 0.05,
                max_ue_id = max_ue_id,
                is_eval=is_eval 
            )

            # 解码生成的序列为文本
            generated_text = self.tokenizer.batch_decode(
                generated_sequences, 
                skip_special_tokens=True
            )

        return {
                'action_text': generated_text,
                'action_sequence': generated_sequences,
                'log_prob': sentence_log_prob,
                'token_log_probs': token_log_probs
            }

    def compute_value(self, states):
        inputs = self.tokenizer(states, return_tensors='pt', padding=True, truncation=True)
        input_ids = inputs['input_ids'].to(self.accelerator.device)
        attention_mask = inputs['attention_mask'].to(self.accelerator.device)
        
        with torch.no_grad():
            values = self.value_model(input_ids, attention_mask).squeeze()
        
        if values.dim() == 0:
            values = values.unsqueeze(0)
        
        return values.cpu().numpy().tolist()
    
    def compute_action_log_prob_and_entropy(
            self, 
            states: List[str], 
            action_sequences: List[torch.Tensor]):  # 直接接收action_sequence
        """
        计算当前策略对给定action的log_prob和entropy
        关键修复：直接使用生成时的action_sequence，避免重新tokenize导致的不匹配
        """
        inputs = self.tokenizer(states, return_tensors='pt', padding=True, truncation=True)
        input_ids = inputs['input_ids'].to(self.accelerator.device)
        attention_mask = inputs['attention_mask'].to(self.accelerator.device)
        
        # 关键修复：不要重新tokenize！直接使用存储的action_sequences
        # 找到最大长度并padding
        # 先确保所有序列都是1D的（如果是2D的batch=1，则squeeze）
        normalized_sequences = []
        for seq in action_sequences:
            if seq.dim() == 0:  # 标量
                seq = seq.unsqueeze(0)
            elif seq.dim() == 2:  # 2D [1, seq_len] -> 1D [seq_len]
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
        
        action_sequences_tensor = torch.stack(padded_action_sequences).to(self.accelerator.device)
        
        # 使用 unwrap_model 来安全地获取原始模型
        unwrapped_actor_model = self.accelerator.unwrap_model(self.actor_model)
            
        log_probs, entropies = unwrapped_actor_model.compute_log_probs_and_entropy(
            input_ids, 
            attention_mask, 
            action_sequences_tensor,
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        return log_probs, entropies
        

    def compute_advantages_and_returns(self, 
            states: List[str], 
            next_states: List[str], 
            rewards: List[float], 
            dones: List[bool], 
            gamma: float = 0.99, 
            lam: float = 0.95
        ):
        """GAE Computing - 与验证通过的DiscreteActionAgent逻辑完全一致"""
        with torch.no_grad():
            values = self.compute_value(states)
            next_values = self.compute_value(next_states)  # FIX: 移除[:-1]，保持完整长度
        
            # 计算GAE优势
            advantages = []
            returns = []
            gae = 0
            for i in reversed(range(len(rewards))):
                if dones[i]:
                    next_value = 0
                    gae = 0  # 关键修复：done时重置gae，与DiscreteActionAgent一致
                else:
                    next_value = next_values[i]
                
                delta = rewards[i] + gamma * next_value - values[i]
                gae = delta + gamma * lam * gae
                
                advantages.insert(0, gae)
                returns.insert(0, gae + values[i])
        
        return advantages, returns
    
    def update_policy(self, experiences: List[dict]):

        self.actor_model.train()

        states = [exp['state'] for exp in experiences]
        # 关键修复：squeeze确保old_log_probs是1D [batch_size]，避免广播成[batch, batch]矩阵
        old_log_probs = torch.stack([exp['old_log_prob'] for exp in experiences]).squeeze().detach().to(self.accelerator.device)
        advantages = torch.tensor([exp['advantage'] for exp in experiences],dtype=torch.float32, device=self.accelerator.device)
        # 关键修复：使用action_sequence而不是action文本
        action_sequences = [exp['action_sequence'] for exp in experiences]

        cur_log_prob, entropy = self.compute_action_log_prob_and_entropy(states, action_sequences)
        
        #PPO clip
        ratio = torch.exp(cur_log_prob - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        entropy_loss = -entropy.mean() * self.entropy_coef 
        total_loss = policy_loss + entropy_loss
        
        self.actor_optimizer.zero_grad()
        # total_loss.backward()  # 添加反向传播
        self.accelerator.backward(total_loss)
        if self.accelerator.sync_gradients: # Important for gradient accumulation
            self.accelerator.clip_grad_norm_(self.actor_model.parameters(), self.max_grad_norm)

        # torch.nn.utils.clip_grad_norm_(self.actor_model.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        return policy_loss.item(), entropy_loss.item()
    
    def update_value(self, states:List[str], returns:List[float]):
        self.value_model.train()

        inputs = self.tokenizer(states, return_tensors='pt', padding=True, truncation=True)
        input_ids = inputs['input_ids'].to(self.accelerator.device)
        attention_mask = inputs['attention_mask'].to(self.accelerator.device)
        
        predicted_values = self.value_model(input_ids, attention_mask).squeeze()
        
        # 确保维度匹配
        if predicted_values.dim() == 0:
            predicted_values = predicted_values.unsqueeze(0)
        
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=self.accelerator.device)
        
        # 计算损失
        value_loss = nn.MSELoss()(predicted_values, returns_tensor) * self.value_loss_coef
        
        # 反向传播
        self.value_optimizer.zero_grad()
        # value_loss.backward()
        # torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), self.max_grad_norm)
        self.accelerator.backward(value_loss)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.value_model.parameters(), self.max_grad_norm)

        self.value_optimizer.step()
        
        return value_loss.item()
    
    def train_ppo_from_buffer(self,demo_ratio = 0):
        """从buffer中采样数据进行PPO训练"""
        all_episodes = self.replay_buffer.get_all_episodes()
        
        if len(all_episodes) == 0:
            return None
            
        # 分离demonstration和正常episodes
        demo_episodes = []
        normal_episodes = []
        for i, episode_id in enumerate(self.replay_buffer.episode_ids):
            if episode_id < 0:  # demonstration
                demo_episodes.append(all_episodes[i])
            else:  # normal episode
                normal_episodes.append(all_episodes[i])

        if len(normal_episodes) > 0 and demo_ratio > 0:
            max_demo_count = max(1, int(len(normal_episodes) * demo_ratio / (1 - demo_ratio)))
            if len(demo_episodes) > max_demo_count:
                demo_indices = np.random.choice(len(demo_episodes), max_demo_count, replace=False)
                demo_episodes = [demo_episodes[i] for i in demo_indices]

        # 合并用于训练的episodes
        training_episodes = normal_episodes + demo_episodes

        all_experiences = []
        all_advantages = []
        all_returns = []
        
        # 为每个完整episode计算GAE
        for episode_exps in training_episodes:
            states = [exp['state'] for exp in episode_exps]
            next_states = [exp['next_state'] for exp in episode_exps]
            rewards = [exp['reward'] for exp in episode_exps]
            dones = [exp['done'] for exp in episode_exps]
            
            advantages, returns = self.compute_advantages_and_returns(
                states, next_states, rewards, dones
            )
            
            # 标准化advantage（按episode）
            advantages = np.array(advantages)
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            # 更新experience
            for i, exp in enumerate(episode_exps):
                exp['advantage'] = advantages[i]
                exp['return'] = returns[i]
                exp['old_log_prob'] = exp['log_prob']  # 保存旧的log_prob
                all_experiences.append(exp)
                
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        
        # 全局标准化advantage
        all_advantages = np.array(all_advantages)
        if len(all_advantages) > 1:
            all_advantages = (all_advantages - all_advantages.mean()) / (all_advantages.std() + 1e-8)
            for i, exp in enumerate(all_experiences):
                exp['advantage'] = all_advantages[i]
        
        # FIX: 不标准化returns，保持原始scale - 与验证通过的DiscreteActionAgent一致
        all_returns = np.array(all_returns)
        for i, exp in enumerate(all_experiences):
            exp['return'] = all_returns[i]
        
        # 多轮PPO更新
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0
        
        for epoch in range(self.ppo_epochs):
            
            np.random.shuffle(all_experiences)
            
            for i in range(0, len(all_experiences), self.batch_size):
                batch = all_experiences[i:i+self.batch_size]
                
                policy_loss, entropy_loss = self.update_policy(batch)
                
                states = [exp['state'] for exp in batch]
                returns = [exp['return'] for exp in batch]
                value_loss = self.update_value(states, returns)
                
                total_policy_loss += policy_loss
                total_value_loss += value_loss
                total_entropy_loss += entropy_loss

        # 训练完成后清空buffer（保留demonstration）
        self.replay_buffer.clear()

        self.actor_scheduler.step()
        self.value_scheduler.step()
        
        num_updates = self.ppo_epochs * ((len(all_experiences) - 1) // self.batch_size + 1)
        
        return {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy_loss': total_entropy_loss / num_updates,
            'mean_advantage': np.mean(all_advantages),
            'mean_return': np.mean(all_returns),
            'episodes_used': len(training_episodes),
            'total_experiences': len(all_experiences)
        }

    def add_demonstration_episodes(self, demonstrations: List[List[dict]]):
        """添加demonstration episodes到replay buffer"""
        for i, demo_episode in enumerate(demonstrations):
            # 使用不同的负数作为episode_id，避免冲突
            demo_episode_id = -(i + 1)  # -1, -2, -3, ...
            self.replay_buffer.add_episode(demo_episode, demo_episode_id)
            print(f"Added demonstration episode {i+1} with {len(demo_episode)} steps")

    def create_demonstration_data(self, env, num_demos=10):
        """创建demonstration数据，展示好的动作模式"""
        demonstrations = []
        
        print(f"Creating {num_demos} demonstration episodes...")
        
        for demo_idx in range(num_demos):
            demo_episode = []
            cur_state_text, _ = env.reset()
                       
            for step in range(env.T):
                ue_buffer_info = self._parse_state_for_buffer_info(env)

                ideal_action = self._generate_optimal_action_pf(
                    ue_buffer_info, 
                    M=env.M, 
                    U=env.U, 
                    env=env
                )

                ideal_action_text = ','.join(ideal_action)
                
                # 将action编码为token序列（用于存储）
                action_tokens = self.tokenizer.encode(ideal_action_text, add_special_tokens=False)
                action_sequence = torch.tensor(action_tokens, device=self.accelerator.device)
                
                # 计算这个理想动作的log_prob（近似）
                # 由于这是demonstration，我们给一个较高的log_prob
                estimated_log_prob = -0.8
                log_prob = torch.tensor([estimated_log_prob], device=self.accelerator.device)  # 确保是[1]形状而不是标量
                
                # 模拟环境步骤来获取真实的奖励
                step_info = env.step(ue_actions=None, bs_actions=[[ideal_action_text]])
                
                # 创建demonstration experience
                demo_exp = {
                    'state': cur_state_text['bs_obs'],
                    'action': ideal_action_text,
                    'action_sequence': action_sequence,
                    'log_prob': log_prob,
                    'reward': step_info['bs_rewards'],
                    'next_state': step_info['bs_obs'],
                    'done': step_info['done'],
                    'step': step
                }
                demo_episode.append(demo_exp)
                
                # 更新状态
                cur_state_text = {'bs_obs': step_info['bs_obs']}
                
                if step_info['done']:
                    break
            
            demonstrations.append(demo_episode)
            print(f"Demo {demo_idx+1}: {len(demo_episode)} steps, total reward: {sum(exp['reward'] for exp in demo_episode):.2f}")
        
        return demonstrations

    def _parse_state_for_buffer_info(self, env) -> List[dict]:
        """从BS观察状态中解析出每个UE的buffer信息"""
        ue_buffer_info = []
        for ue_id in range(env.U):
            buffer_size = env.ues[ue_id].buffer
            ue_buffer_info.append({
                'ue_id': ue_id,
                'buffer_size': buffer_size,
            })
        return ue_buffer_info
    def _generate_optimal_action_advanced(self, ue_buffer_info: List[dict], M: int, U: int, env) -> List[str]:
        """高级版本：考虑信道质量、传输速率等因素"""
        
        # 计算每个UE的传输效率评分
        ue_scores = []
        for ue_info in ue_buffer_info:
            ue_id = ue_info['ue_id']
            buffer_size = ue_info['buffer_size']
            
            # 基础评分：buffer大小
            score = buffer_size/2
            
            # 考虑到达率
            arrival_rate = env.ues[ue_id].p_a
            score += arrival_rate * 50  # 到达率权重
            
            # 考虑频谱效率
            spec_quality = env.ues[ue_id].spec_eff
            score += spec_quality * 30  # 频谱效率权重

            
            ue_scores.append({
                'ue_id': ue_id,
                'buffer_size': buffer_size,
                'score': score,
                'efficiency': score / max(1, buffer_size)  # 避免除零
            })
        
        # 按综合评分排序
        sorted_ues = sorted(ue_scores, key=lambda x: x['score'], reverse=True)
        
        # 使用贪心算法分配RB
        action = []
        allocated_rbs = {ue['ue_id']: 0 for ue in sorted_ues}
        
        for _ in range(M):
            best_ue = None
            best_marginal_utility = -1
            
            for ue_info in sorted_ues:
                ue_id = ue_info['ue_id']
                current_allocated = allocated_rbs[ue_id]
                
                # 计算边际效用（分配一个额外RB的收益）
                if ue_info['buffer_size'] > current_allocated:
                    # 还有数据需要传输
                    marginal_utility = ue_info['efficiency'] * (1.0 / (current_allocated + 1))
                else:
                    # 没有更多数据，边际效用为0
                    marginal_utility = 0
                
                if marginal_utility > best_marginal_utility:
                    best_marginal_utility = marginal_utility
                    best_ue = ue_id
            
            # 如果没有找到有效的UE，分配给优先级最高的
            if best_ue is None:
                best_ue = sorted_ues[0]['ue_id']
            
            action.append(str(best_ue))
            allocated_rbs[best_ue] += 1
        
        return action
    
    def _generate_optimal_action_simple_throughput(self, ue_buffer_info: List[dict], M: int, U: int, env) -> List[str]:
        """简化版本：只考虑吞吐率最大化，按p_a优先级分配"""
        
        # 按到达率排序（高到达率优先）
        ue_priorities = [(ue_id, env.ues[ue_id].p_a, ue_info['buffer_size']) 
                        for ue_id, ue_info in enumerate(ue_buffer_info)]
        ue_priorities.sort(key=lambda x: x[1], reverse=True)  # 按p_a降序
        
        action = []
        
        # 贪心分配：优先给高p_a的UE分配资源
        for _ in range(M):
            # 找到优先级最高且还有buffer的UE
            best_ue = None
            for ue_id, p_a, buffer_size in ue_priorities:
                current_allocated = action.count(str(ue_id))*12*14*env.ues[ue_id].spec_eff
                # 如果这个UE还有数据需要传输
                if buffer_size > current_allocated:
                    best_ue = ue_id
                    break
            
            # 如果没有UE有数据，就给优先级最高的UE
            if best_ue is None:
                best_ue = ue_priorities[0][0]
            
            action.append(str(best_ue))
        
        return action
    def _generate_optimal_action_pf(self, ue_buffer_info: List[dict], M: int, U: int, env) -> List[str]:
        """使用环境中的PF算法生成demonstration"""
        
        # 直接使用环境中的PF算法
        # 调用环境的PF分配算法
        pf_allocation = env.bs.proportional_fair_allocation(env.ues)
        
        # 将PF分配矩阵转换为动作序列
        action = []
        for rb_idx in range(M):
            # 找到这个RB分配给哪个UE
            allocated_ue = 0  # 默认分配给UE 0
            for ue_id in range(U):
                if pf_allocation[ue_id, rb_idx] == 1:
                    allocated_ue = ue_id
                    break
            action.append(str(allocated_ue))
        
        return action
            

    def _group_experiences_by_episode(self, experiences: List[dict]) -> List[List[dict]]:
        """按episode分组经验"""
        episodes = {}
        for exp in experiences:
            episode_id = exp['episode_id']
            if episode_id not in episodes:
                episodes[episode_id] = []
            episodes[episode_id].append(exp)
        
        # 按时间步排序每个episode
        for episode_id in episodes:
            episodes[episode_id].sort(key=lambda x: x.get('step', 0))
        
        return list(episodes.values())
    def train_imitation_learning(self, expert_demonstrations, num_epochs, writer, accelerator):
        print(f"Starting imitation learning with {len(expert_demonstrations)} demonstrations for {num_epochs} epochs...")
        
        original_actor_lr = self.config.actor_lr
        original_value_lr = self.config.value_lr
        il_actor_lr = getattr(self.config, 'il_actor_lr', 1e-4) 
        il_value_lr = getattr(self.config, 'il_value_lr', 1e-4)
        for param_group in self.actor_optimizer.param_groups:
            param_group['lr'] = il_actor_lr
        for param_group in self.value_optimizer.param_groups:
            param_group['lr'] = il_value_lr
        
        # 收集所有专家经验
        all_expert_experiences = []
        for demo_episode in expert_demonstrations:
            all_expert_experiences.extend(demo_episode)
        
        print(f"Total expert experiences: {len(all_expert_experiences)}")
        
        # 模仿学习训练循环
        total_loss = 0
        num_batches = 0
        
        for epoch in range(num_epochs):
            epoch_loss = 0
            epoch_batches = 0
            
            # 随机打乱专家经验
            np.random.shuffle(all_expert_experiences)
            
            # 分批训练
            for i in range(0, len(all_expert_experiences), self.batch_size):
                batch = all_expert_experiences[i:i+self.batch_size]
                if len(batch) < self.batch_size // 2:  # 跳过太小的批次
                    continue
                    
                batch_loss = self._imitation_learning_update(batch)
                epoch_loss += batch_loss
                epoch_batches += 1
                
            avg_epoch_loss = epoch_loss / max(1, epoch_batches)
            total_loss += avg_epoch_loss
            num_batches += epoch_batches
            
            if (epoch + 1) % 1 == 0 and accelerator.is_main_process:
                writer.add_scalar("pretrain/bs_imitation_loss", avg_epoch_loss, epoch)
                print(f"Imitation Learning Epoch {epoch + 1}/{num_epochs}, Avg Loss: {avg_epoch_loss:.4f}")
        
        avg_total_loss = total_loss / max(1, num_epochs)
        print(f"Imitation learning completed. Average loss: {avg_total_loss:.4f}")
        for param_group in self.actor_optimizer.param_groups:
            param_group['lr'] = original_actor_lr
        for param_group in self.value_optimizer.param_groups:
            param_group['lr'] = original_value_lr
        return {
            'average_loss': avg_total_loss,
            'total_epochs': num_epochs,
            'total_experiences': len(all_expert_experiences)
        }

    def _imitation_learning_update(self, batch: List[dict]):
        """
        执行单次模仿学习更新
        """
        self.actor_model.train()
        
        states = [exp['state'] for exp in batch]
        expert_actions = [exp['action'] for exp in batch]
        
        # 计算当前策略的log概率和熵
        current_log_probs, entropy = self.compute_action_log_prob_and_entropy(states, expert_actions)
        
        # 模仿学习损失：最大化专家动作的log概率
        imitation_loss = -current_log_probs.mean()
        
        # 可选：添加熵正则化以避免策略过于确定
        entropy_bonus = entropy.mean() * 0.01  # 小的熵奖励
        total_loss = imitation_loss - entropy_bonus
        
        # 反向传播
        self.actor_optimizer.zero_grad()
        self.accelerator.backward(total_loss)
        
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.actor_model.parameters(), self.max_grad_norm)
        
        self.actor_optimizer.step()
        
        return total_loss.item()

    def train_value_function_on_demonstrations(self, expert_demonstrations, num_epochs, writer, accelerator):
        """
        使用专家示范数据训练价值函数
        """
        print(f"Training value function on demonstrations for {num_epochs} epochs...")
        
        # 为每个demonstration计算回报
        all_experiences_with_returns = []
        
        for demo_episode in expert_demonstrations:
            # 计算蒙特卡洛回报
            returns = []
            running_return = 0
            for exp in reversed(demo_episode):
                running_return = exp['reward'] + 0.99 * running_return  # gamma = 0.99
                returns.insert(0, running_return)
            
            # 添加回报信息
            for i, exp in enumerate(demo_episode):
                exp_with_return = exp.copy()
                exp_with_return['return'] = returns[i]
                all_experiences_with_returns.append(exp_with_return)
        
        # 训练价值函数
        total_loss = 0
        for epoch in range(num_epochs):
            epoch_loss = 0
            epoch_batches = 0
            
            np.random.shuffle(all_experiences_with_returns)
            
            for i in range(0, len(all_experiences_with_returns), self.batch_size):
                batch = all_experiences_with_returns[i:i+self.batch_size]
                if len(batch) < self.batch_size // 2:
                    continue
                    
                states = [exp['state'] for exp in batch]
                returns = [exp['return'] for exp in batch]
                
                batch_loss = self.update_value(states, returns)
                epoch_loss += batch_loss
                epoch_batches += 1
            
            avg_epoch_loss = epoch_loss / max(1, epoch_batches)
            total_loss += avg_epoch_loss
            
            if (epoch + 1) % 1 == 0 and accelerator.is_main_process:
                writer.add_scalar("pretrain/bs_value_loss", avg_epoch_loss, epoch)
                print(f"Value Function Training Epoch {epoch + 1}/{num_epochs}, Avg Loss: {avg_epoch_loss:.4f}")
        
        avg_total_loss = total_loss / max(1, num_epochs)
        print(f"Value function training completed. Average loss: {avg_total_loss:.4f}")
        
        return avg_total_loss
    def adjust_learning_rate(self, multiplier: float):
        """
        调整学习率乘数，用于课程学习中的学习率调整
        
        Args:
            multiplier: 学习率乘数
        """
        # 调整actor优化器学习率
        for param_group in self.actor_optimizer.param_groups:
            param_group['lr'] = self.config.actor_lr * multiplier
        
        # 调整value优化器学习率  
        for param_group in self.value_optimizer.param_groups:
            param_group['lr'] = self.config.value_lr * multiplier
    
    def save_model(self, path: str):
        # Only main process saves the model to avoid collective communication issues
        if self.accelerator.is_main_process:
            os.makedirs(path, exist_ok=True)
            # Unwrap models before saving if they were prepared by Accelerate
            unwrapped_actor_model = self.accelerator.unwrap_model(self.actor_model)
            unwrapped_value_model = self.accelerator.unwrap_model(self.value_model)

            # 保存actor模型
            unwrapped_actor_model.base_model.save_pretrained(os.path.join(path, 'actor_adapters'))
            # 保存value模型
            unwrapped_value_model.backbone.save_pretrained(os.path.join(path, 'value_adapters'))
            torch.save(unwrapped_value_model.value_head_op.state_dict(), os.path.join(path, 'value_head.pth'))
            print(f"Model saved to {path} by process {self.accelerator.process_index}")
        
        # Wait for main process to finish saving before all processes continue
        self.accelerator.wait_for_everyone()

        # os.makedirs(path, exist_ok=True)
        # # 保存actor模型
        # self.actor_model.base_model.save_pretrained(f'{path}/actor_adapters')
        # # 保存value模型
        # self.value_model.backbone.save_pretrained(f'{path}/value_adapters')
        # torch.save(self.value_model.value_head_op.state_dict(), f'{path}/value_head.pth')
        # print(f"Model saved to {path}")


    def load_model(self, path: str):
        """Loads the LoRA adapters and the value head."""
        self.actor_model.base_model = PeftModel.from_pretrained(
            self.actor_model.base_model,
            os.path.join(path, 'actor_adapters'),
            is_trainable=True
        )
        # self.value_model.backbone = PeftModel.from_pretrained(
        #     self.value_model.backbone,
        #     os.path.join(path, 'value_adapters'),
        #     is_trainable=True
        # )
        # self.value_model.value_head_op.load_state_dict(
        #     torch.load(os.path.join(path, 'value_head.pth'))
        # )

        print(f"Model loaded from {path}")

        self._create_optimizers()

class EpisodeBuffer:
    def __init__(self, max_episodes: int):
        self.max_episodes = max_episodes
        self.episodes = []
        self.episode_ids = []
        self.index = 0
    
    def add_episode(self, episode_experiences: List[dict], episode_id: int):
        if len(self.episodes) < self.max_episodes:
            self.episodes.append(episode_experiences)
            self.episode_ids.append(episode_id)
        else:
            self.episodes[self.index] = episode_experiences
            self.episode_ids[self.index] = episode_id
        self.index = (self.index + 1) % self.max_episodes
    
    def sample_episodes(self, num_episodes: int) -> List[List[dict]]:
        if len(self.episodes) < num_episodes:
            return self.episodes.copy()
        
        indices = np.random.choice(len(self.episodes), num_episodes, replace=False)
        return [self.episodes[i] for i in indices]
    
    def __len__(self):
        return len(self.episodes)
    
    def clear(self):
        self.episodes = []
        self.episode_ids = []
        self.index = 0

class PPOEpisodeBuffer:
    """专为PPO设计的buffer，只保存当前策略的数据"""
    def __init__(self):
        self.episodes = []
        self.episode_ids = []
    
    def add_episode(self, episode_experiences: List[dict], episode_id: int):
        self.episodes.append(episode_experiences)
        self.episode_ids.append(episode_id)
        # 添加demonstration标记
        if episode_id < 0:  # demonstration episode
            print(f"Added demonstration episode {episode_id}")
    
    def get_all_episodes(self) -> List[List[dict]]:
        """获取所有episodes，用于PPO训练"""
        return self.episodes.copy()
    
    def clear(self):
        """训练后清空buffer（保留demonstration）"""
        # 分离demonstration和正常episodes
        demo_episodes = []
        demo_ids = []
        
        for i, episode_id in enumerate(self.episode_ids):
            if episode_id < 0:  # demonstration episode
                demo_episodes.append(self.episodes[i])
                demo_ids.append(episode_id)
        
        # 只保留demonstration
        self.episodes = demo_episodes
        self.episode_ids = demo_ids
        print(f"Buffer cleared, kept {len(demo_episodes)} demonstration episodes")
    
    def __len__(self):
        return len(self.episodes)   
    
if __name__ == '__main__':
    config = Config().parse_args()
    agent = Agent(config)

    # 环境参数
    max_episodes = 100
    max_steps_per_episode = 10
    total_steps = 0

    # 收集episode数据
    rand_sen = ["I am a good man.", "I love you.", "What is your name?",
                "Where are you from?", "How old are you?", "What is your favorite color?",
                "Do you like music?", "What is your hobby?", "What is your job?",
                "What is your dream?"]

    for episode in range(max_episodes):
        agent.episode_count = episode
        episode_reward = 0
        
        for step in range(max_steps_per_episode):
            # 选择状态和动作
            state = rand_sen[np.random.randint(0, len(rand_sen))]
            
            agent_act = agent.select_action(state)
            action_text = agent_act['action_text'][0]
            action_sequence = agent_act['action_sequence'][0]
            log_prob = agent_act['log_prob'][0]
            
            # 环境反馈
            reward = np.random.randn()
            next_state = rand_sen[np.random.randint(0, len(rand_sen))]
            done = (step == max_steps_per_episode - 1) or (np.random.random() < 0.01)
            
            # 存储经验
            agent.store_experience(state, action_text, action_sequence, log_prob, 
                                 reward, next_state if not done else None, done)
            
            episode_reward += reward
            total_steps += 1
            
            # 检查是否需要训练
            if agent.should_update():
                results = agent.train_ppo_from_buffer()
                if results:
                    print(f"Episode {episode}, Step {total_steps}")
                    print(f"Policy Loss: {results['policy_loss']:.4f}")
                    print(f"Value Loss: {results['value_loss']:.4f}")
                    print(f"Entropy Loss: {results['entropy_loss']:.4f}")
                    print(f"total_experiences: {results['total_experiences']}")
                    print(f"Episode Reward: {episode_reward:.4f}")
                    print("-" * 50)
            
            if done:
                break