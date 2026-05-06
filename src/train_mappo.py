import os
import numpy as np
import torch
import torch.nn as nn
import argparse
from collections import deque
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from env_core import UplinkEnvironment
from mappo_agent import UEActor, BSActor, CentralCritic
from torch.utils.tensorboard import SummaryWriter 
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=device)

def make_linear_schedulers(opt_ue, opt_bs, opt_v, total_updates: int):
    def lr_lambda(step):
        # step 从 0 到 total_updates-1 线性衰减到 0
        frac = 1.0 - (step / float(max(1, total_updates)))
        return max(0.0, frac)
    sch_ue = LambdaLR(opt_ue, lr_lambda=lr_lambda)
    sch_bs = LambdaLR(opt_bs, lr_lambda=lr_lambda)
    sch_v  = LambdaLR(opt_v,  lr_lambda=lr_lambda)
    return sch_ue, sch_bs, sch_v

def preprocess_ue_obs(ue_obs_list, M, v_dcm, U_target=None):
    # obs: list of dicts length U
    feats = []
    for s in ue_obs_list:
        ot = float(s['ot']) if 'ot' in s else 0.0
        spec = float(s.get('spec_eff', 0.0))
        ep = float(s.get('ep_tot_rbgs', 0.0))
        dcm = float(s.get('dcm', 0))
        feats.append([
            ot / max(1.0, M),
            spec,                   # already 0~1-ish per env
            ep / max(1.0, M*24),   # crude normalization
            dcm / max(1.0, v_dcm)
        ])
    
    ue_obs_tensor = to_tensor(feats)  # [U_current, 4]
    
    # 如果指定了目标用户数，进行适配
    if U_target is not None:
        U_current = ue_obs_tensor.shape[0]
        if U_current < U_target:
            # 补零到目标用户数
            pad_shape = (U_target - U_current, ue_obs_tensor.shape[1])
            pad_tensor = torch.zeros(pad_shape, device=ue_obs_tensor.device, dtype=ue_obs_tensor.dtype)
            ue_obs_tensor = torch.cat([ue_obs_tensor, pad_tensor], dim=0)
        elif U_current > U_target:
            # 截断到目标用户数
            ue_obs_tensor = ue_obs_tensor[:U_target]
    
    return ue_obs_tensor

def preprocess_bs_obs(bs_obs, U, M, U_target=None):
    # bs_obs: {'c': (M,), 'g': (U,), 'eta': (U,), 'ucm':..., 'dcm':... }
    c = np.array(bs_obs['c'], dtype=np.int32).copy()
    # map env encoding to spec: idle=0, success=u, non-decodable=U+1
    # env uses: -1 collision, 666 idle/unassigned, otherwise ue_id
    c_mapped = []
    for ci in c:
        if ci == -1:
            c_mapped.append(U+2)
        elif ci == 666:
            c_mapped.append(0)
        else:
            c_mapped.append(int(ci)+1)
    c_arr = np.array(c_mapped, dtype=np.float32) / float(U+1)  # normalize

    g = np.array(bs_obs['g'], dtype=np.float32)  # already normalized
    eta = np.array(bs_obs['eta'], dtype=np.float32)  # spec eff [0..1] approx
    
    # 如果指定了目标用户数，对g和eta进行适配
    if U_target is not None:
        if U < U_target:
            # 补零到目标用户数
            g_pad = np.zeros(U_target - U, dtype=np.float32)
            eta_pad = np.zeros(U_target - U, dtype=np.float32)
            g = np.concatenate([g, g_pad])
            eta = np.concatenate([eta, eta_pad])
        elif U > U_target:
            # 截断到目标用户数
            g = g[:U_target]
            eta = eta[:U_target]

    feat = np.concatenate([c_arr, g, eta], axis=0)  # [M + U_adapted + U_adapted]
    return to_tensor(feat)

def run_behavioral_cloning(num_episodes=1000, num_epochs=50):
    """
    执行模仿学习来预训练 Actors
    """
    # 初始化环境和模型
    U, M, T_steps = 5, 5, 24
    history_len = 3
    lr = 1e-4
    batch_size = 1024 # BC可以用更大的batch size

    env = UplinkEnvironment(min_ues=U, max_ues=U, M=M, T_steps=T_steps, TTI=5e-4, buffer_size=1e9, L_sdu=[256], p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
    
    ue_base_obs_dim = 4
    bs_base_obs_dim = M + U + U
    v_ucm = env.ues[0].ucm_vocab
    v_dcm = env.bs.dcm_vocab

    ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M, ucm_vocab=v_ucm, history_len=history_len, hidden=(256, 256)).to(device)
    bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U, history_len=history_len, hidden=(256, 256)).to(device)
    
    # 收集专家数据
    print(f"正在收集 {num_episodes} 个 episodes 的专家数据...")
    expert_ue_obs, expert_bs_obs = [], []
    expert_ue_am, expert_ue_bmp, expert_ue_ac = [], [], []
    expert_bs_act = []

    for episode in range(num_episodes):
        obs_pack, _ = env.reset()
        history_buf = HistoryBuffer(U, M, ue_base_obs_dim, bs_base_obs_dim, history_len)
        for t in range(T_steps):
            ue_obs_tensor = preprocess_ue_obs(obs_pack["ue_obs"], M, v_ucm+1)
            bs_obs_tensor = preprocess_bs_obs(obs_pack["bs_obs"], U, M)
            history_buf.add_obs(ue_obs_tensor, bs_obs_tensor)
            
            ue_input = history_buf.get_ue_input()
            bs_input = history_buf.get_bs_input()
            
            # 从环境中获取专家动作
            (am_h, a_bmp_h, ac_h), bs_actions_h = env.get_heuristic_actions(heuristic_type="pf")
            
            # 存储数据 (展平UE维度)
            for i in range(U):
                expert_ue_obs.append(ue_input[i])
                expert_ue_am.append(am_h[i])
                expert_ue_bmp.append(a_bmp_h[i])
                expert_ue_ac.append(ac_h[i])
            
            expert_bs_obs.append(bs_input)
            expert_bs_act.append(bs_actions_h)

            # 更新环境和历史缓冲区
            ue_actions_for_env = []
            for i in range(U):
                ue_actions_for_env.append({'am': am_h[i], 'a_bmp': a_bmp_h[i], 'ac': ac_h[i]})
            
            info = env.step(ue_actions_for_env, bs_actions_h.tolist())
            obs_pack = {"ue_obs": info["ue_obs"], "bs_obs": info["bs_obs"]}
            
            am_t, a_bmp_t, ac_t = to_tensor(am_h), to_tensor(a_bmp_h), to_tensor(ac_h)
            bs_act_t = to_tensor(bs_actions_h)
            history_buf.add_actions((am_t, a_bmp_t, ac_t), bs_act_t)

    # UE Dataset
    ue_obs_T = torch.stack(expert_ue_obs)
    ue_am_T = torch.tensor(expert_ue_am, dtype=torch.long)
    ue_bmp_T = torch.tensor(expert_ue_bmp, dtype=torch.float32)
    ue_ac_T = torch.tensor(expert_ue_ac, dtype=torch.long)
    ue_dataset = TensorDataset(ue_obs_T, ue_am_T, ue_bmp_T, ue_ac_T)
    ue_loader = DataLoader(ue_dataset, batch_size=batch_size, shuffle=True)
    
    # BS Dataset
    bs_obs_T = torch.stack(expert_bs_obs)
    bs_act_T = torch.tensor(expert_bs_act, dtype=torch.long)
    bs_dataset = TensorDataset(bs_obs_T, bs_act_T)
    bs_loader = DataLoader(bs_dataset, batch_size=batch_size, shuffle=True)

    # 监督学习
    opt_ue = Adam(ue_actor.parameters(), lr=lr)
    opt_bs = Adam(bs_actor.parameters(), lr=lr)
    
    loss_fn_categorical = nn.CrossEntropyLoss()
    loss_fn_binary = nn.BCEWithLogitsLoss() # 用于bitmap，数值更稳定

    print("开始进行模仿学习训练...")
    for epoch in range(num_epochs):
        # --- 训练 UE Actor ---
        total_ue_loss = 0
        for obs, am, bmp, ac in ue_loader:
            obs, am, bmp, ac = obs.to(device), am.to(device), bmp.to(device), ac.to(device)
            
            logits = ue_actor(obs)
            loss_am = loss_fn_categorical(logits['am_logits'], am)
            loss_bmp = loss_fn_binary(logits['a_bmp_logits'], bmp)
            loss_ac = loss_fn_categorical(logits['ac_logits'], ac)
            
            loss = loss_am + loss_bmp + loss_ac
            
            opt_ue.zero_grad()
            loss.backward()
            opt_ue.step()
            total_ue_loss += loss.item()

        # --- 训练 BS Actor ---
        total_bs_loss = 0
        for obs, act in bs_loader:
            obs, act = obs.to(device), act.to(device)
            
            logits_list = bs_actor(obs) # list of [B, V]
            loss = 0
            for i in range(U):
                loss += loss_fn_categorical(logits_list[i], act[:, i])
            
            opt_bs.zero_grad()
            loss.backward()
            opt_bs.step()
            total_bs_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs} | UE Loss: {total_ue_loss/len(ue_loader):.4f} | BS Loss: {total_bs_loss/len(bs_loader):.4f}")

    # 保存预训练模型
    exp_name = "bc_pretrained"
    os.makedirs(f"checkpoints/{exp_name}", exist_ok=True)
    torch.save({
        "ue_actor": ue_actor.state_dict(),
        "bs_actor": bs_actor.state_dict(),
    }, f"checkpoints/{exp_name}/bc_final.pt")
    print(f"预训练模型已保存到: checkpoints/{exp_name}/bc_final.pt")


class HistoryBuffer:
    """管理历史观测和动作"""
    def __init__(self, U, M, ue_base_obs_dim, bs_base_obs_dim, history_len=3):
        self.history_len = history_len
        self.U = U
        self.M = M
        
        # UE历史缓冲区
        self.ue_obs_history = deque(maxlen=history_len)
        self.ue_action_history = deque(maxlen=history_len-1)  # 只需要k-1个历史动作
        
        # BS历史缓冲区
        self.bs_obs_history = deque(maxlen=history_len)
        self.bs_action_history = deque(maxlen=history_len-1)
        
        # 初始化为零
        self.reset(ue_base_obs_dim, bs_base_obs_dim)
    
    def reset(self, ue_base_obs_dim, bs_base_obs_dim):
        """重置历史缓冲区"""
        self.ue_obs_history.clear()
        self.ue_action_history.clear()
        self.bs_obs_history.clear()
        self.bs_action_history.clear()
        
        # 用零填充初始历史
        for _ in range(self.history_len):
            # 【设备修复】确保初始张量在正确的设备上
            self.ue_obs_history.append(torch.zeros(self.U, ue_base_obs_dim, device=device))
            self.bs_obs_history.append(torch.zeros(bs_base_obs_dim, device=device))
        
        for _ in range(self.history_len - 1):
            # UE动作历史: [am, a_bmp, ac] 转换为向量形式
            zero_ue_action = torch.zeros(self.U, 1 + self.M + 1, device=device)  # am(1) + a_bmp(M) + ac(1)
            self.ue_action_history.append(zero_ue_action)
            # BS动作历史
            self.bs_action_history.append(torch.zeros(self.U, device=device))

    def add_obs(self, ue_obs, bs_obs):
        """仅添加新的观测"""
        self.ue_obs_history.append(ue_obs.clone())
        self.bs_obs_history.append(bs_obs.clone())
        
    def add_actions(self, ue_actions, bs_actions):
        """仅添加新的动作"""
        # 将UE动作转换为向量形式
        am, a_bmp, ac = ue_actions
        am_vec = am.float().unsqueeze(1)
        ac_vec = ac.float().unsqueeze(1)
        # a_bmp 的形状已经是 [U, M]，只需确保类型正确
        a_bmp_vec = a_bmp.float()
        
        # 沿着最后一个维度拼接
        ue_action_vec = torch.cat([am_vec, a_bmp_vec, ac_vec], dim=1)

        self.ue_action_history.append(ue_action_vec)
        self.bs_action_history.append(bs_actions.clone().float())
    
    def get_ue_input(self):
        """获取UE的完整输入（历史观测+历史动作）"""
        # 拼接历史观测 [history_len, U, obs_dim] -> [U, history_len * obs_dim]
        obs_concat = torch.cat(list(self.ue_obs_history), dim=-1)
        
        # 拼接历史动作 [history_len-1, U, action_dim] -> [U, (history_len-1) * action_dim]  
        if len(self.ue_action_history) > 0:
            action_concat = torch.cat(list(self.ue_action_history), dim=-1)
            return torch.cat([obs_concat, action_concat], dim=-1)
        else:
            return obs_concat
    
    def get_bs_input(self):
        """获取BS的完整输入（历史观测+历史动作）"""
        # 拼接历史观测
        obs_concat = torch.cat(list(self.bs_obs_history), dim=-1)
        
        # 拼接历史动作
        if len(self.bs_action_history) > 0:
            action_concat = torch.cat(list(self.bs_action_history), dim=-1)
            return torch.cat([obs_concat, action_concat], dim=-1)
        else:
            return obs_concat

class RolloutBuffer:
    def __init__(self, T, U, M, ue_obs_dim, bs_obs_dim):
        self.T = T
        self.U = U
        self.ue_obs = torch.zeros(T, U, ue_obs_dim, device=device)
        self.ue_actions = {
            "am": torch.zeros(T, U, dtype=torch.long, device=device),
            "a_bmp": torch.zeros(T, U, M, dtype=torch.float32, device=device),  
            "ac": torch.zeros(T, U, dtype=torch.long, device=device),
        }
        self.ue_logp = torch.zeros(T, U, device=device)
        self.ue_ent = torch.zeros(T, U, device=device)

        self.bs_obs = torch.zeros(T, bs_obs_dim, device=device)
        self.bs_action = torch.zeros(T, U, dtype=torch.long, device=device)
        self.bs_logp = torch.zeros(T, device=device)
        self.bs_ent = torch.zeros(T, device=device)

        self.rew = torch.zeros(T, device=device)
        self.done = torch.zeros(T, device=device)
        self.val = torch.zeros(T, device=device)
        self.adv = torch.zeros(T, device=device)
        self.ret = torch.zeros(T, device=device)
        self.ptr = 0

    def add_step(self, t, ue_obs, ue_act, ue_logp, ue_ent, bs_obs, bs_act, bs_logp, bs_ent, rew, done, val):
        self.ue_obs[t] = ue_obs
        self.ue_actions["am"][t] = ue_act[0]
        self.ue_actions["a_bmp"][t] = ue_act[1] 
        self.ue_actions["ac"][t] = ue_act[2]
        self.ue_logp[t] = ue_logp.detach()
        self.ue_ent[t] = ue_ent.detach()

        self.bs_obs[t] = bs_obs
        self.bs_action[t] = bs_act
        self.bs_logp[t] = bs_logp.detach()
        self.bs_ent[t] = bs_ent.detach()

        self.rew[t] = rew
        self.done[t] = float(done)
        self.val[t] = val
        self.ptr = t + 1

    def compute_gae(self, last_val, gamma=0.99, lam=0.95):
        adv = torch.zeros(self.T, device=device)
        last_gae = 0.0
        for t in reversed(range(self.T)):
            next_non_terminal = 1.0 - (self.done[t] if t < self.T - 1 else 0.0)
            next_value = self.val[t+1] if t < self.T - 1 else last_val
            delta = self.rew[t] + gamma * next_value * next_non_terminal - self.val[t]
            last_gae = delta + gamma * lam * next_non_terminal * last_gae
            adv[t] = last_gae
        self.adv = adv
        self.ret = self.adv + self.val

def load_models(ckpt_path, ue_actor, bs_actor, critic, map_location=None):
    state = torch.load(ckpt_path, map_location=map_location or device)
    ue_actor.load_state_dict(state["ue_actor"])
    bs_actor.load_state_dict(state["bs_actor"])
    critic.load_state_dict(state["critic"])
    return state.get("update", 0)


@torch.no_grad()
def evaluate_policy(eval_env, ue_actor, bs_actor, U_test, M, v_ucm, U_train=None, history_len=3, episodes=5, horizon=24):
    """
    评估策略，支持跨用户数兼容
    Args:
        eval_env: 评估环境
        ue_actor, bs_actor: 智能体模型
        U_test: 当前评估环境的用户数
        M: 小区数
        v_ucm: UE UCM词汇表大小
        U_train: 模型训练时的用户数，如果不指定则默认为U_test
        history_len: 历史长度
        episodes: 评估episode数
        horizon: 每个episode的步数
    """
    if U_train is None:
        U_train = U_test
        
    ue_actor.eval()
    bs_actor.eval()

    avg_goodputs_list = []
    fairness_index_list = []
    geo_goodputs_list = []
    collision_rate_list = []

    ue_base_obs_dim = 4
    bs_base_obs_dim = M + U_train + U_train  # 注意：这里用U_train因为模型期望的维度

    for _ in range(episodes):
        obs_pack, _ = eval_env.reset(multi_obj=False)
        # 为每个episode创建历史缓冲区，使用U_train作为模型维度
        history_buf = HistoryBuffer(U_train, M, ue_base_obs_dim, bs_base_obs_dim, history_len)
        ep_colli, ep_geo = 0, 0
        for t in range(horizon):
            # 预处理观测，适配到训练时的用户数
            ue_obs_tensor = preprocess_ue_obs(obs_pack["ue_obs"], M, v_ucm+1, U_target=U_train)
            bs_obs_tensor = preprocess_bs_obs(obs_pack["bs_obs"], U_test, M, U_target=U_train)
            
            # 添加到历史缓冲区（仅观测，不包含动作）
            history_buf.add_obs(ue_obs_tensor, bs_obs_tensor)
            
            # 获取包含历史的输入
            ue_input = history_buf.get_ue_input()
            bs_input = history_buf.get_bs_input().unsqueeze(0)
            import time
            t0=time.time()
            (am, a_bmp, ac), _, _, _ = ue_actor.act(ue_input)
            print(time.time()-t0)
            bs_actions, _, _, _ = bs_actor.act(bs_input)
            bs_actions = bs_actions.squeeze(0)

            # 处理动作适配：截断或复制扩展
            if U_test <= U_train:
                # 截断到实际用户数
                am_adapted = am[:U_test]
                a_bmp_adapted = a_bmp[:U_test]
                ac_adapted = ac[:U_test]
                bs_actions_adapted = bs_actions[:U_test]
            else:
                # 扩展到实际用户数：复制现有动作来填充
                am_adapted = torch.cat([am, am[:(U_test - U_train)]], dim=0)
                a_bmp_adapted = torch.cat([a_bmp, a_bmp[:(U_test - U_train)]], dim=0)
                ac_adapted = torch.cat([ac, ac[:(U_test - U_train)]], dim=0)
                bs_actions_adapted = torch.cat([bs_actions, bs_actions[:(U_test - U_train)]], dim=0)

            ue_actions = []
            for i in range(U_test):
                bmp = a_bmp_adapted[i].cpu().numpy().astype(np.int32)
                ue_actions.append({
                    'am': int(am_adapted[i].item()),
                    'a_bmp': bmp,
                    'ac': int(ac_adapted[i].item())
                })
            bs_act_list = [int(bs_actions_adapted[i].item()) for i in range(U_test)]

            info = eval_env.step(ue_actions, bs_act_list)
            stats = info["statistics"]

            ep_colli += stats.get("collision_rate", 0.0)
            ep_geo += stats.get("geo_goodputs", 0.0)

            # 将动作添加到历史缓冲区用于下一步（使用完整的U_train维度动作）
            history_buf.add_actions((am, a_bmp, ac), bs_actions)

            obs_pack = {
                "ue_obs": info["ue_obs"],
                "bs_obs": info["bs_obs"]
            }
            if info.get("done", False):
                break
        s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
        final_throughput_mbps = s1 / eval_env.T / eval_env.TTI / 1e6
        avg_goodputs_list.append(final_throughput_mbps)
        fairness_index_list.append(stats.get("sum_fairness_index", 0.0))
        collision_rate_list.append(ep_colli / (horizon + 1))
        geo_goodputs_list.append(ep_geo / (horizon + 1))

    ue_actor.train()
    bs_actor.train()

    def mean(x): return float(np.mean(x)) if len(x) > 0 else 0.0
    return {
        "avg_goodputs": mean(avg_goodputs_list),
        "fairness_index": mean(fairness_index_list),
        "geo_goodputs": mean(geo_goodputs_list),
        "collision_rate": mean(collision_rate_list),
    }
@torch.no_grad()
def evaluate_expert_policy(heuristic_type="saloha", episodes=5, horizon=24):
    """评估专家方法（启发式算法）的性能"""
    # 环境配置（与训练时一致）
    U, M = 5, 5
    TTI = 5e-4
    eval_env = UplinkEnvironment(
        min_ues=U, max_ues=U, M=M, T_steps=24, TTI=TTI,
        buffer_size=1e9, L_sdu=[256], p_a=[0.1,0.3,0.8],
        tbl_error_rate=0.001, cbl_error_rate=0,
        scheduling="ai", language=False
    )

    avg_goodputs_list = []
    fairness_index_list = []
    geo_goodputs_list = []
    collision_rate_list = []

    print(f"开始评估专家方法 {heuristic_type.upper()}，共 {episodes} 个episodes...")

    for ep in range(episodes):
        obs_pack, _ = eval_env.reset(multi_obj=False)
        ep_colli, ep_geo = 0, 0
        
        for t in range(horizon):
            # 使用专家方法生成动作
            (am_h, a_bmp_h, ac_h), bs_actions_h = eval_env.get_heuristic_actions(heuristic_type=heuristic_type)
            
            # 构建环境动作格式
            ue_actions = []
            for i in range(U):
                ue_actions.append({
                    'am': int(am_h[i]),
                    'a_bmp': a_bmp_h[i].astype(np.int32),  # 确保类型正确
                    'ac': int(ac_h[i])
                })
            bs_act_list = bs_actions_h.tolist()

            # 环境步进
            info = eval_env.step(ue_actions, bs_act_list)
            stats = info["statistics"]

            ep_colli += stats.get("collision_rate", 0.0)
            ep_geo += stats.get("geo_goodputs", 0.0)

            obs_pack = {
                "ue_obs": info["ue_obs"],
                "bs_obs": info["bs_obs"]
            }
            if info.get("done", False):
                break

        # 计算最终吞吐量
        s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
        final_throughput_mbps = s1 / eval_env.T / eval_env.TTI / 1e6
        avg_goodputs_list.append(final_throughput_mbps)
        fairness_index_list.append(stats.get("sum_fairness_index", 0.0))
        collision_rate_list.append(ep_colli / (horizon + 1))
        geo_goodputs_list.append(ep_geo / (horizon + 1))

        print(f"Episode {ep+1}/{episodes}: Throughput={final_throughput_mbps:.4f} Mbps, "
              f"Fairness={stats.get('sum_fairness_index', 0.0):.4f}")

    def mean(x): return float(np.mean(x)) if len(x) > 0 else 0.0
    
    # 计算平均结果
    results = {
        "avg_goodputs": mean(avg_goodputs_list),
        "fairness_index": mean(fairness_index_list),
        "geo_goodputs": mean(geo_goodputs_list),
        "collision_rate": mean(collision_rate_list),
    }
    
    # 打印评估结果
    print("\n" + "="*60)
    print(f"       专家方法 {heuristic_type.upper()} 评估结果")  
    print("="*60)
    print(f"Average Goodputs:        {results['avg_goodputs']:.4f} Mbps")
    print(f"Fairness Index:          {results['fairness_index']:.4f}")
    print(f"Geometric Mean Goodputs: {results['geo_goodputs']:.4f} Mbps") 
    print(f"Collision Rate:          {results['collision_rate']:.4f}")
    print("="*60)
    
    return results

@torch.no_grad()
def evaluate_pa_scenarios(ckpt_path, U_train, test_u, l_sdu, episodes_per_scenario=5, horizon=24, num_repeats=3):
    """测试固定UE在不同pa配置下的效果"""
    print(f"\n{'='*80}")
    print(f"开始PA场景测试: 模型训练U={U_train}, 测试U={test_u}, 重复{num_repeats}次")
    print(f"{'='*80}")
    
    test_scenarios = [
        {'pa': [0.1,0.3,0.8], 'name': 'Baseline'},
        {'pa': [0.05,0.1,0.1], 'name': 'Low_Traffic'},
        {'pa': [0.15,0.15,0.15], 'name': 'Medium_Traffic'},
        {'pa': [0.25,0.25,0.25], 'name': 'High_Traffic'},
        {'pa': [0.35,0.35,0.35], 'name': 'VeryHigh_Traffic'},
        {'pa': [0.65,0.65,0.65], 'name': 'Extreme_Traffic'},
    ]
    
    M = 5
    history_len = 3
    ue_base_obs_dim = 4
    bs_base_obs_dim = M + U_train + U_train
    
    # 创建临时环境获取vocab
    temp_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=M, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
    v_ucm, v_dcm = temp_env.ues[0].ucm_vocab, temp_env.bs.dcm_vocab
    
    # 构建模型
    ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M, ucm_vocab=v_ucm, history_len=history_len, hidden=(256, 256)).to(device)
    bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U_train, history_len=history_len, hidden=(256, 256)).to(device)
    
    # 加载checkpoint
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    ue_actor.load_state_dict(state["ue_actor"])
    bs_actor.load_state_dict(state["bs_actor"])
    print(f"成功加载模型: {ckpt_path}")
    
    all_results = {}
    for scenario in test_scenarios:
        scenario_name, pa_config = scenario['name'], scenario['pa']
        print(f"\n{'-'*60}\n测试场景: {scenario_name} (pa={pa_config})\n{'-'*60}")
        
        repeat_results = {'avg_goodputs': [], 'fairness_index': [], 'geo_goodputs': [], 'collision_rate': []}
        
        for repeat in range(num_repeats):
            print(f"  重复实验 {repeat+1}/{num_repeats}...")
            eval_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=M, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=pa_config, tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
            stats = evaluate_policy(eval_env, ue_actor, bs_actor, test_u, M, v_ucm, U_train=U_train, episodes=episodes_per_scenario, horizon=horizon)
            
            for key, value in stats.items():
                repeat_results[key].append(value)
            print(f"    结果: Goodputs={stats['avg_goodputs']:.4f}, Fairness={stats['fairness_index']:.4f}, Collision={stats['collision_rate']:.4f}")
        
        # 计算统计结果
        scenario_stats = {}
        for metric, values in repeat_results.items():
            scenario_stats[metric] = {'mean': np.mean(values), 'std': np.std(values, ddof=1) if len(values) > 1 else 0.0}
        all_results[scenario_name] = scenario_stats
        
        print(f"\n  场景 {scenario_name} 汇总结果 ({num_repeats}次重复):")
        print(f"    Average Goodputs:  {scenario_stats['avg_goodputs']['mean']:.4f} ± {scenario_stats['avg_goodputs']['std']:.4f} Mbps")
        print(f"    Fairness Index:    {scenario_stats['fairness_index']['mean']:.4f} ± {scenario_stats['fairness_index']['std']:.4f}")
        print(f"    Geo Mean Goodputs: {scenario_stats['geo_goodputs']['mean']:.4f} ± {scenario_stats['geo_goodputs']['std']:.4f} Mbps")
        print(f"    Collision Rate:    {scenario_stats['collision_rate']['mean']:.4f} ± {scenario_stats['collision_rate']['std']:.4f}")
    
    # 最终汇总表格
    print(f"\n{'='*80}\n                    PA场景测试最终结果汇总\n{'='*80}")
    print(f"{'场景':<15} {'Goodputs(Mbps)':<20} {'Fairness':<15} {'Geo_Goodputs(Mbps)':<20} {'Collision_Rate':<15}")
    print(f"{'-'*80}")
    
    for scenario_name, stats in all_results.items():
        goodputs_str = f"{stats['avg_goodputs']['mean']:.3f}±{stats['avg_goodputs']['std']:.3f}"
        fairness_str = f"{stats['fairness_index']['mean']:.3f}±{stats['fairness_index']['std']:.3f}"
        geo_str = f"{stats['geo_goodputs']['mean']:.3f}±{stats['geo_goodputs']['std']:.3f}"
        collision_str = f"{stats['collision_rate']['mean']:.3f}±{stats['collision_rate']['std']:.3f}"
        print(f"{scenario_name:<15} {goodputs_str:<20} {fairness_str:<15} {geo_str:<20} {collision_str:<15}")
    
    print(f"{'='*80}\n测试完成! 模型训练U={U_train}, 测试U={test_u}, 每场景{episodes_per_scenario}episodes, {num_repeats}次重复\n{'='*80}")
    return all_results

@torch.no_grad()
def evaluate_error_rate_scenarios(ckpt_path, U_train, test_u, l_sdu, episodes_per_scenario=5, horizon=24, num_repeats=3):
    """测试不同tbl_error_rate下的效果"""
    print(f"\n{'='*80}")
    print(f"开始错误率场景测试: 模型训练U={U_train}, 测试U={test_u}, 重复{num_repeats}次")
    print(f"{'='*80}")
    
    error_rates = [0.001, 0.01, 0.05, 0.1, 0.15]
    M, history_len, ue_base_obs_dim = 5, 3, 4
    bs_base_obs_dim = M + U_train + U_train
    
    # 创建模型
    temp_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=M, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
    v_ucm, v_dcm = temp_env.ues[0].ucm_vocab, temp_env.bs.dcm_vocab
    ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M, ucm_vocab=v_ucm, history_len=history_len, hidden=(256, 256)).to(device)
    bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U_train, history_len=history_len, hidden=(256, 256)).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    ue_actor.load_state_dict(state["ue_actor"])
    bs_actor.load_state_dict(state["bs_actor"])
    print(f"成功加载模型: {ckpt_path}")
    
    all_results = {}
    for err_rate in error_rates:
        scenario_name = f"TBL_Error_{err_rate}"
        print(f"\n{'-'*60}\n测试场景: {scenario_name}\n{'-'*60}")
        repeat_results = {'avg_goodputs': [], 'fairness_index': [], 'geo_goodputs': [], 'collision_rate': []}
        
        for repeat in range(num_repeats):
            print(f"  重复实验 {repeat+1}/{num_repeats}...")
            eval_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=M, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=err_rate, cbl_error_rate=0.01, scheduling="ai", language=False)
            stats = evaluate_policy(eval_env, ue_actor, bs_actor, test_u, M, v_ucm, U_train=U_train, episodes=episodes_per_scenario, horizon=horizon)
            for key, value in stats.items():
                repeat_results[key].append(value)
            print(f"    结果: Goodputs={stats['avg_goodputs']:.4f}, Fairness={stats['fairness_index']:.4f}, Collision={stats['collision_rate']:.4f}")
        
        scenario_stats = {metric: {'mean': np.mean(values), 'std': np.std(values, ddof=1) if len(values) > 1 else 0.0} for metric, values in repeat_results.items()}
        all_results[scenario_name] = scenario_stats
        print(f"\n  场景 {scenario_name} 汇总结果:")
        print(f"    Average Goodputs:  {scenario_stats['avg_goodputs']['mean']:.4f} ± {scenario_stats['avg_goodputs']['std']:.4f} Mbps")
        print(f"    Fairness Index:    {scenario_stats['fairness_index']['mean']:.4f} ± {scenario_stats['fairness_index']['std']:.4f}")
        print(f"    Collision Rate:    {scenario_stats['collision_rate']['mean']:.4f} ± {scenario_stats['collision_rate']['std']:.4f}")
    
    # 最终汇总表格
    print(f"\n{'='*80}\n                    错误率场景测试最终结果汇总\n{'='*80}")
    print(f"{'场景':<15} {'Goodputs(Mbps)':<20} {'Fairness':<15} {'Collision_Rate':<15}")
    print(f"{'-'*65}")
    for scenario_name, stats in all_results.items():
        goodputs_str = f"{stats['avg_goodputs']['mean']:.3f}±{stats['avg_goodputs']['std']:.3f}"
        fairness_str = f"{stats['fairness_index']['mean']:.3f}±{stats['fairness_index']['std']:.3f}"
        collision_str = f"{stats['collision_rate']['mean']:.3f}±{stats['collision_rate']['std']:.3f}"
        print(f"{scenario_name:<15} {goodputs_str:<20} {fairness_str:<15} {collision_str:<15}")
    print(f"{'='*65}")
    return all_results

@torch.no_grad()
def evaluate_user_scaling_scenarios(ckpt_path, U_train, l_sdu, episodes_per_scenario=5, horizon=24, num_repeats=3):
    """测试不同用户数下的效果"""
    print(f"\n{'='*80}")
    print(f"开始用户数缩放测试: 模型训练U={U_train}, 重复{num_repeats}次")
    print(f"{'='*80}")
    
    # 智能选择测试用户数范围，避免过大的用户数导致性能下降
    all_user_counts = [2, 3, 4, 5, 6, 7, 8, 10]
    user_counts = [u for u in all_user_counts if u <= U_train + 5]  # 限制最大不超过训练用户数+5
    print(f"测试用户数范围: {user_counts} (训练时U={U_train})")
    
    M, history_len, ue_base_obs_dim = 5, 3, 4
    bs_base_obs_dim = M + U_train + U_train
    
    # 创建模型
    temp_env = UplinkEnvironment(min_ues=U_train, max_ues=U_train, M=M, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
    v_ucm, v_dcm = temp_env.ues[0].ucm_vocab, temp_env.bs.dcm_vocab
    ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M, ucm_vocab=v_ucm, history_len=history_len, hidden=(256, 256)).to(device)
    bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U_train, history_len=history_len, hidden=(256, 256)).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    ue_actor.load_state_dict(state["ue_actor"])
    bs_actor.load_state_dict(state["bs_actor"])
    print(f"成功加载模型: {ckpt_path}")
    
    all_results = {}
    for test_u in user_counts:
        scenario_name = f"U={test_u}"
        print(f"\n{'-'*60}\n测试场景: {scenario_name}\n{'-'*60}")
        repeat_results = {'avg_goodputs': [], 'fairness_index': [], 'geo_goodputs': [], 'collision_rate': []}
        
        for repeat in range(num_repeats):
            print(f"  重复实验 {repeat+1}/{num_repeats}...")
            eval_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=M, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
            stats = evaluate_policy(eval_env, ue_actor, bs_actor, test_u, M, v_ucm, U_train=U_train, episodes=episodes_per_scenario, horizon=horizon)
            for key, value in stats.items():
                repeat_results[key].append(value)
            print(f"    结果: Goodputs={stats['avg_goodputs']:.4f}, Fairness={stats['fairness_index']:.4f}, Collision={stats['collision_rate']:.4f}")
        
        scenario_stats = {metric: {'mean': np.mean(values), 'std': np.std(values, ddof=1) if len(values) > 1 else 0.0} for metric, values in repeat_results.items()}
        all_results[scenario_name] = scenario_stats
        print(f"\n  场景 {scenario_name} 汇总结果:")
        print(f"    Average Goodputs:  {scenario_stats['avg_goodputs']['mean']:.4f} ± {scenario_stats['avg_goodputs']['std']:.4f} Mbps")
        print(f"    Fairness Index:    {scenario_stats['fairness_index']['mean']:.4f} ± {scenario_stats['fairness_index']['std']:.4f}")
        print(f"    Collision Rate:    {scenario_stats['collision_rate']['mean']:.4f} ± {scenario_stats['collision_rate']['std']:.4f}")
    
    # 最终汇总表格
    print(f"\n{'='*80}\n                    用户数缩放测试最终结果汇总\n{'='*80}")
    print(f"{'用户数':<10} {'Goodputs(Mbps)':<20} {'Fairness':<15} {'Collision_Rate':<15}")
    print(f"{'-'*60}")
    for scenario_name, stats in all_results.items():
        goodputs_str = f"{stats['avg_goodputs']['mean']:.3f}±{stats['avg_goodputs']['std']:.3f}"
        fairness_str = f"{stats['fairness_index']['mean']:.3f}±{stats['fairness_index']['std']:.3f}"
        collision_str = f"{stats['collision_rate']['mean']:.3f}±{stats['collision_rate']['std']:.3f}"
        print(f"{scenario_name:<10} {goodputs_str:<20} {fairness_str:<15} {collision_str:<15}")
    print(f"{'='*60}")
    return all_results

@torch.no_grad()
def evaluate_m_scaling_scenarios(ckpt_path, U_train, test_u, l_sdu, episodes_per_scenario=5, horizon=24, num_repeats=3):
    """测试不同M值下的效果"""
    print(f"\n{'='*80}")
    print(f"开始M值缩放测试: 模型训练M=5, 测试U={test_u}, 重复{num_repeats}次")
    print(f"{'='*80}")
    
    m_values = [3, 5, 8]  # 测试不同的M值
    M_train = 5  # 模型训练时的M值
    history_len, ue_base_obs_dim = 3, 4
    
    # 使用训练时的M值构建模型
    bs_base_obs_dim = M_train + U_train + U_train
    temp_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=M_train, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
    v_ucm, v_dcm = temp_env.ues[0].ucm_vocab, temp_env.bs.dcm_vocab
    
    # 构建模型（使用训练时的M=5）
    ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M_train, ucm_vocab=v_ucm, history_len=history_len, hidden=(256, 256)).to(device)
    bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U_train, history_len=history_len, hidden=(256, 256)).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    ue_actor.load_state_dict(state["ue_actor"])
    bs_actor.load_state_dict(state["bs_actor"])
    print(f"成功加载模型: {ckpt_path}")
    
    all_results = {}
    for test_m in m_values:
        scenario_name = f"M={test_m}"
        print(f"\n{'-'*60}\n测试场景: {scenario_name}\n{'-'*60}")
        repeat_results = {'avg_goodputs': [], 'fairness_index': [], 'geo_goodputs': [], 'collision_rate': []}
        
        for repeat in range(num_repeats):
            print(f"  重复实验 {repeat+1}/{num_repeats}...")
            eval_env = UplinkEnvironment(min_ues=test_u, max_ues=test_u, M=test_m, T_steps=24, TTI=5e-4, buffer_size=1e9, L_sdu=l_sdu, p_a=[0.1,0.3,0.8], tbl_error_rate=0.001, cbl_error_rate=0.01, scheduling="ai", language=False)
            # 使用适配后的M值进行评估
            stats = evaluate_policy_m_adapted(eval_env, ue_actor, bs_actor, test_u, test_m, M_train, v_ucm, U_train=U_train, episodes=episodes_per_scenario, horizon=horizon)
            for key, value in stats.items():
                repeat_results[key].append(value)
            print(f"    结果: Goodputs={stats['avg_goodputs']:.4f}, Fairness={stats['fairness_index']:.4f}, Collision={stats['collision_rate']:.4f}")
        
        scenario_stats = {metric: {'mean': np.mean(values), 'std': np.std(values, ddof=1) if len(values) > 1 else 0.0} for metric, values in repeat_results.items()}
        all_results[scenario_name] = scenario_stats
        print(f"\n  场景 {scenario_name} 汇总结果:")
        print(f"    Average Goodputs:  {scenario_stats['avg_goodputs']['mean']:.4f} ± {scenario_stats['avg_goodputs']['std']:.4f} Mbps")
        print(f"    Fairness Index:    {scenario_stats['fairness_index']['mean']:.4f} ± {scenario_stats['fairness_index']['std']:.4f}")
        print(f"    Collision Rate:    {scenario_stats['collision_rate']['mean']:.4f} ± {scenario_stats['collision_rate']['std']:.4f}")
    
    # 最终汇总表格
    print(f"\n{'='*80}\n                    M值缩放测试最终结果汇总\n{'='*80}")
    print(f"{'M值':<10} {'Goodputs(Mbps)':<20} {'Fairness':<15} {'Collision_Rate':<15}")
    print(f"{'-'*60}")
    for scenario_name, stats in all_results.items():
        goodputs_str = f"{stats['avg_goodputs']['mean']:.3f}±{stats['avg_goodputs']['std']:.3f}"
        fairness_str = f"{stats['fairness_index']['mean']:.3f}±{stats['fairness_index']['std']:.3f}"
        collision_str = f"{stats['collision_rate']['mean']:.3f}±{stats['collision_rate']['std']:.3f}"
        print(f"{scenario_name:<10} {goodputs_str:<20} {fairness_str:<15} {collision_str:<15}")
    print(f"{'='*60}")
    return all_results

@torch.no_grad()
def evaluate_policy_m_adapted(eval_env, ue_actor, bs_actor, U_test, M_test, M_train, v_ucm, U_train=None, history_len=3, episodes=5, horizon=24):
    """M值适配的评估函数"""
    if U_train is None:
        U_train = U_test
        
    ue_actor.eval()
    bs_actor.eval()

    avg_goodputs_list = []
    fairness_index_list = []
    geo_goodputs_list = []
    collision_rate_list = []

    ue_base_obs_dim = 4
    bs_base_obs_dim = M_train + U_train + U_train  # 使用训练时的维度

    for _ in range(episodes):
        obs_pack, _ = eval_env.reset(multi_obj=False)
        history_buf = HistoryBuffer(U_train, M_train, ue_base_obs_dim, bs_base_obs_dim, history_len)  # 使用训练时的维度
        ep_colli, ep_geo = 0, 0
        for t in range(horizon):
            # 预处理obs，适配到训练时的维度
            ue_obs_tensor = preprocess_ue_obs(obs_pack["ue_obs"], M_test, v_ucm+1, U_target=U_train)
            bs_obs_tensor = preprocess_bs_obs_m_adapted(obs_pack["bs_obs"], U_test, M_test, M_train, U_target=U_train)
            
            history_buf.add_obs(ue_obs_tensor, bs_obs_tensor)
            ue_input = history_buf.get_ue_input()
            bs_input = history_buf.get_bs_input().unsqueeze(0)

            (am, a_bmp, ac), _, _, _ = ue_actor.act(ue_input)
            bs_actions, _, _, _ = bs_actor.act(bs_input)
            bs_actions = bs_actions.squeeze(0)

            # 截断动作到实际维度，并处理M维度适配
            am_truncated = am[:U_test]
            ac_truncated = ac[:U_test]
            bs_actions_truncated = bs_actions[:U_test]
            
            # 处理bitmap的M维度适配
            if M_test <= M_train:
                # 测试M小于等于训练M，直接截断
                a_bmp_truncated = a_bmp[:U_test, :M_test]
            else:
                # 测试M大于训练M，需要补零
                a_bmp_base = a_bmp[:U_test, :]  # [U_test, M_train]
                # 补零到M_test维度
                padding = torch.zeros(U_test, M_test - M_train, device=a_bmp.device, dtype=a_bmp.dtype)
                a_bmp_truncated = torch.cat([a_bmp_base, padding], dim=1)  # [U_test, M_test]

            ue_actions = []
            for i in range(U_test):
                bmp = a_bmp_truncated[i].cpu().numpy().astype(np.int32)
                ue_actions.append({
                    'am': int(am_truncated[i].item()),
                    'a_bmp': bmp,
                    'ac': int(ac_truncated[i].item())
                })
            bs_act_list = [int(bs_actions_truncated[i].item()) for i in range(U_test)]

            info = eval_env.step(ue_actions, bs_act_list)
            stats = info["statistics"]
            ep_colli += stats.get("collision_rate", 0.0)
            ep_geo += stats.get("geo_goodputs", 0.0)

            # 为下一步准备动作历史（使用训练时的维度M_train）
            if M_test != M_train or U_test != U_train:
                # 需要适配到训练时的维度
                a_bmp_for_history = torch.zeros(U_train, M_train, device=a_bmp.device, dtype=a_bmp.dtype)
                
                # 复制可用的部分
                copy_U = min(U_test, U_train)
                copy_M = min(M_test, M_train)
                
                if M_test <= M_train:
                    # 从截断后的bitmap复制
                    a_bmp_for_history[:copy_U, :copy_M] = a_bmp_truncated[:copy_U, :copy_M]
                else:
                    # 从原始bitmap复制（只取前M_train维）
                    a_bmp_for_history[:copy_U, :copy_M] = a_bmp[:copy_U, :copy_M]
            else:
                a_bmp_for_history = a_bmp
            
            history_buf.add_actions((am, a_bmp_for_history, ac), bs_actions)

            obs_pack = {"ue_obs": info["ue_obs"], "bs_obs": info["bs_obs"]}
            if info.get("done", False):
                break
                
        s1 = np.sum([np.sum(bitlist) for bitlist in eval_env.bs.Recv.values()])
        final_throughput_mbps = s1 / eval_env.T / eval_env.TTI / 1e6
        avg_goodputs_list.append(final_throughput_mbps)
        fairness_index_list.append(stats.get("sum_fairness_index", 0.0))
        collision_rate_list.append(ep_colli / (horizon + 1))
        geo_goodputs_list.append(ep_geo / (horizon + 1))

    ue_actor.train()
    bs_actor.train()

    def mean(x): return float(np.mean(x)) if len(x) > 0 else 0.0
    return {
        "avg_goodputs": mean(avg_goodputs_list),
        "fairness_index": mean(fairness_index_list),
        "geo_goodputs": mean(geo_goodputs_list),
        "collision_rate": mean(collision_rate_list),
    }

def preprocess_bs_obs_m_adapted(bs_obs, U, M_test, M_train, U_target=None):
    """M值适配的BS观测预处理"""
    c = np.array(bs_obs['c'], dtype=np.int32).copy()  # shape: [M_test]
    
    # 对c进行M维度适配
    if M_test < M_train:
        # 补零到训练时的M维度
        c_adapted = np.zeros(M_train, dtype=np.int32)
        c_adapted[:M_test] = c
    elif M_test > M_train:
        # 截断到训练时的M维度
        c_adapted = c[:M_train]
    else:
        c_adapted = c
    
    # 处理冲突编码
    c_mapped = []
    for ci in c_adapted:
        if ci == -1:
            c_mapped.append(U+2)
        elif ci == 666:
            c_mapped.append(0)
        else:
            c_mapped.append(int(ci)+1)
    c_arr = np.array(c_mapped, dtype=np.float32) / float(U+1)

    g = np.array(bs_obs['g'], dtype=np.float32)
    eta = np.array(bs_obs['eta'], dtype=np.float32)
    
    # 对U维度进行适配
    if U_target is not None:
        if U < U_target:
            g_pad = np.zeros(U_target - U, dtype=np.float32)
            eta_pad = np.zeros(U_target - U, dtype=np.float32)
            g = np.concatenate([g, g_pad])
            eta = np.concatenate([eta, eta_pad])
        elif U > U_target:
            g = g[:U_target]
            eta = eta[:U_target]

    feat = np.concatenate([c_arr, g, eta], axis=0)
    return to_tensor(feat)

def train(load_ckpt_path=""):
    exp_name = "93revised1_nodemo" 
    # Hyperparameters
    U = 5
    M = 8
    exp_name = exp_name +f"<U{U}_M{M}>"
    history_len = 3
    T_steps = 24         # rollout length
    rollouts_per_update = 50
    total_updates = 10000
    TTI = 5e-4
    lr = 1e-4
    clip_eps = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    max_grad_norm = 0.5
    mini_epochs = 4
    batch_size = 8192

    eval_interval = 50     # 新增：评估间隔
    eval_episodes = 5
    eval_horizon = 24

    save_interval = 500
    env = UplinkEnvironment(
        min_ues=U,
        max_ues=U,
        M=M,
        T_steps=24,     
        TTI=TTI,
        buffer_size=1e9,
        L_sdu=[256],
        p_a=[0.1,0.3,0.8],
        tbl_error_rate=0.001,
        cbl_error_rate=0.01,
        scheduling="ai",
        language=False
    )
    eval_env = UplinkEnvironment(
        min_ues=U, max_ues=U, M=M, T_steps=24, TTI=TTI,
        buffer_size=1e9, L_sdu=[256], p_a=[0.1,0.3,0.8],
        tbl_error_rate=0.001, cbl_error_rate=0.01,
        scheduling="ai", language=False
    )

    writer = SummaryWriter(log_dir=f"runs/{exp_name}")

    # Reset and get initial obs
    init_obs, _ = env.reset(multi_obj=False)
    ue_base_obs_dim = 4
    bs_base_obs_dim = M + U + U
    ue_action_dim = (1 + M + 1) * (history_len - 1)
    bs_action_dim = U * (history_len - 1)
    ue_input_dim = ue_base_obs_dim * history_len + ue_action_dim
    bs_input_dim = bs_base_obs_dim * history_len + bs_action_dim

    # Vocab 配置从 env 推断
    v_ucm = env.ues[0].ucm_vocab
    v_dcm = env.bs.dcm_vocab

    # Models
    ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M, ucm_vocab=v_ucm, 
                       history_len=history_len, hidden=(256, 256)).to(device)
    bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U,
                       history_len=history_len, hidden=(256, 256)).to(device)
    critic = CentralCritic(state_dim=bs_input_dim,hidden=(256, 256)).to(device)

    if load_ckpt_path:
        state = torch.load(load_ckpt_path, map_location=device)
        ue_actor.load_state_dict(state["ue_actor"])
        bs_actor.load_state_dict(state["bs_actor"])
        # 如果是完整的RL checkpoint，也加载critic
        if "critic" in state:
            critic.load_state_dict(state["critic"])
        print(f"成功从 {load_ckpt_path} 加载预训练模型。")

    opt_ue = Adam(ue_actor.parameters(), lr=lr)
    opt_bs = Adam(bs_actor.parameters(), lr=lr)
    opt_v  = Adam(critic.parameters(), lr=lr)
    sch_ue, sch_bs, sch_v = make_linear_schedulers(opt_ue, opt_bs, opt_v, total_updates)

    global_step = 0
    for update in range(1, total_updates+1):
        T_total = T_steps * rollouts_per_update
        buf = RolloutBuffer(T_total, U, M, ue_input_dim, bs_input_dim)
        # current_epsilon = max(0.1, 0.7 - (0.7 - 0.1) * (update / 1000))

         # 采样多个完整 rollouts
        t_global = 0
        for r in range(rollouts_per_update):
            obs_pack, _ = env.reset(multi_obj=False)

            # 为每个rollout创建历史缓冲区
            history_buf = HistoryBuffer(U, M, ue_base_obs_dim, bs_base_obs_dim, history_len)

        for t in range(T_steps):
            ue_obs_tensor = preprocess_ue_obs(obs_pack["ue_obs"], M, v_ucm+1, U_target=None)
            bs_obs_tensor = preprocess_bs_obs(obs_pack["bs_obs"], U, M, U_target=None)
            history_buf.add_obs(ue_obs_tensor, bs_obs_tensor)

            # 获取包含历史的输入
            ue_input = history_buf.get_ue_input()  # [U, total_input_dim]
            bs_input = history_buf.get_bs_input().unsqueeze(0)  # [1, total_input_dim]
            
            # 智能体决策
            (am, a_bmp, ac), ue_logp, ue_ent, _ = ue_actor.act(ue_input)
            bs_actions, bs_logp, bs_ent, _ = bs_actor.act(bs_input)
            bs_actions = bs_actions.squeeze(0)

            # 构建环境动作
            ue_actions = []
            for i in range(U):
                bmp = a_bmp[i].cpu().numpy().astype(np.int32)
                ue_actions.append({
                    'am': int(am[i].item()),
                    'a_bmp': bmp,
                    'ac': int(ac[i].item())
                })
            bs_act_list = [int(bs_actions[i].item()) for i in range(U)]

            with torch.no_grad():
                v_t = critic(bs_input).squeeze(0)

            # 环境步进
            info = env.step(ue_actions, bs_act_list)
            rew = float(info["bs_rewards"])
            done_flag = bool(info["done"])

            # 将动作添加到历史缓冲区
            history_buf.add_actions((am, a_bmp, ac), bs_actions)
            # 添加到训练缓冲区
            buf.add_step(
                t=t_global,
                ue_obs=ue_input,
                ue_act=(am, a_bmp, ac),
                ue_logp=ue_logp,
                ue_ent=ue_ent,
                bs_obs=bs_input.squeeze(0),
                bs_act=bs_actions,
                bs_logp=bs_logp,
                bs_ent=bs_ent,
                rew=rew,
                done=done_flag,
                val=v_t
            )

            obs_pack = {"ue_obs": info["ue_obs"], "bs_obs": info["bs_obs"]}
            global_step += 1
            t_global += 1

        # bootstrap value
        with torch.no_grad():
            last_ue_obs = preprocess_ue_obs(obs_pack["ue_obs"], M, v_ucm+1, U_target=None)
            last_bs_obs = preprocess_bs_obs(obs_pack["bs_obs"], U, M, U_target=None)
            history_buf.add_obs(last_ue_obs, last_bs_obs)
            last_bs_input = history_buf.get_bs_input().unsqueeze(0)
            last_val = critic(last_bs_input).item()
        buf.compute_gae(last_val, gamma=0.99, lam=0.95)

        # 展平 batch
        ue_obs_b = buf.ue_obs.view(T_total*U, ue_input_dim)
        ue_am_b  = buf.ue_actions["am"].reshape(T_total*U)
        ue_a_bmp_b = buf.ue_actions["a_bmp"].reshape(T_total*U, M)
        ue_ac_b  = buf.ue_actions["ac"].reshape(T_total*U)
        ue_logp_old = buf.ue_logp.reshape(T_total*U)

        bs_obs_b = buf.bs_obs                        # [T_total, feat]
        bs_act_b = buf.bs_action                     # [T_total, U]
        bs_logp_old = buf.bs_logp                    # [T_total]

        adv_b = (buf.adv - buf.adv.mean()) / (buf.adv.std(unbiased=False) + 1e-8)
        ret_b = buf.ret
        adv_rep_full = adv_b.repeat_interleave(U)    # [T_total*U]

        # 迷你批训练（多 epoch）
        N_bs = bs_obs_b.shape[0]
        N_ue = ue_obs_b.shape[0]
        bs_mb = min(batch_size, N_bs)
        ue_mb = min(batch_size, N_ue)

        for _ in range(mini_epochs):
            # ---- Critic & BS Actor ----
            idx_bs = torch.randperm(N_bs, device=device)
            for s in range(0, N_bs, bs_mb):
                mb = idx_bs[s:s+bs_mb]
                v_pred = critic(bs_obs_b[mb])
                v_loss = 0.5 * (ret_b[mb] - v_pred).pow(2).mean()
                opt_v.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                opt_v.step()

                new_logp_bs, ent_bs = bs_actor.logprob(bs_obs_b[mb], bs_act_b[mb])
                ratio_bs = torch.exp(new_logp_bs - bs_logp_old[mb])
                s1 = ratio_bs * adv_b[mb]
                s2 = torch.clamp(ratio_bs, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b[mb]
                pg_loss_bs = -torch.min(s1, s2).mean()
                ent_loss_bs = -ent_coef * ent_bs.mean()
                loss_bs = pg_loss_bs + ent_loss_bs
                opt_bs.zero_grad()
                loss_bs.backward()
                nn.utils.clip_grad_norm_(bs_actor.parameters(), max_grad_norm)
                opt_bs.step()

            # ---- UE Actor（共享）----
            idx_ue = torch.randperm(N_ue, device=device)
            for s in range(0, N_ue, ue_mb):
                mb = idx_ue[s:s+ue_mb]
                new_logp_ue, ent_ue = ue_actor.logprob(
                    ue_obs_b[mb],
                    (ue_am_b[mb], ue_a_bmp_b[mb], ue_ac_b[mb])
                )
                ratio_ue = torch.exp(new_logp_ue - ue_logp_old[mb])
                surr1 = ratio_ue * adv_rep_full[mb]
                surr2 = torch.clamp(ratio_ue, 1.0 - clip_eps, 1.0 + clip_eps) * adv_rep_full[mb]
                pg_loss_ue = -torch.min(surr1, surr2).mean()
                ent_loss_ue = -ent_coef * ent_ue.mean()
                loss_ue = pg_loss_ue + ent_loss_ue
                opt_ue.zero_grad()
                loss_ue.backward()
                nn.utils.clip_grad_norm_(ue_actor.parameters(), max_grad_norm)
                opt_ue.step()
        sch_ue.step()
        sch_bs.step()
        sch_v.step()
         # ---------- TensorBoard 训练指标 ----------
        writer.add_scalar("train/reward_mean", buf.rew.mean().item(), global_step)
        writer.add_scalar("train/value_loss", v_loss.item(), global_step)
        writer.add_scalar("train/actor_loss_ue", pg_loss_ue.item(), global_step)
        writer.add_scalar("train/actor_loss_bs", pg_loss_bs.item(), global_step)
        writer.add_scalar("train/entropy_ue", ent_ue.mean().item(), global_step)
        writer.add_scalar("train/entropy_bs", ent_bs.mean().item(), global_step)

        if update % 10 == 0:
            print(f"[Update {update}] R_avg={buf.rew.mean().item():.4f} "
                  f"V_loss={v_loss.item():.4f} A_loss(UE)={pg_loss_ue.item():.4f} "
                  f"A_loss(BS)={pg_loss_bs.item():.4f}")
         # ---------- 定期评估 ----------
        if update % eval_interval == 0:
            # 运行评估
            eval_stats = evaluate_policy(
                eval_env, ue_actor, bs_actor, U, M, v_ucm,
                episodes=eval_episodes, horizon=eval_horizon
            )
            print(f"[Eval {update}] "
                  f"avg_goodputs={eval_stats['avg_goodputs']:.4f} "
                  f"fairness={eval_stats['fairness_index']:.4f} "
                  f"geo_goodputs={eval_stats['geo_goodputs']:.4f} "
                  f"coll_rate={eval_stats['collision_rate']:.4f} ")
            # TensorBoard 评估指标
            for k, v in eval_stats.items():
                writer.add_scalar(f"eval/{k}", v, global_step)
            writer.flush()

        if update % save_interval == 0:
            os.makedirs(f"checkpoints/{exp_name}", exist_ok=True)
            torch.save({
                "ue_actor": ue_actor.state_dict(),
                "bs_actor": bs_actor.state_dict(),
                "critic": critic.state_dict(),
                "update": update
            }, f"checkpoints/{exp_name}/mappo_update_{update}.pt")
            print(f"Saved checkpoint at update {update}")
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_only", default=False, help="仅评估模式")
    parser.add_argument("--eval_expert", action="store_true", help="评估专家方法性能")
    parser.add_argument("--expert_type", type=str, default="pf", choices=["pf", "rr"], help="专家方法类型")
    parser.add_argument("--eval_pa_scenarios", action="store_true", help="评估不同PA场景性能")  # 新增
    parser.add_argument("--eval_error_scenarios", action="store_true", help="评估不同错误率场景性能")  # 新增
    parser.add_argument("--eval_user_scaling", action="store_true", help="评估用户数缩放性能")  # 新增
    parser.add_argument("--eval_m_scaling", action="store_true", help="评估M值缩放性能")  # 新增
    parser.add_argument("--mode", type=str, default="rl", choices=["bc", "rl"], help="Training mode: 'bc' for behavioral cloning, 'rl' for reinforcement learning.")
    parser.add_argument("--bc_episodes", type=int, default=1000, help="Number of episodes to collect for BC data.")
    parser.add_argument("--bc_epochs", type=int, default=50, help="Number of epochs to train for BC.")
    # parser.add_argument("--ckpt", type=str, default="/home/zj-xz/data_trx/checkpoints/93revised1_nodemo<U5_M5>/mappo_update_1000.pt", help="checkpoint 路径")
    parser.add_argument("--ckpt", type=str, default="/home/zj-xz/data_trx/checkpoints/93revised1_nodemo<U5_M5>/mappo_update_1500.pt", help="checkpoint 路径")
    # parser.add_argument("--ckpt", type=str, default=None, help="checkpoint 路径")
    parser.add_argument("--episodes", type=int, default=1, help="评估 episode 数")
    parser.add_argument("--horizon", type=int, default=24, help="每个 episode 的步数")
    parser.add_argument("--U_test", type=int, default=None, help="评估时的用户数，如果不指定则与训练时一致")
    parser.add_argument("--U_train", type=int, default=5, help="模型训练时的用户数，默认为5")
    parser.add_argument("--l_sdu", type=int, nargs='+', default=[256], help="SDU大小列表")  # 新增
    parser.add_argument("--num_repeats", type=int, default=3, help="PA场景测试重复次数")  # 新增
    args = parser.parse_args()
    
    if args.eval_pa_scenarios:
        # PA场景测试模式
        print("=== PA场景测试模式 ===")
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"Checkpoint 不存在: {args.ckpt}")
        
        U_train = args.U_train
        U_test = args.U_test if args.U_test is not None else U_train
        
        evaluate_pa_scenarios(
            ckpt_path=args.ckpt,
            U_train=U_train,
            test_u=U_test,
            l_sdu=args.l_sdu,
            episodes_per_scenario=args.episodes,
            horizon=args.horizon,
            num_repeats=args.num_repeats
        )
        return 0
    
    if args.eval_error_scenarios:
        # 错误率场景测试模式
        print("=== 错误率场景测试模式 ===")
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"Checkpoint 不存在: {args.ckpt}")
        
        U_train = args.U_train
        U_test = args.U_test if args.U_test is not None else U_train
        
        evaluate_error_rate_scenarios(
            ckpt_path=args.ckpt,
            U_train=U_train,
            test_u=U_test,
            l_sdu=args.l_sdu,
            episodes_per_scenario=args.episodes,
            horizon=args.horizon,
            num_repeats=args.num_repeats
        )
        return 0
    
    if args.eval_user_scaling:
        # 用户数缩放测试模式
        print("=== 用户数缩放测试模式 ===")
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"Checkpoint 不存在: {args.ckpt}")
        
        U_train = args.U_train
        
        evaluate_user_scaling_scenarios(
            ckpt_path=args.ckpt,
            U_train=U_train,
            l_sdu=args.l_sdu,
            episodes_per_scenario=args.episodes,
            horizon=args.horizon,
            num_repeats=args.num_repeats
        )
        return 0
    
    if args.eval_m_scaling:
        # M值缩放测试模式
        print("=== M值缩放测试模式 ===")
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"Checkpoint 不存在: {args.ckpt}")
        
        U_train = args.U_train
        U_test = args.U_test if args.U_test is not None else U_train
        
        evaluate_m_scaling_scenarios(
            ckpt_path=args.ckpt,
            U_train=U_train,
            test_u=U_test,
            l_sdu=args.l_sdu,
            episodes_per_scenario=args.episodes,
            horizon=args.horizon,
            num_repeats=args.num_repeats
        )
        return 0
    
    if args.eval_expert:
        print(f"=== 评估专家方法: {args.expert_type.upper()} ===")
        evaluate_expert_policy(
            heuristic_type=args.expert_type,
            episodes=args.episodes,
            horizon=args.horizon
        )
        return 0
    if args.eval_only:
        # 评估模式：加载模型并测试
        print("=== 评估模式 ===")
        if not args.ckpt or not os.path.exists(args.ckpt):
            raise FileNotFoundError(f"Checkpoint 不存在: {args.ckpt}")
        
        # 确定用户数
        U_train = args.U_train  # 模型训练时的用户数
        U_test = args.U_test if args.U_test is not None else U_train  # 评估时的用户数
        M = 5
        
        print(f"模型训练时用户数: {U_train}")
        print(f"评估时用户数: {U_test}")
        
        # 构建环境（使用评估时的用户数）
        TTI = 5e-4
        eval_env = UplinkEnvironment(
            min_ues=U_test, max_ues=U_test, M=M, T_steps=24, TTI=TTI,
            buffer_size=1e9, L_sdu=[256], p_a=[0.1,0.3,0.8],
            tbl_error_rate=0.001, cbl_error_rate=0.01,
            scheduling="ai", language=False
        )
        history_len = 3  # 保持和训练时一致
        # 构建模型（与训练时结构一致，使用U_train）
        ue_base_obs_dim = 4
        bs_base_obs_dim = M + U_train + U_train
        ue_action_dim = (1 + M + 1) * (history_len - 1)
        bs_action_dim = U_train * (history_len - 1)
        ue_input_dim = ue_base_obs_dim * history_len + ue_action_dim
        bs_input_dim = bs_base_obs_dim * history_len + bs_action_dim

        # Vocab 配置从 env 推断
        v_ucm = eval_env.ues[0].ucm_vocab
        v_dcm = eval_env.bs.dcm_vocab

        # Models（使用训练时的用户数构建模型）
        ue_actor = UEActor(obs_dim=ue_base_obs_dim, M=M, ucm_vocab=v_ucm, 
                        history_len=history_len, hidden=(256, 256)).to(device)
        bs_actor = BSActor(obs_dim=bs_base_obs_dim, dcm_vocab=v_dcm, U=U_train,
                        history_len=history_len, hidden=(256, 256)).to(device)
        critic = CentralCritic(state_dim=bs_input_dim, hidden=(256, 256)).to(device)



        # 加载 checkpoint
        state = torch.load(args.ckpt, map_location=device)
        ue_actor.load_state_dict(state["ue_actor"])
        bs_actor.load_state_dict(state["bs_actor"])
        # loaded_update = load_models(args.ckpt, ue_actor, bs_actor, critic)
        # print(f"成功加载 checkpoint: {args.ckpt}")
        # print(f"模型来自 update: {loaded_update}")

        # 运行评估
        print(f"开始评估 {args.episodes} 个 episodes...")
        stats = evaluate_policy(
            eval_env, ue_actor, bs_actor, U_test, M, v_ucm, U_train=U_train,
            episodes=args.episodes, horizon=args.horizon
        )
        
        # 打印评估结果
        print("\n" + "="*50)
        print("           评估结果")  
        print("="*50)
        print(f"Average Goodputs:        {stats['avg_goodputs']:.4f} Mbps")
        print(f"Fairness Index:          {stats['fairness_index']:.4f}")
        print(f"Geometric Mean Goodputs: {stats['geo_goodputs']:.4f} Mbps") 
        print(f"Collision Rate:          {stats['collision_rate']:.4f}")
        print("="*50)
        return 0
        
    if args.mode == 'bc':
        print("=== 模式: 模仿学习 (Behavioral Cloning) ===")
        run_behavioral_cloning(num_episodes=args.bc_episodes, num_epochs=args.bc_epochs)
    elif args.mode == 'rl':
        print("=== 模式: 强化学习 (Reinforcement Learning) ===")
        train(load_ckpt_path=args.ckpt) # 传递加载路径
if __name__ == "__main__":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(113)
    torch.manual_seed(42)
    main()