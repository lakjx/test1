import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Bernoulli

def mlp(in_dim, hidden_dims, out_dim, act=nn.ReLU):
    layers = []
    last = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(last, h), act()]
        last = h
    layers += [nn.Linear(last, out_dim)]
    return nn.Sequential(*layers)

class UEActor(nn.Module):
    def __init__(self, obs_dim, M, ucm_vocab, history_len=3, hidden=(128,128)):
        super().__init__()
        self.M = M
        self.ucm_vocab = ucm_vocab
        self.history_len = history_len

        # self.all_bitmaps = self._generate_all_bitmaps(M)
        # self.num_bitmap_actions = len(self.all_bitmaps)

        # 输入维度 = 基础观测 * history_len + 历史动作维度
        # 历史动作维度 = (am(1) + a_bmp(M) + ac(1)) * (history_len - 1)
        action_dim = (1 + M + 1) * (history_len - 1)  # am, a_bmp, ac的历史
        total_input_dim = obs_dim * history_len + action_dim

        self.backbone = mlp(total_input_dim, hidden + (256, 256), 512)
        self.head_am = nn.Linear(512, 2)
        # self.head_bitmap = nn.Linear(512, self.num_bitmap_actions)  # bitmap选择
        self.head_a_bmp = nn.Linear(512, M)
        self.head_ac   = nn.Linear(512, ucm_vocab+1)
    
    def _generate_all_bitmaps(self, M):
        """生成所有可能的bitmap组合"""
        bitmaps = []
        for i in range(2**M):
            bitmap = [(i >> j) & 1 for j in range(M)]
            bitmaps.append(bitmap)
        return bitmaps
    def forward(self, x):
        z = self.backbone(x)
        return {
            "am_logits": self.head_am(z),
            "a_bmp_logits": self.head_a_bmp(z),
            "ac_logits": self.head_ac(z),
        }

    def act(self, x):
        out = self.forward(x)
        d_am = Categorical(logits=out["am_logits"])
        am = d_am.sample()

        # d_bitmap = Categorical(logits=out["bitmap_logits"])
        # bitmap_idx = d_bitmap.sample()

        d_bmp = Bernoulli(logits=out["a_bmp_logits"])
        a_bmp = d_bmp.sample() 

        d_ac = Categorical(logits=out["ac_logits"])
        ac = d_ac.sample()

        # logprob: sum of independent heads
        logp = (
            d_am.log_prob(am) +
            d_bmp.log_prob(a_bmp).sum(-1) +
            d_ac.log_prob(ac)
        )
        ent = (
            d_am.entropy() +
            d_bmp.entropy().sum(dim=-1) +
            d_ac.entropy()
        )

        return (am, a_bmp, ac), logp, ent, out

    def logprob(self, x, actions):
        am, a_bmp, ac = actions
        out = self.forward(x)
        d_am = Categorical(logits=out["am_logits"])
        # d_bitmap = Categorical(logits=out["bitmap_logits"])
        d_bmp = Bernoulli(logits=out["a_bmp_logits"])
        d_ac = Categorical(logits=out["ac_logits"])
        logp = (
            d_am.log_prob(am) +
            d_bmp.log_prob(a_bmp).sum(-1) +
            d_ac.log_prob(ac)
        )
        ent = d_am.entropy() + d_bmp.entropy().sum(dim=-1) + d_ac.entropy()
        return logp, ent
    
    def get_bitmap_from_index(self, bitmap_idx):
        """根据索引获取对应的bitmap"""
        return self.all_bitmaps[bitmap_idx]

class BSActor(nn.Module):
    def __init__(self, obs_dim, dcm_vocab, U, history_len=3, hidden=(128,128)):
        super().__init__()
        self.U = U
        self.dcm_vocab = dcm_vocab
        self.history_len = history_len

        # 输入维度 = 基础观测 * history_len + 历史动作维度
        # 历史动作维度 = U * (history_len-1)
        action_dim = U * (history_len - 1)
        total_input_dim = obs_dim * history_len + action_dim

        self.backbone = mlp(total_input_dim, hidden + (256, 256), 512)
        self.heads = nn.ModuleList([nn.Linear(512, dcm_vocab+1) for _ in range(U)])

    def forward(self, x):
        z = self.backbone(x)
        logits = [head(z) for head in self.heads]  # list of [B, V]
        return logits

    def act(self, x):
        logits_list = self.forward(x)
        dists = [Categorical(logits=logits) for logits in logits_list]
        actions = torch.stack([d.sample() for d in dists], dim=1)  # [B, U]
        logp = torch.stack([d.log_prob(a) for d, a in zip(dists, actions.T)], dim=1).sum(dim=1)  # sum over U
        ent = torch.stack([d.entropy() for d in dists], dim=1).sum(dim=1)
        return actions, logp, ent, logits_list

    def logprob(self, x, actions):
        logits_list = self.forward(x)
        dists = [Categorical(logits=logits) for logits in logits_list]
        logp = torch.stack([d.log_prob(a) for d, a in zip(dists, actions.T)], dim=1).sum(dim=1)
        ent = torch.stack([d.entropy() for d in dists], dim=1).sum(dim=1)
        return logp, ent

class CentralCritic(nn.Module):
    def __init__(self, state_dim, hidden=(256,256)):
        super().__init__()
        self.v = mlp(state_dim, hidden, 1)

    def forward(self, x):
        return self.v(x).squeeze(-1)