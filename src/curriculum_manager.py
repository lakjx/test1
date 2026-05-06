"""
课程学习管理器 - 为LLM强化学习提供渐进式训练复杂度
"""
import numpy as np

class CurriculumManager:
    def __init__(self, total_episodes):
        self.total_episodes = total_episodes
        self.current_episode = 0
        
        # 定义课程阶段 - 简化版本
        self.stages = {
            'stage1': {  # 阶段1: UE完全遵守BS指令 (0-25%)
                'episode_range': (0, 0.25),
                'ue_range': (5, 5),           # 3-5个UE
                'is_pretrain_phase': False,    # UE遵守BS指令
                'learning_rate_multiplier': 1.0
            },
            'stage2': {  # 阶段2: 固定3个UE，UE自主决策 (25-50%)
                'episode_range': (0.25, 0.5),
                'ue_range': (5, 5),           # 固定3个UE
                'is_pretrain_phase': False,   # UE开始自主决策
                'learning_rate_multiplier': 1
            },
            'stage3': {  # 阶段3: 3-4个UE (50-75%)
                'episode_range': (0.5, 0.75),
                'ue_range': (5, 5),           # 3-4个UE
                'is_pretrain_phase': False,
                'learning_rate_multiplier': 1
            },
            'stage4': {  # 阶段4: 3-5个UE (75-100%)
                'episode_range': (0.75, 1.0),
                'ue_range': (5, 5),           # 3-5个UE
                'is_pretrain_phase': False,
                'learning_rate_multiplier': 1
            }
        }
    
    def get_current_stage(self, episode):
        """获取当前训练阶段"""
        self.current_episode = episode
        progress = episode / self.total_episodes
        
        for stage_name, stage_config in self.stages.items():
            start, end = stage_config['episode_range']
            if start <= progress < end:
                return stage_name, stage_config
        
        # 默认返回最后阶段
        return 'stage4', self.stages['stage4']
    
    def adjust_environment_complexity(self, env, stage_config):
        """根据课程阶段调整环境复杂度"""
        # 调整UE数量范围
        env.min_ues, env.max_ues = stage_config['ue_range']
        return env
    
    def get_stage_specific_params(self, stage_config):
        """获取阶段特定的训练参数"""
        params = {}
        
        # 学习率调整
        params['learning_rate_multiplier'] = stage_config['learning_rate_multiplier']
        
        # 是否为预训练阶段（UE遵守BS指令）
        params['is_pretrain_phase'] = stage_config['is_pretrain_phase']
        
        return params
    
    def get_is_pretrain_phase(self, stage_config):
        """判断是否为预训练阶段（UE遵守BS指令）"""
        return stage_config['is_pretrain_phase']
