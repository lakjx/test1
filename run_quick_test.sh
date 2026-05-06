#!/bin/bash
# 快速测试脚本 - 50个episodes验证修复是否生效

cd /home/zj-xz/data_trx

echo "=========================================="
echo "快速测试 - 50 episodes"
echo "=========================================="
echo ""
echo "关键修复:"
echo "  ✓ 奖励归一化 (reward/50)"
echo "  ✓ Returns标准化"
echo "  ✓ Value loss修复 (应该<1.0)"
echo "  ✓ old_log_probs device修复"
echo "  ✓ Temperature降到1.0"
echo "  ✓ Entropy coef提升到0.15"
echo "  ✓ Actor LR提升到1e-4"
echo "  ✓ 使用gpt2模型"
echo ""
echo "预期结果 (50 episodes):"
echo "  - Value loss保持在0.1-1.0"
echo "  - UE0分配比例开始有上升趋势"
echo "  - Entropy保持在-0.3到-0.1之间"
echo ""

conda run -n mac python src/train.py \
    --num_episodes 50 \
    --min_episodes_for_update 10 \
    --exp_name "quick_test_50ep" \
    --save_interval 50 \
    --log_interval 1 \
    --eval_interval 50

echo ""
echo "=========================================="
echo "快速测试完成！"
echo "=========================================="
echo ""
echo "检查要点:"
echo "  1. 最后10个episodes的reward是否比前10个高"
echo "  2. UE0的total_rbg是否有增加趋势"
echo "  3. Value loss是否稳定在1.0以下"
echo ""
echo "如果以上都OK，运行: ./run_training_1000ep.sh"
echo ""
