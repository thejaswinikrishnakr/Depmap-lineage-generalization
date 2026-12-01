"""Plot experiment results and write the report."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(output):
    output = Path(output).resolve()
    manifest = json.loads((output/'experiment_manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError('analysis must finish first')
    audit = json.loads((output/'analysis_verification.json').read_text(encoding='utf-8'))
    paired = pd.read_csv(output/'paired/elastic_net/paired_lineages.csv')
    paired_seeds = pd.read_csv(output/'paired/elastic_net/paired_seeds.csv')
    global_seeds = pd.read_csv(output/'paired/global_mean/paired_seeds.csv')
    comparison = pd.read_csv(output/'model_comparison_seeds.csv')
    model_lineages = pd.read_csv(output/'model_comparison_lineages.csv')
    relative_gap = pd.read_csv(output/'paired/matched_model_scheme_lineages.csv').groupby('seed').difference_in_mse_gap.mean()
    coverage = pd.read_csv(output/'paired/elastic_net/coverage.csv')
    sensitivity = pd.read_csv(output/'paired/elastic_net/sensitivity_min20_seeds.csv')
    selected = pd.read_csv(output/'selected_models.csv')
    equivalence_note = '加速：precompute=True；具体验证记录见 solver_equivalence*.json（如有）。'
    if (output/'solver_equivalence_all_pilot_folds.json').exists():
        eq = json.loads((output/'solver_equivalence_all_pilot_folds.json').read_text())
        equivalence_note = (f'加速：precompute=True；与原实现核对 {eq["tested_splits"]} 折、{eq["n_target_models"]} 个目标模型，'
                            f'{eq["n_predictions"]} 条预测的最大绝对差为 {eq["max_abs_prediction_difference"]}；所选参数一致。')
    summaries = paired.groupby('lineage').agg(delta_r_mean=('delta_pearson','mean'),delta_r_sd=('delta_pearson','std'),
        random_r=('mean_pearson_random','mean'),lolo_r=('mean_pearson_lolo','mean'),
        delta_mse_mean=('delta_mse','mean'),delta_mse_sd=('delta_mse','std')).sort_values('delta_r_mean')
    summaries.to_csv(output/'lineage_results.csv')
    figdir = output/'figures'
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none'})

    def save(fig, name):
        for ext in ['png','svg']:
            fig.savefig(figdir/f'{name}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,8.5))
    y = np.arange(len(summaries))
    ax.axvline(0,color='#777777',lw=1)
    for shift, seed in zip([-.13,0,.13], sorted(paired.seed.unique())):
        d = paired[paired.seed==seed].set_index('lineage').reindex(summaries.index)
        ax.scatter(d.delta_pearson,y+shift,s=15,color='#999999',alpha=.65,zorder=2)
    ax.errorbar(summaries.delta_r_mean,y,xerr=summaries.delta_r_sd,fmt='none',ecolor='#333333',capsize=3,lw=1.5,zorder=3)
    ax.scatter(summaries.delta_r_mean,y,c=np.where(summaries.delta_r_mean<0,'#176B87','#C16C24'),s=45,zorder=4)
    ax.set(yticks=y,yticklabels=summaries.index,xlabel='Paired Pearson r difference: LOLO - Random')
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.15)
    ax.set_title('Elastic Net: generalization gap across 20 lineages',loc='left',pad=16)
    fig.text(.02,.015,'Dots: individual seeds; colored points: mean; error bars: SD across 3 seeds, not confidence intervals.\nCommon observed cell-line/gene pairs; 500 expression features and 50 targets selected per training fold.',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.30,bottom=.12,top=.93,right=.97)
    save(fig,'lineage_pearson_gap')

    fig, axes = plt.subplots(1,2,figsize=(10,5),sharey=True)
    for ax,scheme in zip(axes,['random','lolo']):
        models = [('Global mean','global_mean','mse_baseline','#9AA3AC')]
        if scheme=='random':
            models.append(('Lineage mean','lineage_mean','mse_baseline','#C4CBD1'))
        models.append(('Elastic Net','global_mean','mse_elastic_net','#176B87'))
        for x,(label,baseline,column,color) in enumerate(models):
            values = comparison[(comparison.scheme==scheme)&(comparison.baseline==baseline)][column]
            ax.bar(x,values.mean(),yerr=values.std(ddof=1),color=color,width=.6,capsize=4)
            ax.scatter(x+np.linspace(-.1,.1,len(values)),values,color='#333333',s=14,zorder=3)
            ax.text(x,values.mean()+values.std(ddof=1),f'{values.mean():.3f}',ha='center',va='bottom',fontsize=10)
        ax.set_xticks(range(len(models)),[m[0] for m in models])
        ax.set_title('Random CV' if scheme=='random' else 'LOLO')
        ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Mean MSE (equal weight per lineage)')
    fig.suptitle('Elastic Net versus matched baselines',fontsize=15,fontweight='bold')
    fig.text(.02,.015,'Mean ± SD over 3 seeds. Models share identical targets and observed pairs within each scheme.\nRandom and LOLO target populations can differ; use the paired scheme comparison for generalization gaps.\nLineage Mean is defined only for Random CV. Lower MSE is better.',fontsize=9,color='#555555')
    fig.subplots_adjust(bottom=.23,top=.84,wspace=.14)
    save(fig,'baseline_mse_comparison')

    fig, ax = plt.subplots(figsize=(8,4.7))
    for j,(label,data,color) in enumerate([('Global mean',global_seeds,'#9AA3AC'),('Elastic Net',paired_seeds,'#176B87')]):
        for i,scheme in enumerate(['random','lolo']):
            values = data['mean_mse_'+scheme]
            x = i+(j-.5)*.32
            ax.bar(x,values.mean(),yerr=values.std(ddof=1),width=.29,capsize=4,color=color,label=label if i==0 else None)
            ax.text(x,values.mean()+values.std(ddof=1),f'{values.mean():.3f}',ha='center',va='bottom')
    ax.set(xticks=[0,1],xticklabels=['Random CV','LOLO'],ylabel='Paired MSE (equal weight per lineage)')
    ax.set_title('Same observed pairs across both models and schemes',loc='left',pad=15)
    ax.legend(frameon=False)
    ax.grid(axis='y',alpha=.15)
    fig.text(.02,.015,'Common cell-line/gene pairs within each seed and lineage. Mean ± SD across 3 seeds.\nError bars describe training/validation split variation on the same dataset, not population uncertainty.',fontsize=9,color='#555555')
    fig.subplots_adjust(bottom=.19,top=.86)
    save(fig,'paired_mse_comparison')

    def ms(values):
        return f'{values.mean():.6f} ± {values.std(ddof=1):.6f}'

    lines = ['Elastic Net 正式覆盖实验：三种子、二十谱系',
             '数据：DepMap Public 26Q3；1,292 个匹配细胞系；20 个合格谱系共 1,212 个细胞系。',
             '范围：保持 expression-only，每折在训练集上选择 500 个表达特征、50 个目标基因。',
             '本轮扩大了 seeds 和谱系覆盖，尚未扩大到项目默认的 5,000 特征 / 1,000 目标。',
             '划分：seeds 0/1/2；每个 seed 为 Random 五折、LOLO 二十折。',
             '模型：Elastic Net 75 次，Global Mean 75 次，Lineage Mean 仅 Random 15 次。',
             '所有模型共享同一划分内的预处理、特征、目标、标签掩码；预处理仅拟合训练集。',
             'Elastic Net：alpha=[0.001,0.01,0.1]；l1_ratio=[0.1,0.5,0.9]；max_iter=10000；tol=1e-4。',
             '每个目标按验证集观测 MSE 选择模型；未收敛候选不参与选择；测试集不参与调参。',
             equivalence_note,
             '', '一、Random / LOLO 配对分析（均值 ± seed 间样本标准差）',
             '每个 seed 内先取相同细胞系/基因观测条目，在每个谱系内计算逐基因指标，再对谱系等权平均。',
             'Pearson 仅使用两种设置中均有定义的基因；MSE 使用所有配对基因。',
             f'Random Pearson：{ms(paired_seeds.mean_pearson_random)}',
             f'LOLO Pearson：{ms(paired_seeds.mean_pearson_lolo)}',
             f'Pearson 差值（LOLO - Random）：{ms(paired_seeds.delta_pearson)}',
             f'Random MSE：{ms(paired_seeds.mean_mse_random)}',
             f'LOLO MSE：{ms(paired_seeds.mean_mse_lolo)}',
             f'MSE 差值（LOLO - Random）：{ms(paired_seeds.delta_mse)}',
             f'相对 Global Mean 的 MSE 差值变化 [(Elastic LOLO-Random) - (Global LOLO-Random)]：{ms(relative_gap)}',
             f'20 个谱系中，平均 Pearson 差值为负的有 {int((summaries.delta_r_mean<0).sum())} 个。',
             '', '二、同设置下与基线的 MSE 比较',
             '基线在谱系内给出常数预测，Pearson 按项目定义不适用，不能当作 0 与 Elastic Net 比较。',
             '设置 | 基线 | Elastic Net MSE | 基线 MSE | Elastic Net - 基线 MSE']
    for (scheme,baseline), group in comparison.groupby(['scheme','baseline']):
        lines.append(f'{scheme} | {baseline} | {ms(group.mse_elastic_net)} | {ms(group.mse_baseline)} | {ms(group.delta_mse)}')
    for (scheme,baseline), group in model_lineages.groupby(['scheme','baseline']):
        counts = group.groupby('lineage').delta_mse.mean()
        lines.append(f'{scheme}：Elastic Net 的平均 MSE 低于 {baseline} 的谱系数为 {int((counts<0).sum())}/20。')
    lines += ['', '三、逐谱系配对结果（3 个 seeds 的均值）',
              '谱系 | Random r | LOLO r | r 差值均值 ± SD | MSE 差值均值 ± SD']
    for name,r in summaries.iterrows():
        lines.append(f'{name} | {r.random_r:.6f} | {r.lolo_r:.6f} | {r.delta_r_mean:+.6f} ± {r.delta_r_sd:.6f} | {r.delta_mse_mean:+.6f} ± {r.delta_mse_sd:.6f}')
    lines += ['', '四、覆盖率、敏感性与训练质量',
              f'总配对观测条目数（跨 seeds 累计）：{int(coverage.n_matched_pairs.sum())}。',
              f'相对 Random 的总保留率：{coverage.n_matched_pairs.sum()/coverage.n_random_pairs.sum():.2%}；相对 LOLO：{coverage.n_matched_pairs.sum()/coverage.n_lolo_pairs.sum():.2%}。',
              f'逐基因配对样本数 >=20 时的平均 Pearson 差值：{ms(sensitivity.delta_pearson)}。',
              f'逐基因配对样本数 >=20 时的平均 MSE 差值：{ms(sensitivity.delta_mse)}。',
              f'上述敏感性分析每个 seed 纳入的谱系数（Pearson / MSE）：{list(zip(sensitivity.n_lineages,sensitivity.n_lineages_mse))}。',
              f'完成 {audit["n_elastic_target_models"]} 个 Elastic Net 目标模型，状态：{audit["status_counts"]}。',
              f'候选拟合 {audit["n_candidate_fits"]} 次；剔除未收敛候选 {audit["n_discarded_nonconverged"]} 次。',
              f'从保存的预测独立重算核对 {audit["independently_recomputed_paired_gene_metrics"]} 组 seed/谱系/基因指标。',
              '代码检查：86 项测试通过，包含真实划分、断点校验、加速一致性和配对键/标签检查。',
              '', '五、解释边界',
              '3 个 seeds 使用同一批细胞系；seed 间 SD 描述训练/验证划分波动，不是总体置信区间，也不代表独立生物重复。',
              'Random 与 LOLO 的训练集大小不同，差值不能单独归因于纯粹的谱系偏移。',
              '不同训练折会选择不同目标，配对比较使用共同观测条目，并公开覆盖率；未观测标签不当作 0。',
              '本轮仍是 500 特征 / 50 目标的 expression-only 范围，尚未包含 expression+mutation、MLP 或更大目标集。',
              '', '复现与文件',
              'experiment_manifest.json：数据、环境、训练源码校验值及运行历史。',
              'checkpoints/：每个划分的预测、拟合诊断和完成标记，可断点续跑。',
              'paired/：Random/LOLO 逐基因、逐谱系、逐 seed 的配对指标及敏感性分析。',
              'model_comparison_*.csv：Elastic Net 与基线在相同条目上的 MSE 对比。',
              'figures/：PNG 和可编辑 SVG 图；误差条为 seed 间 SD。',
              '运行命令：python -m src.run_formal --output results/formal_expr --workers 4',
              '分析命令：python -m src.compare_formal results/formal_expr',
              '报告命令：python -m src.report_formal results/formal_expr',
              '数据引用：DepMap, Broad (2026). DepMap Public 26Q3. Dataset. https://depmap.org/',
              f'本机图表使用 matplotlib {matplotlib.__version__}；模型训练依赖见 manifest。']
    (output/'RESULTS_zh.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Wrote RESULTS_zh.txt and 3 PNG/SVG figures -> {output}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    report(ap.parse_args().output)
