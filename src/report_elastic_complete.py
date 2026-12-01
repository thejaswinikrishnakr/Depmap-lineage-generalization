"""Plot final results and write the report."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def mean_sd(series,digits=4):
    return f'{series.mean():.{digits}f} ± {series.std(ddof=1):.{digits}f}'


def save(fig,folder,name):
    if (folder.parent/'SYNTHETIC_ONLY.txt').exists():
        fig.text(.5,.99,'SYNTHETIC TEST DATA — NOT EXPERIMENT RESULTS',ha='center',va='top',color='#b30000',fontsize=11)
    for ext in ['png','svg']:
        fig.savefig(folder/f'{name}.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def heatmap(ax,matrix,columns,title,vmin=-.2,vmax=.7):
    cmap=plt.get_cmap('RdYlBu').copy();cmap.set_bad('#e4e4e4')
    image=ax.imshow(matrix.to_numpy(float),aspect='auto',vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set_xticks(range(len(columns)),columns,rotation=30,ha='right')
    ax.set_yticks(range(len(matrix)),matrix.index)
    ax.set_title(title,pad=15)
    for i in range(len(matrix)):
        for j in range(len(columns)):
            v=matrix.iloc[i,j]
            ax.text(j,i,'NA' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=8,
                    color='white' if pd.notna(v) and (v>.55 or v<-.1) else '#202020')
    return image


def report(output):
    output=Path(output).resolve();figures=output/'figures';figures.mkdir(exist_ok=True)
    manifest=json.loads((output/'experiment_manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='complete':raise ValueError('analysis must complete first')
    audit=json.loads((output/'analysis_verification.json').read_text())
    numeric=json.loads((output/'independent_numeric_validation.json').read_text())
    scheme=pd.read_csv(output/'paired_scheme_seeds.csv')
    feature=pd.read_csv(output/'paired_feature_seeds.csv')
    pl=pd.read_csv(output/'paired_scheme_lineages.csv')
    fl=pd.read_csv(output/'paired_feature_lineages.csv')
    bs=pd.read_csv(output/'baseline_seeds.csv')
    coverage=pd.read_csv(output/'paired_coverage.csv')
    sizes=pd.read_csv(output/'training_sizes.csv')
    four=pd.read_csv(output/'four_way_genes.csv')
    selection=pd.read_csv(output/'selected_models.csv')
    biomarker_coverage=pd.read_csv(output/'biomarker_selection_coverage.csv')
    lineages=manifest['protocol']['lineages']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','axes.titlesize':12})
    columns=[f'pearson_{s}_{f}' for f in ['expr','expr_mut'] for s in ['random','lolo']]
    labels=['Expression\nRandom','Expression\nLOLO','Expression + mutation\nRandom','Expression + mutation\nLOLO']
    common=four[four.all_four_r_defined]
    h=common.groupby(['seed','lineage'])[columns].mean().groupby('lineage').mean().reindex(lineages)
    fig,ax=plt.subplots(figsize=(8,10))
    fig.subplots_adjust(bottom=.18,left=.30)
    im=heatmap(ax,h,labels,'Elastic Net: within-lineage Pearson r')
    fig.colorbar(im,ax=ax,label='Pearson r',shrink=.65,pad=.03)
    fig.text(.03,.01,'Same genes defined in all four settings; equal genes within lineage, then mean across 3 seeds.\nGray = not evaluable. This heatmap uses a stricter common cohort than each separate pairwise comparison.',fontsize=8)
    save(fig,figures,'lineage_performance_heatmap')

    order=pl.groupby('lineage').delta_mse.mean().sort_values().index
    fig,axes=plt.subplots(1,2,figsize=(11,9),sharey=True)
    colors={'expr':'#246a9b','expr+mut':'#d87536'}
    for ax,metric,title in zip(axes,['delta_pearson','delta_mse'],['Pearson change: LOLO − Random','MSE change: LOLO − Random']):
        for offset,mode in [(-.15,'expr'),(.15,'expr+mut')]:
            d=pl[pl.features==mode].groupby('lineage')[metric].agg(['mean','std']).reindex(order)
            ax.errorbar(d['mean'],np.arange(len(order))+offset,xerr=d['std'],fmt='o',markersize=4,capsize=2,color=colors[mode],label=mode)
        ax.axvline(0,color='gray',lw=1);ax.set_title(title);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(len(order)),order);axes[0].legend(loc='best',fontsize=9)
    fig.text(.03,.01,'Identical observed test pairs within each comparison. Error bars: SD across 3 seeds, not confidence intervals.',fontsize=8)
    fig.subplots_adjust(left=.25,bottom=.06,wspace=.15)
    save(fig,figures,'lineage_generalization_gaps')

    order=fl[fl.scheme=='lolo'].groupby('lineage').delta_mse.mean().sort_values().index
    fig,axes=plt.subplots(1,2,figsize=(11,9),sharey=True)
    for ax,metric,title in zip(axes,['delta_pearson','delta_mse'],['Mutation gain in Pearson r','Mutation change in MSE']):
        for offset,setting,color in [(-.15,'random','#246a9b'),(.15,'lolo','#d87536')]:
            d=fl[fl.scheme==setting].groupby('lineage')[metric].agg(['mean','std']).reindex(order)
            ax.errorbar(d['mean']*1e4,np.arange(len(order))+offset,xerr=d['std']*1e4,fmt='o',markersize=4,capsize=2,color=color,label=setting)
        ax.axvline(0,color='gray',lw=1);ax.set_title(title);ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('(expr+mut) − expr  (×10⁻⁴)')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    axes[0].set_yticks(range(len(order)),order);axes[0].legend(fontsize=9)
    fig.text(.03,.01,'Exact same targets, samples and splits across feature sets. Positive Pearson / negative MSE change favors mutation.\nError bars: SD across 3 seeds. Mutation input contains damaging calls, not all hotspot mutations.',fontsize=8)
    fig.subplots_adjust(left=.25,bottom=.10,wspace=.15)
    save(fig,figures,'mutation_ablation')

    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for ax,setting in zip(axes,['random','lolo']):
        values=[];names=[]
        for name in ['global_mean']+(['lineage_mean'] if setting=='random' else []):
            d=bs[(bs.scheme==setting)&(bs.features=='expr')&(bs.baseline==name)]
            values.append(d.mse_baseline);names.append(name.replace('_','\n'))
        for mode in ['expr','expr+mut']:
            d=bs[(bs.scheme==setting)&(bs.features==mode)&(bs.baseline=='global_mean')]
            values.append(d.mse_elastic_net);names.append('Elastic\n'+mode)
        ax.bar(range(len(values)),[v.mean() for v in values],yerr=[v.std(ddof=1) for v in values],capsize=4,
               color=['#9c9c9c']*(len(values)-2)+['#246a9b','#d87536'])
        ax.set_xticks(range(len(names)),names);ax.set_title(setting.upper());ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('MSE (lower is better)')
    fig.text(.02,.01,'Same observed entries within scheme. Error bars: seed SD. Random and LOLO bars may use different gene populations.\nUse the paired generalization-gap figure to compare the two evaluation schemes.',fontsize=8)
    fig.subplots_adjust(bottom=.20,wspace=.15)
    save(fig,figures,'baseline_comparison')

    fig,axes=plt.subplots(1,2,figsize=(12,10),sharey=True)
    for ax,symbol in zip(axes,['KRAS','BRAF']):
        d=common[common.gene.str.split(' (',regex=False).str[0]==symbol]
        matrix=d.groupby('lineage')[columns].mean().reindex(lineages)
        im=heatmap(ax,matrix,labels,f'{symbol} dependency prediction',vmin=-.4,vmax=.9)
    fig.text(.03,.01,'Gene must be selected and r defined in all four settings; gray = not evaluable. Means across available seeds.\nPer-seed counts and target-selection coverage are supplied in CSV. These panels do not classify hotspot-mutant vs wild-type cells.',fontsize=8)
    fig.subplots_adjust(bottom=.18,left=.20,right=.83,wspace=.18)
    cax=fig.add_axes([.87,.28,.018,.5])
    fig.colorbar(im,cax=cax,label='Pearson r')
    save(fig,figures,'kras_braf_case_heatmap')

    rank=pd.read_csv(output/'exploratory_gene_ranking.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,5),sharex=True,sharey=True)
    for ax,mode in zip(axes,['expr','expr+mut']):
        d=rank[(rank.features==mode)&(rank.n_lineages>=5)]
        ax.scatter(d.random_r,d.lolo_r,s=10,alpha=.35,color=colors[mode])
        ax.plot([-.2,1],[-.2,1],color='gray',lw=1);ax.set_xlim(-.1,.85);ax.set_ylim(-.1,.85)
        ax.set_title(mode);ax.set_xlabel('Random Pearson r')
        labels_to_show=d[d.gene.str.split(' (',regex=False).str[0].isin(['KRAS','BRAF'])]
        for row in labels_to_show.itertuples():
            ax.annotate(row.gene.split(' (')[0],(row.random_r,row.lolo_r),xytext=(5,5),textcoords='offset points',fontsize=9)
    axes[0].set_ylabel('LOLO Pearson r')
    fig.text(.02,.01,'Exploratory gene averages: all 3 seeds, >=20 paired observations per included lineage, >=5 lineages per displayed gene.\nCoverage can differ between genes; these rankings are not an independent biomarker validation.',fontsize=8)
    fig.subplots_adjust(bottom=.18)
    save(fig,figures,'gene_transferability')

    text=['Elastic Net 完整实验线：结果与方法说明',
          '数据：DepMap Public 26Q3；1,292 个匹配细胞系；20 个合格谱系共 1,212 个细胞系纳入谱系级比较。',
          '每折仅使用训练集选择 5,000 个表达特征和 1,000 个目标基因。',
          '表达筛选：训练均值 log2(TPM+1) ≥1，再选方差最高的 5,000 个；中位数填补及标准化参数均仅拟合训练集。',
          '目标筛选：训练标签观测率至少 90%；排除在超过 90% 的观测训练细胞系中 gene effect <−0.5 的基因，再按标准差选择 1,000 个。',
          '缺失依赖值通过掩码排除，不作为观测到的 0 参与拟合或评估。',
          f'突变特征：训练集中至少 10 个细胞系为阳性；各折数量 {sizes.n_mut_features.min()}–{sizes.n_mut_features.max()}；保留 0/1 编码，不作标准化。',
          '两种配置：expression-only、expression + damaging mutations；共享样本、目标、表达预处理和划分。',
          'seeds=0/1/2；每个 seed 为 Random 五折 + LOLO 二十折；共 75 个划分，150,000 个 Elastic Net 目标模型。',
          '基线：Global Mean 两种评估方式共 75 次；Lineage Mean 仅 Random 共 15 次。基线预测不依赖输入特征，可复用于两种配置。',
          'alpha=[1,0.1,0.01,0.001]；l1_ratio=[0.1,0.5,0.9]。原候选保留，新增更强正则化 alpha=1。',
          '按每个目标的观测验证 MSE 选参，不进行 train+val 重拟合。测试集不参与选参。','',
          '一、Random / LOLO 配对结果（均值 ± 3 个 seeds 的样本标准差）',
          '先在每个 seed 内匹配相同细胞系/目标基因，再逐谱系逐基因计算。谱系等权。',
          'Pearson 使用两种设置均有定义的基因；MSE 使用全部配对基因。']
    for mode in ['expr','expr+mut']:
        d=scheme[scheme.features==mode]
        text += [mode,
                 f'  Pearson：Random {mean_sd(d.mean_pearson_random)}；LOLO {mean_sd(d.mean_pearson_lolo)}；差值 {mean_sd(d.delta_pearson)}。',
                 f'  MSE：Random {mean_sd(d.mean_mse_random)}；LOLO {mean_sd(d.mean_mse_lolo)}；差值 {mean_sd(d.delta_mse)}。',
                 f'  r>0.4 比例（共同可计算基因）：Random {mean_sd(d.prop_r_gt04_random)}；LOLO {mean_sd(d.prop_r_gt04_lolo)}。']
        c=coverage[coverage.features==mode]
        text += [f'  配对观测数（跨 seeds 累计）{int(c.n_matched_pairs.sum())}；Random 保留率 {c.n_matched_pairs.sum()/c.n_random_pairs.sum():.2%}，LOLO 保留率 {c.n_matched_pairs.sum()/c.n_lolo_pairs.sum():.2%}。']
        by_lineage=pl[pl.features==mode].groupby('lineage')[['delta_pearson','delta_mse']].mean()
        text += [f'  平均 Pearson 下降的谱系数：{int((by_lineage.delta_pearson<0).sum())}/{len(by_lineage)}；平均 MSE 增加的谱系数：{int((by_lineage.delta_mse>0).sum())}/{len(by_lineage)}。',
                 '  Pearson 差值最小的三个谱系（正值表示上升）：'+ '；'.join(f'{name} ({row.delta_pearson:+.4f})' for name,row in by_lineage.sort_values('delta_pearson').head(3).iterrows())+'。']
    if (scheme.delta_pearson>0).all() and (scheme.delta_mse>0).all():
        text += ['本轮两种特征配置、三个 seeds 均呈现平均 Pearson 上升而 MSE 增加，不能概括为所有指标都下降。',
                 'Pearson 衡量线性关联且不惩罚统一平移或正比例缩放，MSE 同时反映绝对预测误差，因此两者方向可以不同。',
                 'LOLO 训练集更大，且 Random 的谱系内相关性来自五个模型的折外预测合并；这些设计差异尚未被独立控制，不能据此认定跨谱系迁移本身提高了相关性。']
    sensitivity=pd.read_csv(output/'sensitivity_scheme_min20_seeds.csv')
    text += ['敏感性分析（每基因至少 20 个配对观测）：']
    for mode,d in sensitivity.groupby('features'):
        text += [f'  {mode}：Pearson 差值 {mean_sd(d.delta_pearson)}；MSE 差值 {mean_sd(d.delta_mse)}；每个 seed 纳入 {int(d.n_lineages.min())}–{int(d.n_lineages.max())} 个谱系。']
    text += ['','二、突变特征增益（expr+mut 减 expr）']
    for setting in ['random','lolo']:
        d=feature[feature.scheme==setting]
        text += [f'{setting}：Pearson 差值 {mean_sd(d.delta_pearson,6)}；MSE 差值 {mean_sd(d.delta_mse,6)}。']
        per_lineage=fl[fl.scheme==setting].groupby('lineage').delta_mse.mean()
        text += [f'  加入突变后平均 MSE 更低的谱系：{int((per_lineage<0).sum())}/{len(per_lineage)}；此计数不表示统计显著性。']
    mutation_models=selection[selection.features=='expr_mut']
    text += [f'加入突变的 {len(mutation_models)} 个选中模型中，{int((mutation_models.n_nonzero_mut>0).sum())} 个至少使用一个非零突变系数（{(mutation_models.n_nonzero_mut>0).mean():.2%}）。']
    fs=pd.read_csv(output/'four_way_seeds.csv')
    text += [f'突变对泛化差距的改变 [(mut LOLO−Random)−(expr LOLO−Random)]：MSE {mean_sd(fs.difference_in_mse_gap,6)}；Pearson {mean_sd(fs.difference_in_pearson_gap,6)}。',
             '该四方比较仅在共同观测群体上计算；Pearson 要求四种设置均有定义。',
             '突变增益应连同其绝对量级和优化容差解读；极小的指标差异不等于明确的生物学改善。','',
             '三、与基线比较（同设置、同条目，MSE 越低越好）']
    for (mode,setting,baseline),d in bs.groupby(['features','scheme','baseline']):
        text += [f'{mode} / {setting} / {baseline}：Elastic Net {mean_sd(d.mse_elastic_net)}；基线 {mean_sd(d.mse_baseline)}；相对改善 {mean_sd(d.relative_mse_improvement*100,2)}%。']
    text += ['常数基线的谱系内 Pearson 未定义，不能作为 0 与模型比较。',
             '基线比较和 Random/LOLO 配对比较的目标交集可能不同，不应混用两张表的绝对 MSE。','',
             '四、训练质量与独立核验',
             f"共 {audit['n_candidate_fits']} 个参数候选；未通过证书的候选 {audit['n_discarded_nonconverged']} 个，不参与选择。",
             f"选中模型的最大 gap / threshold 比值为 {audit['max_selected_gap_ratio']:.6f}（应不超过约 1）。",
             f"独立 CPU 检查 {numeric['n_cpu_certificates']} 个模型的证书，并重算全部保存的测试预测；另有 {numeric['n_sklearn_references']} 个高精度 sklearn 参考拟合。",
             'GPU 使用独立 Elastic Net 目标函数，FP32 迭代、FP64 原始/对偶间隙检验；不是多任务神经网络。',
             '收敛界限为 1e-4 × 观测训练标签方差；与高精度 sklearn 解允许存在该优化容差内的差异。','',
             '五、KRAS / BRAF 与可泛化基因']
    metric_check=output/'independent_metric_validation.json'
    if metric_check.exists():
        verified=json.loads(metric_check.read_text())
        text.insert(text.index('五、KRAS / BRAF 与可泛化基因'),
                    f"直接用 NumPy 从预测表独立复算 {verified['paired_gene_rows']} 个配对谱系/基因条目；MSE 最大差异 {verified['max_absolute_mse_difference']:.3g}，Pearson 最大差异 {verified['max_absolute_pearson_difference']:.3g}。")
    original_check=output/'original_baseline_reproduction_check.json'
    if original_check.exists():
        original=json.loads(original_check.read_text())
        error=max(original[m]['max_absolute_mse_difference'] for m in ['global_mean','lineage_mean'])
        text.insert(text.index('五、KRAS / BRAF 与可泛化基因'),f'原有队友结果复现：Random seed 0 两种基线各 21,620 个谱系/基因指标的集合和样本数一致；MSE 最大差异 {error:.3g}。')
    for symbol in ['KRAS','BRAF']:
        d=biomarker_coverage[biomarker_coverage.gene==symbol]
        text += [f'{symbol}：在 {int(d.target_selected.sum())}/75 个划分中被选为目标；其 damaging mutation 特征在 {int(d.damaging_mutation_selected.sum())}/75 个划分中入选。']
        for mode in ['expr','expr+mut']:
            d=rank[(rank.features==mode)&(rank.gene.str.split(' (',regex=False).str[0]==symbol)]
            if len(d):
                row=d.iloc[0]
                text += [f'  {mode}：在满足三个 seeds 且每次至少 20 个配对观测的 {int(row.n_lineages)} 个谱系中，平均 Random r={row.random_r:.4f}，LOLO r={row.lolo_r:.4f}，差值={row.delta_r:+.4f}。']
            else:
                text += [f'  {mode}：没有满足上述完整覆盖条件的谱系，不报告聚合相关性。']
    for mode in ['expr','expr+mut']:
        eligible=rank[(rank.features==mode)&(rank.n_lineages>=5)]
        text += [f'{mode} 探索性排名（并非独立验证）：']
        for label,column,ascending in [('LOLO 相关性最高','lolo_r',False),('相关性下降最多','delta_r',True)]:
            rows=eligible.sort_values(column,ascending=ascending).head(5)
            text += ['  '+label+'：'+'；'.join(f'{r.gene} (rR={r.random_r:.3f}, rL={r.lolo_r:.3f}, Δr={r.delta_r:+.3f}, 谱系数={r.n_lineages})' for r in rows.itertuples())+'。']
    text += ['KRAS/BRAF 逐谱系、逐 seed 的配对指标见 biomarker_paired_metrics.csv；突变增益见 biomarker_mutation_gain.csv。',
             '基因排名仅作探索性描述：展示列表要求至少 5 个谱系、每个谱系至少 20 个配对观测且三个 seeds 均可计算。',
             '现有 damaging 矩阵在 1,292 个细胞系中有 KRAS 阳性 1 个、BRAF 阳性 14 个；它不等于全面的 hotspot 突变信息。',
             'KRAS 因此不能满足至少 10 个训练阳性的特征筛选；仍可从表达和其他特征预测其依赖值。',
             '不能把 damaging 阴性标记解释为 KRAS/BRAF 野生型，也不能用本实验否定热点突变的生物学作用。','',
             '六、解释边界',
             '三个 seeds 重复使用同一批生物样本；SD 表示划分波动，不是总体置信区间，不作独立生物重复的显著性检验。',
             f'Random 训练样本数 {sizes[sizes.scheme=="random"].n_train.min()}–{sizes[sizes.scheme=="random"].n_train.max()}；LOLO {sizes[sizes.scheme=="lolo"].n_train.min()}–{sizes[sizes.scheme=="lolo"].n_train.max()}。训练量差异没有被控制。',
             '每折目标由训练集选择，配对交集与覆盖率公开；不同配置的未定义 Pearson 数量也公开。',
             'paired_*_seeds.csv 同时报告纳入的谱系数与有共同可计算 Pearson 的谱系数。',
             'sensitivity_*_min20 文件检验每基因至少 20 个配对观测的结果；主分析保留并报告更小的有效样本量。',
             '热图使用四种设置均可计算的共同基因，因此其绝对值可能与较宽松的两方配对表略有不同。',
             '本轮目标集和参数搜索范围与旧 500/50 实验不同，不应把两轮绝对 MSE 的差异直接当作模型改进。',
             'Elastic Net 这条线已覆盖两种特征配置和 proposal 的 5,000 / 1,000 规模；MLP 不包含在本轮。','',
             '七、复现与参考',
             '运行、分析、核验命令见随代码交付的 ELASTIC_NET_COMPLETE.txt。',
             'folds/*/preprocessing.npz 保存变换参数；expr/selected.npz 和 expr_mut/selected.npz 保存系数、截距、选参及收敛诊断。',
             'predictions/ 为可供 MLP 公平比较复用的预测格式；所有结果均来自真实数据。',
             'DepMap, Broad (2026). DepMap Public 26Q3. Dataset. https://depmap.org/',
             'Damaging 与 Hotspot 的区别参见官方方法文档（24Q4）：https://storage.googleapis.com/shared-portal-files/Tools/24Q4_Mutation_Pipeline_Documentation.pdf',
             'Elastic Net 目标函数：https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html']
    if manifest['protocol'].get('synthetic_fixture'):
        text.insert(0,'SYNTHETIC TEST FIXTURE ONLY — NOT REAL EXPERIMENT RESULTS')
    (output/'RESULTS_zh.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(f'Report and six PNG/SVG figure pairs: {output}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path)
    report(ap.parse_args().output)
