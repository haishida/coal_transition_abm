"""Publication candidate figures using the saved statistical definitions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import HERE, CONDITIONS

COLORS = dict(zip('ABCDEFG', ('#36414e', '#5b8cbb', '#3674a0', '#146965',
                               '#a14832', '#777777', '#9b6b20')))


def save(fig, name):
    path = HERE / 'figures'
    path.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(path / f'{name}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def panel(nrows=1):
    return plt.subplots(nrows, 3, figsize=(11.2, 3.1*nrows), squeeze=False, layout='constrained')


def ci_bars(ax, data, labels, scale=1):
    for i, (_, r) in enumerate(data.iterrows()):
        if np.isfinite(r['mean']):
            err = [[scale*(r['mean']-r.ci_low)], [scale*(r.ci_high-r['mean'])]]
            ax.errorbar(i, scale*r['mean'], yerr=err, fmt='o', color='#146965', capsize=3)
    ax.set_xticks(range(len(labels)), labels)
    ax.grid(axis='y', alpha=.2)


def make_figures(frame, groups, contrasts, series, timing, raw, no_coal, interaction, targets):
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 9, 'pdf.fonttype': 42})
    fig, axes = panel()
    for ax, c in zip(axes[0], CONDITIONS):
        sub = groups.query("condition == @c and metric == 'share' and group in ['A','B','C','D','E']")
        ci_bars(ax, sub, ['0', '1', '4', '8', '16'], 100)
        ax.set(title=c, xlabel='Residents assigned coal preference', ylim=(-3, 103))
    axes[0, 0].set_ylabel('Late-window coal share (%)')
    save(fig, '01_late_coal_share')

    fig, axes = panel()
    for ax, c in zip(axes[0], CONDITIONS):
        sub = contrasts.query("condition == @c and metric == 'share'")
        ci_bars(ax, sub, sub.contrast)
        ax.axhline(0, linewidth=.8, color='#555555')
        ax.set(title=c, xlabel='Paired contrast')
    axes[0, 0].set_ylabel('Coal share difference (pp)')
    save(fig, '02_paired_coal_share')

    fig, axes = panel(2)
    for col, c in enumerate(CONDITIONS):
        for row, (metric, label, scale) in enumerate((('share', 'Activity coal share (%)', 100),
                                                     ('coal', 'Coal procured per update', 1))):
            ax = axes[row, col]
            for g, color in COLORS.items():
                v = series.query('condition == @c and group == @g and Step >= 30')
                mean = v[metric+'_mean'] * scale
                sd = v[metric+'_std'] * scale
                ax.plot(v.Step, mean, label=g, color=color, linewidth=.9,
                        linestyle='--' if g in 'FG' else '-')
                ax.fill_between(v.Step, (mean-sd).clip(lower=0),
                                (mean+sd).clip(upper=100 if metric == 'share' else None),
                                color=color, alpha=.075, linewidth=0)
            ax.set(title=c if row == 0 else '', xlabel='Update', ylabel=label if col == 0 else '')
    axes[0, 2].legend(title='Group', ncol=2, fontsize=7)
    save(fig, '03_coal_trajectories')

    fig, axes = panel(3)
    for col, c in enumerate(CONDITIONS):
        maximum = raw.query("condition == @c and endpoint == 'first_coal'").step.max()
        for g, color in COLORS.items():
            sub = timing.query("condition == @c and group == @g and endpoint == 'sustained_20'")
            axes[0, col].plot(sub.threshold*100, sub.reached_fraction, marker='.', color=color, label=g)
            axes[1, col].plot(sub.threshold*100, sub.population_median_step, marker='.', color=color)

            first = raw.query("condition == @c and group == @g and endpoint == 'first_coal'")
            steps = sorted(first.step.dropna())
            axes[2, col].step([30, *steps, 799], [0, *(np.arange(1,len(steps)+1)/len(first)),
                                                 len(steps)/len(first)], where='post', color=color)
        axes[0, col].set(title=c, xlabel='Coal share threshold (%)', ylim=(-.03,1.03))
        axes[1, col].set(xlabel='Coal share threshold (%)', ylim=(25, 800))
        axes[2, col].set(xlabel='First coal procurement update', ylim=(-.03,1.03),
                         xlim=(29, max(60, maximum+2) if np.isfinite(maximum) else 799))
    axes[0, 0].set_ylabel('Sustained attainment fraction')
    axes[1, 0].set_ylabel('Median sustained onset update')
    axes[2, 0].set_ylabel('Cumulative fraction of all runs')
    axes[0, 2].legend(ncol=2, fontsize=7)
    save(fig, '04_threshold_and_onset')

    fig, axes = panel(3)
    for col, c in enumerate(CONDITIONS):
        for row, (m, label) in enumerate((('population_all','Population'), ('farm','Cropland cells'),
                                          ('forest','Forest cells'))):
            sub = groups.query('condition == @c and metric == @m')
            ci_bars(axes[row, col], sub, list('ABCDEFG'))
            axes[row, col].set(title=c if row == 0 else '', ylabel=label if col == 0 else '')
    save(fig, '05_population_and_land')

    for table, name, selected in (
        (no_coal, '06_no_coal_comparison', ('population_all','wood','fuel_shortage_deaths')),
        (interaction, '07_coal_seeding_interaction', ('population_all','farm','fuel')),
    ):
        fig, axes = panel(2)
        for row, window in enumerate(('30–49', '600–799')):
            for col, metric in enumerate(selected):
                ax = axes[row, col]
                sub = table.query('window == @window and metric == @metric')
                ci_bars(ax, sub, CONDITIONS)
                ax.axhline(0, linewidth=.8, color='#555555')
                ax.set(title=metric.replace('_', ' ').capitalize() if row == 0 else '',
                       ylabel=f'Updates {window.replace("–", "-")}' if col == 0 else '')
        save(fig, name)

    fig, axes = panel()
    for ax, c in zip(axes[0], CONDITIONS):
        sub = targets.query("condition == @c and group == 'E'").groupby(['x','y']).size().reset_index(name='count')
        ax.scatter(sub.x, sub.y, s=6+sub['count']*8, color='#146965', alpha=.6)
        ax.scatter([10], [10], marker='+', color='#ac3d25', s=55, label='Prospective mine')
        if c == CONDITIONS[0]:
            ax.legend(loc='upper left', fontsize=7, frameon=False)
        ax.set(title=c, xlabel='Grid x', xlim=(-.5,20.5), ylim=(-.5,20.5), aspect='equal')
    axes[0, 0].set_ylabel('Grid y')
    save(fig, '08_selected_residents')
