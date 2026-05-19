import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

def draw_gantt(schedule, num_machines, save_path=None):
    """绘制甘特图
    schedule: [(job_id, op_id, machine, start, end), ...]
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab20.colors
    job_colors = {}
    for job, op, machine, start, end in schedule:
        if job not in job_colors:
            job_colors[job] = colors[job % len(colors)]
        ax.barh(machine, end - start, left=start, height=0.6,
                color=job_colors[job], edgecolor='black', alpha=0.8)
        ax.text(start + (end - start)/2, machine, f'J{job}-O{op}',
                ha='center', va='center', fontsize=8)

    ax.set_yticks(range(num_machines))
    ax.set_yticklabels([f'M{i}' for i in range(num_machines)])
    ax.set_xlabel('Time')
    ax.set_ylabel('Machine')
    ax.set_title('Gantt Chart')
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

def draw_convergence(history, save_path=None):
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness (Makespan)')
    plt.title('Convergence Curve')
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()