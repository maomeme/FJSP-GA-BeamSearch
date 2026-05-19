import os
import config
from src.models.instance import Instance
from src.decoder.decoder import Decoder
from src.ga.ga import GA
from src.utils.visualization import draw_gantt, draw_convergence

def main():
    # 创建结果目录
    os.makedirs(config.RESULT_PATH, exist_ok=True)

    print("Loading instance...")
    instance = Instance(config.DATA_PATH)
    print(f"Jobs: {instance.num_jobs}, Machines: {instance.num_machines}, Total Ops: {instance.total_ops}")

    decoder = Decoder(instance, beam_width=config.BEAM_WIDTH)
    ga = GA(instance, decoder)

    print("Starting GA evolution...")
    best_individual = ga.evolve()

    print(f"\nBest Makespan: {best_individual.fitness}")
    print("Schedule:")
    for entry in best_individual.schedule:
        print(f"Job {entry[0]} Op {entry[1]} -> Machine {entry[2]}: Start {entry[3]:.1f}, End {entry[4]:.1f}")

    # 绘制甘特图
    gantt_path = os.path.join(config.RESULT_PATH, "gantt.png")
    draw_gantt(best_individual.schedule, instance.num_machines, save_path=gantt_path)
    print(f"Gantt chart saved to {gantt_path}")

    # 绘制收敛曲线
    conv_path = os.path.join(config.RESULT_PATH, "convergence.png")
    draw_convergence(ga.best_fitness_history, save_path=conv_path)
    print(f"Convergence curve saved to {conv_path}")

if __name__ == "__main__":
    main()