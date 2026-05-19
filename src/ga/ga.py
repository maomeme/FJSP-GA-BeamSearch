import random
import numpy as np
from src.decoder.decoder import Decoder
import config

class Individual:
    def __init__(self, chromosome, fitness=None, schedule=None):
        self.chromosome = chromosome
        self.fitness = fitness
        self.schedule = schedule

class GA:
    def __init__(self, instance, decoder):
        self.instance = instance
        self.decoder = decoder
        # 种群规模设为总工序数
        self.pop_size = max(instance.total_ops, 100)
        self.generations = config.GENERATIONS
        self.crossover_rate = config.CROSSOVER_RATE
        self.mutation_rate = 1.0 / instance.total_ops
        self.tournament_size = 4          # 固定为 4
        self.elite_size = int(0.05 * self.pop_size)

        self.chromosome_length = instance.total_ops
        self.evaluation_count = 0
        self.best_overall = float('inf')
        self.best_fitness_history = []

        # 停滞计数与束宽
        self.no_improve_count = 1
        self.decoder.beam_width = 1       # 初始束宽 = 1
        self.max_beam_width = config.MAX_BEAM_WIDTH  # 束宽上限 = 总工序数

        # 停滞代数阈值（15 代无改进即重启）
        self.stuck_generations = 15

    def _random_chromosome(self):
        chrom = []
        for j in range(self.instance.num_jobs):
            for op in range(self.instance.num_ops_per_job[j]):
                machines = [m[0] for m in self.instance.jobs[j][op]]
                chrom.append(random.choice(machines))
        return chrom

    def _evaluate(self, individual):
        if individual.fitness is None:
            fitness, schedule = self.decoder.decode(individual.chromosome)
            individual.fitness = fitness
            individual.schedule = schedule
            self.evaluation_count += 1
        return individual

    def initialize_population(self):
        population = []
        for _ in range(self.pop_size):
            population.append(Individual(self._random_chromosome()))
        for ind in population:
            self._evaluate(ind)
        return population

    def _tournament_select(self, population):
        tournament = random.sample(population, self.tournament_size)
        tournament.sort(key=lambda x: x.fitness)
        return tournament[0]

    def _crossover(self, p1, p2):
        f1, f2 = p1.fitness, p2.fitness
        if f1 == f2:
            prob_p1 = 0.5
        else:
            prob_p1 = f2 / (f1 + f2)
        child_chrom = []
        for i in range(self.chromosome_length):
            if random.random() <= prob_p1:
                child_chrom.append(p1.chromosome[i])
            else:
                child_chrom.append(p2.chromosome[i])
        return Individual(child_chrom)

    def _mutation(self, individual):
        chrom = individual.chromosome[:]
        idx = 0
        for j in range(self.instance.num_jobs):
            for op in range(self.instance.num_ops_per_job[j]):
                if random.random() <= self.mutation_rate:
                    machines = [m[0] for m in self.instance.jobs[j][op]]
                    if len(machines) > 1:
                        new_machine = random.choice(machines)
                        chrom[idx] = new_machine
                idx += 1
        return Individual(chrom)

    def evolve(self):
        population = self.initialize_population()
        best_ind = min(population, key=lambda x: x.fitness)
        self.best_overall = best_ind.fitness
        self.best_fitness_history.append(best_ind.fitness)

        gen = 1
        while self.evaluation_count < config.MAX_EVALUATIONS:
            # ----- 精英保留 -----
            population.sort(key=lambda x: x.fitness)
            new_population = population[:self.elite_size]

            # ----- 生成子代并立即评估 -----
            while len(new_population) < self.pop_size:
                if self.evaluation_count >= config.MAX_EVALUATIONS:
                    break
                p1 = self._tournament_select(population)
                p2 = self._tournament_select(population)
                child = self._crossover(p1, p2)
                child = self._mutation(child)
                # 立即评估
                self._evaluate(child)
                # 只有评估成功（即评估次数未超限）才加入，但_evaluate内部已计数，
                # 所以这里直接加入即可，因为评估已经完成。
                new_population.append(child)

            # 如果评估次数已满，new_population 可能不足 pop_size，这不影响后续操作
            population = new_population

            # 确保种群内没有 None fitness（理论上已全部评估）
            population = [ind for ind in population if ind.fitness is not None]

            if not population:
                # 极罕见情况：全部被过滤了，强制退出
                break

            best_in_gen = min(population, key=lambda x: x.fitness)
            self.best_fitness_history.append(best_in_gen.fitness)

            # ----- 停滞与重启逻辑 -----
            if best_in_gen.fitness < self.best_overall:
                self.best_overall = best_in_gen.fitness
                best_ind = best_in_gen
                self.no_improve_count = 1
                print(f"Gen {gen}: Improved to {best_in_gen.fitness}")
            else:
                self.no_improve_count += 1

            if self.no_improve_count >= self.stuck_generations:
                if self.decoder.beam_width < self.max_beam_width:
                    self.decoder.beam_width += 1
                    print(f"--- Stuck, beam width increased to {self.decoder.beam_width} ---")
                print(f"--- Restart triggered at gen {gen} ---")

                # 保留精英（已评估）
                population = population[:self.elite_size]

                # 重新生成并立即评估，直到填满种群或评估次数耗尽
                while len(population) < self.pop_size:
                    if self.evaluation_count >= config.MAX_EVALUATIONS:
                        break
                    new_ind = Individual(self._random_chromosome())
                    self._evaluate(new_ind)
                    population.append(new_ind)

                # 重置停滞计数
                self.no_improve_count = 1

                # 再次过滤 None（安全措施）
                population = [ind for ind in population if ind.fitness is not None]
                if population:
                    best_in_gen = min(population, key=lambda x: x.fitness)
                    if best_in_gen.fitness < self.best_overall:
                        self.best_overall = best_in_gen.fitness
                        best_ind = best_in_gen

            gen += 1
            if population:
                print(f"Gen {gen}: Best = {best_in_gen.fitness} | Eval = {self.evaluation_count} | Beam = {self.decoder.beam_width}")

        print(f"\nTotal evaluations used: {self.evaluation_count}")
        return best_ind