import numpy as np
import config

class ScheduleState:
    """束搜索中的一个部分调度状态"""
    def __init__(self, num_machines, num_jobs, num_ops_per_job):
        # 每台机器的可用时间
        self.machine_available_time = np.zeros(num_machines)
        # 每个工件已完成的工序数
        self.ops_done = np.zeros(num_jobs, dtype=int)
        # 每个工件最后一道工序的完成时间（用于计算下一道工序的开始时间）
        self.job_available_time = np.zeros(num_jobs)
        # 当前部分调度的makespan（所有工序的最大完成时间）
        self.makespan = 0.0
        # 工序安排记录（用于最终生成甘特图）[(job, op, machine, start, end)]
        self.schedule = []

    def copy(self):
        state = ScheduleState(len(self.machine_available_time), len(self.ops_done), None)
        state.machine_available_time = self.machine_available_time.copy()
        state.ops_done = self.ops_done.copy()
        state.job_available_time = self.job_available_time.copy()
        state.makespan = self.makespan
        state.schedule = self.schedule.copy()
        return state

    def add_operation(self, job_id, op_id, machine, process_time):
        start = max(self.machine_available_time[machine], self.job_available_time[job_id])
        end = start + process_time
        self.machine_available_time[machine] = end
        self.job_available_time[job_id] = end
        self.ops_done[job_id] += 1
        self.makespan = max(self.makespan, end)
        self.schedule.append((job_id, op_id, machine, start, end))


class Decoder:
    def __init__(self, instance, beam_width=config.BEAM_WIDTH):
        self.instance = instance
        self.beam_width = beam_width

    def decode(self, ms_chromosome):
        """
        输入：MS编码列表，长度=total_ops，顺序为每个工件的工序依次排列
        输出：该个体的适应度（makespan），以及最优的调度结果（用于画甘特图）
        """
        # # 快速合法性检查
        # idx = 0
        # for job_id in range(self.instance.num_jobs):
        #     for op_id in range(self.instance.num_ops_per_job[job_id]):
        #         machine = ms_chromosome[idx]
        #         if not self.instance.is_machine_valid(job_id, op_id, machine):
        #             print('发现不合法个体')
        #             return config.PENALTY_FITNESS, None
        #         idx += 1

        # 用束搜索确定工序顺序
        return self._beam_search(ms_chromosome)

    def _beam_search(self, ms_chromosome):
        num_machines = self.instance.num_machines
        num_jobs = self.instance.num_jobs
        # 构建每个工序的机器和加工时间映射
        # op_info[job][op] = (machine, time)
        op_info = []
        idx = 0
        for j in range(num_jobs):
            job_info = []
            for op in range(self.instance.num_ops_per_job[j]):
                machine = ms_chromosome[idx]
                # 找到该机器对应的加工时间
                time = None
                for m, t in self.instance.jobs[j][op]:
                    if m == machine:
                        time = t
                        break
                job_info.append((machine, time))
                idx += 1
            op_info.append(job_info)

        # 初始状态
        initial_state = ScheduleState(num_machines, num_jobs, self.instance.num_ops_per_job)
        beam = [initial_state]  # 当前层的候选状态列表

        total_ops = self.instance.total_ops

        for step in range(total_ops):
            next_beam = []
            for state in beam:
                # 可调度工序：每个工件尚未完成的第一道工序
                for job_id in range(num_jobs):
                    next_op = state.ops_done[job_id]
                    if next_op < self.instance.num_ops_per_job[job_id]:
                        # 扩展这个工序
                        new_state = state.copy()
                        machine, proc_time = op_info[job_id][next_op]
                        new_state.add_operation(job_id, next_op, machine, proc_time)
                        next_beam.append(new_state)
            # 剪枝：保留 makespan 最小的 beam_width 个状态
            if len(next_beam) > self.beam_width:
                next_beam.sort(key=lambda s: s.makespan)
                next_beam = next_beam[:self.beam_width]
            beam = next_beam

        # 从最终 beam 中选最优
        best_state = min(beam, key=lambda s: s.makespan)
        return best_state.makespan, best_state.schedule